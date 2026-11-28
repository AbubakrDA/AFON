"""
Stage 2: Derivative-Free Optimization for AFON Tabular Transformers.

Strictly tabular-only: freezes the trained transformer backbone and optimizes a
reduced representation z in R^k of AFON parameters using derivative-free search
(CMA-ES or Particle Swarm Optimization).

Objective:
    min_z f(z) = L_val(theta_B^*, Decode(z))
    subject to budget constraint: N_eval <= lambda * G (e.g. 5,000 evaluations)

Reference:
    AFON Chapter Section 7A & docs/AFON_Math_and_OR.md.
"""

import argparse
import os
import sys
import time
import math
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Ensure repository root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from code.data import load_tabular_dataset, TabularDataPreprocessor, get_dataloaders
from code.baselines import TabularTransformerAFON


class BudgetExceededException(Exception):
    """Raised when the evaluation budget limit is reached."""
    pass


class Stage2Objective:
    """
    Evaluates validation loss for candidate parameter updates z in R^k.
    Enforces strict evaluation budget tracking.
    """

    def __init__(
        self,
        model: TabularTransformerAFON,
        val_loader: torch.utils.data.DataLoader,
        subset_dim: int = 16,
        budget: int = 5000,
        scale: float = 0.05,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.val_loader = val_loader
        self.subset_dim = subset_dim
        self.budget = budget
        self.scale = scale
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.criterion = nn.BCEWithLogitsLoss()

        self.eval_count = 0
        self.history: List[Dict[str, Any]] = []

        # Identify AFON module and parameters
        if model.placement == "external":
            self.afon_module = model.external_afon
        else:
            self.afon_module = model.blocks[0].afon

        # Extract base parameters
        self.param_names = []
        self.param_shapes = []
        self.param_numels = []
        self.base_params: List[torch.Tensor] = []

        for name, param in self.afon_module.named_parameters():
            if "layer_norm" not in name:  # Modulate weights/biases of gates & transformation
                self.param_names.append(name)
                self.param_shapes.append(param.shape)
                self.param_numels.append(param.numel())
                self.base_params.append(param.data.clone().to(self.device))

        self.total_target_dim = sum(self.param_numels)

        # Deterministic fixed projection decoder: W_proj: R^k -> R^P
        rng = np.random.default_rng(seed)
        proj_matrix = rng.normal(0, 1.0 / math.sqrt(subset_dim), (self.total_target_dim, subset_dim))
        self.W_proj = torch.as_tensor(proj_matrix, dtype=torch.float32, device=self.device)

    def decode(self, z: np.ndarray) -> List[torch.Tensor]:
        """Maps z in R^k to delta_theta in parameter space."""
        z_t = torch.as_tensor(z, dtype=torch.float32, device=self.device)
        delta_flat = torch.matmul(self.W_proj, z_t) * self.scale

        deltas = []
        offset = 0
        for numel, shape in zip(self.param_numels, self.param_shapes):
            d_part = delta_flat[offset : offset + numel].view(shape)
            deltas.append(d_part)
            offset += numel

        return deltas

    def evaluate(self, z: np.ndarray) -> float:
        """
        Evaluates f(z) = L_val(theta_B^*, Decode(z)).
        Enforces budget constraint.
        """
        if self.eval_count >= self.budget:
            raise BudgetExceededException(f"Evaluation budget of {self.budget} reached.")

        self.eval_count += 1
        deltas = self.decode(z)

        # Apply deltas to AFON module
        param_dict = dict(self.afon_module.named_parameters())
        with torch.no_grad():
            for name, base, delta in zip(self.param_names, self.base_params, deltas):
                param_dict[name].data.copy_(base + delta)

            # Evaluate on validation loader
            self.model.eval()
            total_loss = 0.0
            total_samples = 0
            for X_b, y_b in self.val_loader:
                X_b, y_b = X_b.to(self.device), y_b.to(self.device)
                logits = self.model(X_b)
                loss = self.criterion(logits, y_b)
                total_loss += loss.item() * len(y_b)
                total_samples += len(y_b)

            val_loss = total_loss / max(1, total_samples)

            # Restore base parameters
            for name, base in zip(self.param_names, self.base_params):
                param_dict[name].data.copy_(base)

        return float(val_loss)


def run_cma_es(
    objective: Stage2Objective,
    dim: int,
    pop_size: int = 100,
    max_generations: int = 50,
    seed: int = 42,
) -> Tuple[np.ndarray, float, List[Dict[str, Any]]]:
    """
    Covariance Matrix Adaptation Evolution Strategy (CMA-ES).
    """
    rng = np.random.default_rng(seed)
    m = np.zeros(dim)
    sigma = 0.5
    C = np.eye(dim)

    mu = max(1, pop_size // 2)
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights = weights / np.sum(weights)

    best_z = m.copy()
    best_loss = float("inf")
    log_records = []

    for gen in range(1, max_generations + 1):
        try:
            # Sample candidates
            evals, evecs = np.linalg.eigh(C)
            evals = np.maximum(evals, 1e-10)
            B = evecs @ np.diag(np.sqrt(evals))

            candidates = []
            scores = []
            for _ in range(pop_size):
                y = rng.normal(size=dim)
                z = m + sigma * (B @ y)
                score = objective.evaluate(z)
                candidates.append(z)
                scores.append(score)

            scores = np.array(scores)
            sorted_indices = np.argsort(scores)

            if scores[sorted_indices[0]] < best_loss:
                best_loss = scores[sorted_indices[0]]
                best_z = candidates[sorted_indices[0]].copy()

            # Recombination
            top_candidates = [candidates[i] for i in sorted_indices[:mu]]
            old_m = m.copy()
            m = np.sum([w * cand for w, cand in zip(weights, top_candidates)], axis=0)

            # Covariance matrix and step size adaptation update
            diff = (m - old_m) / sigma
            C = 0.9 * C + 0.1 * np.outer(diff, diff)
            sigma *= 0.98

            log_records.append({
                "generation": gen,
                "evaluations": objective.eval_count,
                "best_loss": round(best_loss, 5),
                "mean_loss": round(float(np.mean(scores)), 5),
                "sigma": round(float(sigma), 5),
            })
            print(
                f"[CMA-ES] Gen {gen:02d} | Evals: {objective.eval_count}/{objective.budget} | "
                f"Best Val Loss: {best_loss:.5f} | Gen Mean: {np.mean(scores):.5f}"
            )

        except BudgetExceededException:
            print(f"[CMA-ES] Evaluation budget exhausted at generation {gen}.")
            break

    return best_z, best_loss, log_records


def run_pso(
    objective: Stage2Objective,
    dim: int,
    num_particles: int = 50,
    max_generations: int = 50,
    omega: float = 0.7,
    c1: float = 1.4,
    c2: float = 1.4,
    seed: int = 42,
) -> Tuple[np.ndarray, float, List[Dict[str, Any]]]:
    """
    Particle Swarm Optimization (PSO).
    """
    rng = np.random.default_rng(seed)
    particles = [rng.normal(0, 0.5, size=dim) for _ in range(num_particles)]
    velocities = [rng.normal(0, 0.1, size=dim) for _ in range(num_particles)]

    personal_bests = [p.copy() for p in particles]
    personal_best_scores = [float("inf")] * num_particles

    global_best = particles[0].copy()
    global_best_score = float("inf")
    log_records = []

    for gen in range(1, max_generations + 1):
        try:
            scores = []
            for i in range(num_particles):
                score = objective.evaluate(particles[i])
                scores.append(score)

                if score < personal_best_scores[i]:
                    personal_best_scores[i] = score
                    personal_bests[i] = particles[i].copy()

                if score < global_best_score:
                    global_best_score = score
                    global_best = particles[i].copy()

            # Update particle velocities and positions
            for i in range(num_particles):
                r1, r2 = rng.uniform(size=dim), rng.uniform(size=dim)
                velocities[i] = (
                    omega * velocities[i]
                    + c1 * r1 * (personal_bests[i] - particles[i])
                    + c2 * r2 * (global_best - particles[i])
                )
                particles[i] = particles[i] + velocities[i]

            log_records.append({
                "generation": gen,
                "evaluations": objective.eval_count,
                "best_loss": round(global_best_score, 5),
                "mean_loss": round(float(np.mean(scores)), 5),
            })
            print(
                f"[PSO] Gen {gen:02d} | Evals: {objective.eval_count}/{objective.budget} | "
                f"Global Best Loss: {global_best_score:.5f} | Gen Mean: {np.mean(scores):.5f}"
            )

        except BudgetExceededException:
            print(f"[PSO] Evaluation budget exhausted at generation {gen}.")
            break

    return global_best, global_best_score, log_records


def main():
    parser = argparse.ArgumentParser(description="AFON Stage 2 Derivative-Free Optimization Runner")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--method", type=str, choices=["CMA-ES", "PSO"], default=None, help="Search method")
    parser.add_argument("--enabled", action="store_true", help="Explicitly enable derivative-free search")
    parser.add_argument("--smoke-test", action="store_true", help="Run quick smoke search with smaller budget")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for output results")
    parser.add_argument("--output-file", type=str, default="search_results.csv", help="Output CSV filename")

    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    search_cfg = config.get("search", {})
    is_enabled = args.enabled or search_cfg.get("enabled", False)
    if not is_enabled and not args.smoke_test:
        print("Derivative-free search is optional and disabled by default in config.yaml.")
        print("It is not part of the main study. To run, set 'search.enabled: true' in config.yaml or pass '--enabled'.")
        return

    method = args.method or search_cfg.get("method", "CMA-ES")
    subset_dim = search_cfg.get("subset_dim", 16)
    pop_size = 10 if args.smoke_test else search_cfg.get("population_size", 100)
    generations = 5 if args.smoke_test else search_cfg.get("generations", 50)
    budget = 50 if args.smoke_test else search_cfg.get("budget", 5000)

    os.makedirs(args.output_dir, exist_ok=True)
    out_csv_path = Path(args.output_dir) / args.output_file

    print(f"Initializing Stage 2 Optimization: Method={method}, Subset Dim={subset_dim}, Budget={budget}")

    # Load dataset and prepare validation loader
    X_df, y_all, task = load_tabular_dataset(name="german_credit", task="classification")
    preprocessor = TabularDataPreprocessor()
    X_trans = preprocessor.fit_transform(X_df)
    n_samples, n_features = X_trans.shape

    # 80/20 train/val split
    split_idx = int(0.8 * n_samples)
    X_val = X_trans[split_idx:]
    y_val = y_all[split_idx:]
    _, val_loader, _ = get_dataloaders(
        X_trans[:split_idx], y_all[:split_idx],
        X_val, y_val,
        batch_size=32,
        seed=42,
    )

    # Instantiate AFON model with frozen backbone
    D = config.get("models", {}).get("embedding_dim", 32)
    model = TabularTransformerAFON(
        n_features=n_features,
        D=D,
        depth=2,
        num_heads=4,
        placement="external",
        out_dim=1,
    )
    for p in model.parameters():
        p.requires_grad = False

    objective = Stage2Objective(
        model=model,
        val_loader=val_loader,
        subset_dim=subset_dim,
        budget=budget,
        seed=42,
    )

    start_time = time.perf_counter()
    if method == "CMA-ES":
        best_z, best_loss, logs = run_cma_es(
            objective=objective,
            dim=subset_dim,
            pop_size=pop_size,
            max_generations=generations,
            seed=42,
        )
    else:
        best_z, best_loss, logs = run_pso(
            objective=objective,
            dim=subset_dim,
            num_particles=pop_size,
            max_generations=generations,
            seed=42,
        )

    elapsed_time = time.perf_counter() - start_time
    print(f"\nOptimization completed in {elapsed_time:.2f}s!")
    print(f"Total Evaluations: {objective.eval_count}/{budget} | Best Val Loss: {best_loss:.5f}")

    df_logs = pd.DataFrame(logs)
    df_logs["method"] = method
    df_logs["subset_dim"] = subset_dim
    df_logs["total_time_seconds"] = round(elapsed_time, 2)
    df_logs.to_csv(out_csv_path, index=False)
    print(f"Search results saved to: {out_csv_path}")


if __name__ == "__main__":
    main()
