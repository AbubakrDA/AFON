"""AFON module (NumPy, inference only), Adam step, and the OR examples.

Requires numpy and scipy. Training with autograd needs PyTorch; this file
checks the equations and the worked examples in the chapter.
"""
import itertools
import math
import numpy as np
from scipy.optimize import linprog
from scipy.special import erf


def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def gelu(a):
    # exact GELU: a * Phi(a)
    return 0.5 * a * (1.0 + erf(a / math.sqrt(2.0)))


def layernorm(u, gamma, beta, eps=1e-5):
    mu = u.mean(axis=-1, keepdims=True)
    var = u.var(axis=-1, keepdims=True)
    return gamma * (u - mu) / np.sqrt(var + eps) + beta


class AFON:
    """H_out = LayerNorm(H + M(H)),  M = F_T * S * W * R  (dropout off)."""

    def __init__(self, D, seed=0):
        rng = np.random.default_rng(seed)
        s = 1.0 / math.sqrt(D)
        self.P = {}
        for name in ["S", "W", "R", "T1", "T2"]:
            self.P[f"W{name}"] = rng.normal(0, s, (D, D))
            self.P[f"b{name}"] = np.zeros(D)
        self.P["gamma"] = np.ones(D)
        self.P["beta"] = np.zeros(D)
        self.D = D

    def n_params(self):
        return sum(v.size for v in self.P.values())

    def __call__(self, H):
        P = self.P
        S = sigmoid(H @ P["WS"] + P["bS"])
        W = sigmoid(H @ P["WW"] + P["bW"])
        R = sigmoid(H @ P["WR"] + P["bR"])
        FT = gelu(H @ P["WT1"] + P["bT1"]) @ P["WT2"] + P["bT2"]
        M = FT * S * W * R
        return layernorm(H + M, P["gamma"], P["beta"])


def adam_step(theta, g, state, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
    """One Adam step (wd > 0 gives AdamW: decoupled weight decay)."""
    m, v = state
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    mh = m / (1 - b1 ** t)
    vh = v / (1 - b2 ** t)
    theta = theta - lr * (mh / (np.sqrt(vh) + eps) + wd * theta)
    return theta, (m, v)


def lp_example():
    # max 3x + 2y  s.t.  x + y <= 4,  x + 3y <= 6,  x, y >= 0
    res = linprog(c=[-3, -2], A_ub=[[1, 1], [1, 3]], b_ub=[4, 6],
                  bounds=[(0, None), (0, None)], method="highs")
    return res.x, -res.fun


def knapsack_example(values=(6, 5, 4), weights=(3, 2, 2), capacity=4):
    best, best_set = -1, ()
    n = len(values)
    for r in range(n + 1):
        for S in itertools.combinations(range(n), r):
            w = sum(weights[i] for i in S)
            if w <= capacity:
                v = sum(values[i] for i in S)
                if v > best:
                    best, best_set = v, S
    return best, [("A", "B", "C")[i] for i in best_set]


def gradient_descent(grad, x0, lr, steps):
    xs = [x0]
    for _ in range(steps):
        xs.append(xs[-1] - lr * grad(xs[-1]))
    return xs


def holm(pvals, alpha=0.05):
    m = len(pvals)
    order = np.argsort(pvals)
    reject = np.zeros(m, dtype=bool)
    for rank, idx in enumerate(order):
        if pvals[idx] <= alpha / (m - rank):
            reject[idx] = True
        else:
            break
    return reject


if __name__ == "__main__":
    # 1. Parameter count: should equal 5D^2 + 7D
    for D in (8, 32):
        mod = AFON(D)
        print(f"D={D}: params={mod.n_params()}  formula 5D^2+7D={5*D*D+7*D}")
    # 2. Shape and residual behaviour
    mod = AFON(32)
    H = np.random.default_rng(1).normal(size=(4, 10, 32))
    out = mod(H)
    print("output shape", out.shape, "mean ~0:", round(float(out.mean()), 6))
    # 3. One AdamW step on a quadratic
    theta, st = np.array([1.0]), (np.zeros(1), np.zeros(1))
    theta, st = adam_step(theta, 2 * theta, st, t=1, lr=0.1, wd=0.01)
    print("AdamW first step:", theta)
    # 4. LP worked example
    x, val = lp_example()
    print("LP optimum", np.round(x, 6), "value", round(val, 6))
    # 5. Knapsack worked example
    print("knapsack best value", knapsack_example())
    # 6. Convex vs non-convex gradient descent
    xs_c = gradient_descent(lambda x: 2 * (x - 1), -1.5, 0.3, 12)
    g_grad = lambda x: 4 * x * (x * x - 1) - 0.3
    xs_1 = gradient_descent(g_grad, -1.2, 0.1, 12)
    xs_2 = gradient_descent(g_grad, 0.5, 0.1, 12)
    print("convex end", round(xs_c[-1], 4), " non-convex ends", round(xs_1[-1], 4), round(xs_2[-1], 4))
    # 7. Holm correction
    print("Holm rejects", holm(np.array([0.001, 0.02, 0.04, 0.30])))
