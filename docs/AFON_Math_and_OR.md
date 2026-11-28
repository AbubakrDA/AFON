---
title: "AFON: the mathematics and the operations research (RO) framing"
---

*Reference note. The AFON equations describe the current specification. Derivative-free results are hypotheses until implemented and evaluated.*

# 1. AFON module

For a representation $H \in \mathbb{R}^{B \times T \times D}$:

$$S(H) = \sigma(HW_S + b_S), \qquad W(H) = \sigma(HW_W + b_W), \qquad R(H) = \sigma(HW_R + b_R),$$

where $\sigma(a) = 1/(1+e^{-a})$, so each gate lies in $(0,1)$.

$$F_T(H) = W_{T2}\,\text{GELU}(HW_{T1} + b_{T1}) + b_{T2}, \qquad \text{GELU}(a) = a\,\Phi(a).$$

$$M(H) = F_T(H) \odot S(H) \odot W(H) \odot R(H), \qquad H_{\text{out}} = \text{LayerNorm}\big(H + \text{Dropout}(M(H))\big).$$

Because $F_T$ is unbounded, the sign of $M$ is set by $F_T$; the gates only scale its magnitude.

**Parameter count.** Each affine gate has $D^2 + D$ parameters, the two-layer transformation has $2D^2 + 2D$, and LayerNorm has $2D$:

$$P_{\text{AFON}} = 3(D^2 + D) + (2D^2 + 2D) + 2D = 5D^2 + 7D.$$

At $D = 32$: $5(1024) + 7(32) = 5{,}344$.

# 2. Optimisers used in training

**SGD** follows the negative gradient: $\theta_{t+1} = \theta_t - \eta\, \nabla L(\theta_t)$.

**Adam** keeps running moments of the gradient $g_t$:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,$$

$$\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^t}, \qquad \theta_{t+1} = \theta_t - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}.$$

The bias correction makes the first step size about $\eta$.

**AdamW** decouples weight decay from the gradient update:

$$\theta_{t+1} = \theta_t - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\theta_t\right).$$

# 3. Derivative-free search (stage 2)

**CMA-ES** samples candidates around a mean $m$ with step size $\sigma$ and covariance $C$:

$$z_k = m + \sigma y_k, \qquad y_k \sim \mathcal{N}(0, C),$$

and moves the mean to a weighted recombination of the best $\mu$ candidates:

$$m_{t+1} = \sum_{i=1}^{\mu} w_i\, z_{(i:\lambda)}.$$

The step size $\sigma$ and covariance $C$ are also adapted from the successful steps (Hansen, 2016). The update rules are omitted here.

**PSO** moves particles $x_i$ with velocity $v_i$, personal best $p_i$ and global best $g$:

$$v_i \leftarrow \omega v_i + c_1 r_1 (p_i - x_i) + c_2 r_2 (g - x_i), \qquad x_i \leftarrow x_i + v_i.$$

**Objective and budget.** Both methods minimise the same function $f(z) = L_{\text{val}}(\theta_B^*, \text{Decode}(z))$ within the same budget $N_{\text{eval}} \approx \lambda G$. With $\lambda = 100$ proposals per generation and $G = 50$ generations, $N_{\text{eval}} = 5{,}000$.

# 4. Statistical tests used for comparison

**Corrected resampled t-test** (Nadeau and Bengio, 2003). With $k$ folds, $n_{\text{train}}$ training and $n_{\text{test}}$ test samples per fold, and difference scores $d_j$ with mean $\bar d$ and variance $s^2$:

$$t = \frac{\bar d}{\sqrt{\left(\frac{1}{k} + \frac{n_{\text{test}}}{n_{\text{train}}}\right) s^2}}.$$

Ignoring the correction overstates significance, because training sets overlap across folds.

**Holm step-down.** Order $m$ p-values $p_{(1)} \le \cdots \le p_{(m)}$. Reject $H_{(i)}$ if $p_{(i)} \le \alpha/(m-i+1)$, stopping at the first failure.

**Wilcoxon signed-rank.** The smallest attainable two-sided p-value with $n$ paired datasets is $2^{1-n}$. With $n = 5$ it is $0.0625$, so significance cannot be reached.

**Equivalence (TOST).** To claim "no worse than" with margin $\delta$, show that the difference lies inside $(-\delta, \delta)$ with two one-sided tests at level $\alpha$.

# 5. Operations research (RO) framing

## 5.1 Standard model

$$\min_{x}\; f(x) \quad \text{subject to} \quad g_i(x) \le 0, \quad h_j(x) = 0, \quad x \in \mathcal{X}.$$

Decision variables $x$, an objective $f$, and constraints $g$, $h$. AFON maps as follows: $x = (\theta_A, z, \lambda, G)$; $g$ includes the subset dimension, the budget $N_{\text{eval}} \le \lambda G$, and the rule that the outer test set is unseen; $f = L_{\text{val}}^{\text{inner}}$.

## 5.2 Linear programming

$$\max\; 3x + 2y \quad \text{s.t.} \quad x + y \le 4,\quad x + 3y \le 6,\quad x, y \ge 0.$$

The feasible region is the polygon with vertices $(0,0)$, $(4,0)$, $(3,1)$ and $(0,2)$. The objective takes the values $0$, $12$, $11$ and $4$ there. The optimum is $(4,0)$ with value $12$. An LP optimum, when it exists, lies at a vertex, so a finite search over vertices suffices.

## 5.3 Integer programming (knapsack)

$$\max \sum_i v_i x_i \quad \text{s.t.} \quad \sum_i w_i x_i \le 4, \quad x_i \in \{0,1\}.$$

With $(v_A, v_B, v_C) = (6, 5, 4)$ and $(w_A, w_B, w_C) = (3, 2, 2)$, the feasible sets are $\emptyset$, $\{A\}$, $\{B\}$, $\{C\}$ and $\{B,C\}$. The optimum is $\{B, C\}$ with value $9$. Branch-and-bound finds the same answer by discarding branches whose bound cannot beat the incumbent. It is not part of the current AFON protocol.

## 5.4 Convexity and gradient descent

A function is convex if $f(\theta x + (1-\theta) y) \le \theta f(x) + (1-\theta) f(y)$ for all $\theta \in [0,1]$. For convex $f$ every local minimum is global, and gradient descent converges to it for suitable step sizes. Neural network losses are non-convex, so the starting point can determine the minimum reached. Video 6 illustrates this with $f(x)=(x-1)^2+0.5$ (convex) and $g(x)=(x^2-1)^2-0.3x$ (non-convex).

## 5.5 Constraints and duality

For $\min f(x)$ s.t. $g(x) \le 0$, the Lagrangian is $\mathcal{L}(x,\mu) = f(x) + \mu^\top g(x)$ with $\mu \ge 0$. Under convexity and a constraint qualification, the KKT conditions are necessary and sufficient for optimality. These conditions are not used directly in the AFON protocol; they explain why constrained formulations are stated explicitly.

## 5.6 Bilevel structure

$$\min_{\lambda}\; L_{\text{val}}(\theta^*(\lambda)) \quad \text{s.t.} \quad \theta^*(\lambda) \in \arg\min_{\theta} L_{\text{train}}(\theta, \lambda).$$

AFON's two-stage design has this form in outline. In the current protocol the inner solution $\theta_B^*$ is computed once and frozen, so the outer search does not re-solve the inner problem for each candidate. The structure is therefore a two-stage analogue of bilevel optimisation, not a full bilevel solve.

# 6. What the mathematics does and does not show

- The equations define the module, its parameter count and the two search problems. They do not show that AFON improves generalisation. That requires the controlled experiments in the protocol.
- The LP and knapsack examples are standard textbook calculations. They explain the OR vocabulary and are not evidence about AFON.
- Efficiency claims need measured latency and memory. The parameter count does not measure speed.
