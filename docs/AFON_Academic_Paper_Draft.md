---
title: "Adaptive Feature Modulation for Tabular Transformers, and Derivative-Free Hybrid Optimisation: A Study Protocol"
author: "[Author names and affiliations]"
---

# Abstract

Transformers for tabular data learn token representations of input features, but they do not adapt how each representation is scaled before further processing. We propose Adaptive Feature Modulation (AFON), a residual module with three sigmoid gates and a transformation branch, placed either before self-attention (external) or inside the Transformer block (internal). We define the module formally, count its parameters, and separate its architectural claims from its optimisation claims. For optimisation, we propose a two-stage hybrid: gradient-based training of the backbone, followed by a derivative-free search (CMA-ES or PSO) over a reduced AFON parameter vector under a fixed evaluation budget. We pre-specify five falsifiable hypotheses, parameter-matched controls, and a statistical plan based on corrected resampled tests, Holm correction and equivalence testing. This paper reports a study design. It does not report experimental results.

# 1. Introduction

Tabular data remain central in many applied fields, and Transformer models are now a common option for them. In such models, each feature is mapped to a token, and self-attention then mixes information across tokens. The scale and content of each token, however, are fixed by the tokeniser and are not conditioned on the observation.

We ask whether a learned modulation step, placed where the representation is formed, can improve generalisation. We separate three questions: (i) does the module help, relative to parameter-matched controls; (ii) does placement matter; and (iii) can a derivative-free search over a small set of module parameters add value beyond gradient training, under the same budget.

Our contributions are: a formal definition of AFON and its interpretation boundaries; an explicit parameter count; a pre-registered hypothesis set; and a fair-comparison protocol for gradient-based and derivative-free optimisation.

# 2. Related work

Feature selection methods remove or weight input variables and are often sparse. AFON's gates are continuous and act on embedding channels, so they are not selectors of original variables. Attention mechanisms weight token interactions; AFON rescales each token before interaction. Gated networks use multiplicative gates in recurrent and feed-forward settings; the present design differs in its residual structure and normalisation. Gradient-boosted trees remain strong tabular baselines and are included for reference.

Gradient-based training is standard (Kingma and Ba, 2015; Loshchilov and Hutter, 2019). Derivative-free methods such as CMA-ES (Hansen, 2016) and particle swarm optimisation are established for black-box problems (Conn, Scheinberg and Vicente, 2009; Audet and Hare, 2017). Operations research supplies the framing: explicit decision variables, constraints and objectives (Boyd and Vandenberghe, 2004), and bilevel structures in which an outer objective depends on an inner solution (Franceschi et al., 2018).

# 3. Method

## 3.1 Setting

Scope: tabular datasets only; other data modalities are out of scope.

Let $D = \{(x_i, y_i)\}_{i=1}^{N}$ with $x_i \in \mathbb{R}^d$. The model is $f_{\theta_B, \theta_A}(x) = \text{Head}(\text{Transformer}_{\theta_B}(\text{AFON}_{\theta_A}(\text{Tokenizer}(x))))$. Generalisation is assessed on outer test folds that are not used for fitting, model selection or search.

## 3.2 AFON module

For a representation $H \in \mathbb{R}^{B \times T \times D}$:

$$S(H) = \sigma(HW_S + b_S), \quad W(H) = \sigma(HW_W + b_W), \quad R(H) = \sigma(HW_R + b_R),$$

$$F_T(H) = W_{T2}\,\text{GELU}(HW_{T1} + b_{T1}) + b_{T2},$$

$$M(H) = F_T(H) \odot S(H) \odot W(H) \odot R(H), \qquad H_{\text{out}} = \text{LayerNorm}(H + \text{Dropout}(M(H))).$$

Each gate takes values in $(0, 1)$ for finite inputs. They are continuous coefficients, not binary decisions. Because $F_T$ is unbounded, the product can have either sign.

## 3.3 Parameter count

For embedding width $D$, $P_{\text{AFON}} = 5D^2 + 7D$. At $D = 32$, this gives 5,344 parameters. Controls are matched to this count.

## 3.4 Placement

In Scenario A (external), AFON acts on the tokenised input before the Transformer. In Scenario B (internal), attention is applied first, then AFON, then the feed-forward block:
$H_{\text{att}} = \text{LN}(H + \text{MHA}(H))$, $H_{\text{mod}} = \text{AFON}(H_{\text{att}})$, $H_{\text{next}} = \text{LN}(H_{\text{mod}} + \text{FFN}(H_{\text{mod}}))$.

## 3.5 Hybrid optimisation

Stage 1 trains the full model with AdamW on the training data. Stage 2 freezes the backbone and solves

$$z^* = \arg\min_{z \in Z} L_{\text{val}}(\theta_B^*, \text{Decode}(z)),$$

where $\text{Decode}(z)$ maps a reduced vector to the AFON parameter subset and all other parameters stay fixed. CMA-ES and PSO are compared under the same objective, subset and budget. The evaluation budget is $N_{\text{eval}} \approx \lambda G$, with $\lambda G = 5{,}000$ in the planned study.

# 4. Hypotheses

- **H1.** AFON improves generalisation over a standard tabular Transformer on a defined set of datasets.
- **H2.** External and internal placement produce different outcomes, under matched capacity and budgets.
- **H3.** AFON contributes beyond a parameter-matched residual MLP.
- **H4.** One or more gate branches provide incremental value (ablation).
- **H5.** Explicit observation-quality inputs improve robustness under controlled corruption. This is tested only after such inputs are added.

Each hypothesis has a stated falsifying outcome. Results will be reported even where AFON does not improve performance.

# 5. Experimental protocol

Nested cross-validation separates tuning from testing. Repeated seeds estimate variability. Primary metrics are fixed in advance. For binary classification: ROC-AUC, PR-AUC, F1, balanced accuracy and log loss. For regression: RMSE, MAE and $R^2$. Robustness tests specify corruption type, severity and whether corruption is applied only at evaluation.

# 6. Statistical analysis

Five outer folds are not five independent samples, because training sets overlap. We therefore use a corrected resampled $t$-test (Nadeau and Bengio, 2003) for dataset-level comparisons, with the variance correction $(1/k + n_{\text{test}}/n_{\text{train}})$. Paired comparisons across datasets use the Wilcoxon signed-rank test; with few datasets its smallest attainable two-sided $p$-value is $2^{1-n}$, which is reported in the analysis. Multiple comparisons within the confirmatory family are controlled with Holm's step-down procedure (Holm, 1979). Where the claim is "no worse than a baseline", we use equivalence testing (TOST) against a pre-declared margin $\delta$ (Benavoli et al., 2017; Demšar, 2006).

# 7. Complexity and cost

Parameter count does not measure speed. Efficiency claims require measured training and inference time, and peak memory, on fixed hardware. Soft gates do not by themselves reduce computation, because dense projections and element-wise operations remain.

# 8. Limitations

The gates are continuous, not sparse. R is a learned gate, not a measured reliability score, until explicit quality inputs are added. CMA-ES and PSO results are hypotheses until implemented and evaluated. The study design is not evidence for or against AFON.

# 9. Conclusion

We define AFON, its parameter count, its placements, and a hybrid optimisation protocol with a fixed budget and strict validation separation. The contribution is a falsifiable and fair test of the architecture and the optimisation claims, to be carried out before any performance claim is made.

# References

-   Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic
    Optimization. International Conference on Learning Representations
    (ICLR).

-   Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay
    Regularization. International Conference on Learning Representations
    (ICLR).

-   Hansen, N. (2016). The CMA Evolution Strategy: A Tutorial.
    arXiv:1604.00772.

-   Kennedy, J., & Eberhart, R. (1995). Particle Swarm Optimization.
    Proceedings of the IEEE International Conference on Neural Networks.

-   Vaswani, A., et al. (2017). Attention Is All You Need. Advances in
    Neural Information Processing Systems.

-   Tibshirani, R. (1996). Regression Shrinkage and Selection via the
    Lasso. Journal of the Royal Statistical Society: Series B, 58(1),
    267--288.

-   Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting
    System. Proceedings of the 22nd ACM SIGKDD International Conference
    on Knowledge Discovery and Data Mining.

-   Prokhorenkova, L., et al. (2018). CatBoost: Unbiased Boosting with
    Categorical Features. Advances in Neural Information Processing
    Systems.

Bibliographic note: verify citation style, page ranges, DOI details and
publication metadata against publisher or proceedings records before
submission. These references support established methods; they do not
establish AFON\'s novelty or effectiveness.

-   Audet, C., & Hare, W. (2017). Derivative-Free and Blackbox Optimization. Springer.

-   Benavoli, A., Corani, G., Demšar, J., & Zaffalon, M. (2017). Time for a change: a tutorial for comparing multiple classifiers through Bayesian analysis. Journal of Machine Learning Research, 18(77), 1–36.

-   Boyd, S., & Vandenberghe, L. (2004). Convex Optimization. Cambridge University Press.

-   Conn, A. R., Scheinberg, K., & Vicente, L. N. (2009). Introduction to Derivative-Free Optimization. SIAM.

-   Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. Journal of Machine Learning Research, 7, 1–30.

-   Franceschi, L., Frasconi, P., Salzo, S., Grazzi, R., & Pontil, M. (2018). Bilevel programming for hyperparameter optimization and meta-learning. Proceedings of the 35th International Conference on Machine Learning (ICML).

-   Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70.

-   Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. Machine Learning, 52(3), 239–281.
