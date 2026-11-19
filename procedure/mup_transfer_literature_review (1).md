# Hyperparameter variance across scale: connecting Neural Stochastic Flows to experiments

A practical reading guide for Hugo Koubbi — revised 13 November 2026.

## Purpose

This note connects the draft **Depth-µP and Neural Stochastic Flows** (`muP_HL_D_fixed.pdf`, dated 12 November 2026) to the practical question:

> When width, depth, and attention-head dimension change, how does the distribution of useful hyperparameters change across random initializations—and how much does that variability cost when transferring a hyperparameter from a small model?

The aim is to use the draft to formulate and interpret experiments. The literature review is organized around that aim, rather than around establishing the novelty of the mathematical theorem.

The first version focused mainly on transfer bias and tuning cost. The draft adds an important perspective: finite networks can approach a **random limiting training dynamics**. Consequently, reducing approximation error and reducing variability across initializations are different questions.

The draft sections on the model, main theorem, heuristics, and attention application were read, along with its bibliography. The statements below refer to its proposed results; this note does not certify the full proof. All 74 entries from the original repository review are retained below, with their original numbering. Additional references from the draft are distinguished from repository entries.

Draft: [muP_HL_D_fixed.pdf](https://chatgpt.com/library?file_id=libfile_aeed070274c481919c2c057fa783c02d&account_id=personal).

## 1. The practical connection to your draft

Your draft represents trained states through the initialization flow:

$$
H_t^k=\varphi_{0,t}^{0}(Z_t^k).
$$

Here \(\varphi^0\) is random and comes from initialization; \(Z^k\) is the training-induced motion in the transformed coordinates. It also depends on that randomness. This suggests treating a seed as generating an entire training response, including an entire loss-versus-learning-rate curve.

It motivates three empirical questions:

1. **Does the loss curve become less random with scale?**
2. **Do its near-optimal learning rates become less random?**
3. **Does the same realization give compatible hyperparameters at two scales?**

These are different. The first concerns fluctuations of a function, the second a nonlinear statistic of that function, and the third its joint distribution across architectures.

### What the weak-error estimate measures

In the draft, the characteristic approximation scale is

$$
\frac{1}{L}+\frac{1}{\sqrt{LM}},
$$

for expectations of admissible smooth observables of the trained forward/backward variables, with a fixed training horizon and fixed state dimension. In the attention construction, the units are heads, so \(M=H\).

This is an error **between the finite model's law and its limiting law**. It is not a formula for

$$
\operatorname{Var}_s(\eta_s^\star)
\quad\text{or}\quad
\operatorname{Var}_s\!\left(
\log_2\eta_s^\star(L)-\log_2\eta_s^\star(L_0)
\right).
$$

If a bounded smooth observable and its square are covered, weak convergence can imply convergence of its variance to the variance of the limiting observable. That limiting variance need not be zero. Extending this to unbounded observables requires moment control; extending it to an LR optimizer requires control of the whole LR-dependent curve and its minima.

**The practical hypothesis is therefore about how random training responses behave across scale—not simply whether errors decay at the theorem's rate.**

### Why a stochastic limit does not predict a plateau of optimal-LR variance

Consider two illustrative loss curves, with \(x=\log_2\eta\):

$$
F_s(x)=(x-a)^2+C_s,
\qquad
\widetilde F_s(x)=(x-a-Z_s)^2.
$$

Both are random. In the first, randomness only shifts the loss vertically, and every seed has the same optimum \(a\). In the second, the optimum is \(a+Z_s\), so its variance is \(\operatorname{Var}(Z_s)\).

A random Neural Stochastic Flow could affect the loss curve in either way, or in a more complicated way. The experiment must determine which components of the randomness change the preferred hyperparameter.

Similarly, a random optimum may transfer perfectly under an appropriate coupling if proxy and target approach the same random curve. Persistent randomness and failed transfer are not equivalent.

## 2. Define “hyperparameter variance” before measuring it

Start with the base learning rate, after the prescribed per-module scaling factors have been applied. Let

$$
x_s^\star(W,L,d_{\mathrm{head}})
=
\arg\min_x F_s(W,L,d_{\mathrm{head}},x),
\qquad x=\log_2\eta,
$$

where \(F_s\) is final validation loss at a specified token horizon. Keep initialization randomness separate from data-order randomness.

| Quantity | Scientific question | Interpretation |
|---|---|---|
| \(\operatorname{Var}_s F_s(x)\) at fixed \(x\) | Does loss become more reproducible? | Includes vertical changes that may not affect tuning. |
| \(\operatorname{Var}_s x_s^\star\) | Does the preferred LR concentrate? | Sensitive to flat curves and estimation error. |
| \(\operatorname{Var}_s e_s\), where \(e_s=x_s^\star(L)-x_s^\star(L_0)\) | Is the change in preferred LR reproducible? | Depends on both marginal fluctuations and cross-depth coupling. |
| Distribution of target regret \(r_s\) | Is imperfect transfer practically costly? | Expressed in validation-loss units. |
| Regret when a proxy-selected LR is used on a **new target seed** | Does cheap tuning generalize to a fresh training run? | The most direct operational test. |

Also distinguish

$$
\arg\min_x \mathbb E_s F_s(x)
\quad\text{from}\quad
\mathbb E_s[\arg\min_x F_s(x)].
$$

The first chooses one LR for future runs. The second describes the average location of seed-specific optima. They need not coincide.

For practical hyperparameter selection, use the first as the main population target and the distribution of the second as a diagnostic.

### Variance of the transferred shift requires joint information

At fixed \(W,d_{\mathrm{head}}\),

$$
\operatorname{Var}(e_s)
=
\operatorname{Var}(x_s^\star(L))
+
\operatorname{Var}(x_s^\star(L_0))
-
2\operatorname{Cov}(x_s^\star(L),x_s^\star(L_0)).
$$

This identity is a central link between the draft and practice. A stochastic-flow viewpoint suggests that the covariance between scales may be as informative as either variance.

Your current \(\texttt{same_integer}\) protocol provides a reproducible computational pairing. It does **not** establish that models of different depths discretize the same random field. It is still useful, but report the marginal variances and the observed covariance separately.

For fresh proxy and target initialization draws that are independent conditional on the fixed data sequence, that covariance is zero. A deliberately coupled initialization can yield a different transfer-variance question.

## 3. What to test with fixed head dimension

Your proposed design is:

$$
d_{\mathrm{head}}\text{ fixed},\qquad
(W,L)\text{ varied},\qquad
H=W/d_{\mathrm{head}},
$$

repeated for several head dimensions. Keep it: it is a useful practical design, and it connects directly to the head-scaling experiments in repository paper #7.

However, the draft's attention example fixes the token embedding dimension \(d\) and token count \(n\), and increases the number of full-state heads \(H\), with state dimension \(D=nd\). In the practical model, increasing \(W\) changes the residual-stream dimension as well as the head count. Thus, fixed \(d_{\mathrm{head}}\) is not the same as fixed \(D\).

This does not invalidate the practical experiment. It determines what it can claim: an empirical investigation motivated by the stochastic-flow picture, rather than a direct numerical verification of its fixed-\(D\) theorem.

| Aspect | Draft's attention construction | Practical campaign |
|---|---|---|
| Width-like variable | Number of full-state heads \(H\) at fixed \(d\) | Residual width \(W\), with \(H=W/d_{\mathrm{head}}\) |
| Architecture | Attention-only encoder construction | Causal decoder with attention and SwiGLU |
| Normalization | Configuration-wide LayerNorm in the stated corollary | Tokenwise RMSNorm |
| Updates | Gradient-based rule with bounded smooth adjoint clipping | AdamW, without that clipping |
| Training horizon | Fixed number of steps in the convergence statement | Finite pretraining token budget |
| Observable | Smooth functions of states and adjoints | Validation loss curves and fitted optima |

The draft explicitly flags tokenwise LayerNorm as outside the stated theorem. It should therefore not be treated as already proving the practical RMSNorm case.

### Practical hypotheses to distinguish

**H1 — Concentration of preferred LR.** At fixed depth and head dimension, \(\operatorname{Var}_s x_s^\star\) decreases with width. Measure the rate if the scale range supports one; do not assume \(1/W\).

**H2 — Scale-dependent correlation.** The proxy and target optima become more correlated under a specified pairing, so the transfer-shift variance decreases even if both marginal variances remain appreciable.

**H3 — Persistent useful variability.** Some dispersion of near-optimal hyperparameters remains at larger scales and causes measurable regret when tuning is transferred to a new seed.

**H4 — Apparent variability from flatness.** Fitted optima vary substantially, but near-optimal intervals overlap and transfer regret is negligible.

**H5 — Dependence on training duration or implementation.** The conclusion changes at a longer horizon, after a precision change, or under a corrected optimizer/module scaling rule.

Compare \(\alpha=1/2\) and \(\alpha=1\) through these hypotheses. A difference is informative, but it does not by itself identify stochastic depth noise as the cause. The parameterizations also change learning dynamics, loss-curve curvature, and potentially regularization effects.

At fixed \(W\), changing \(d_{\mathrm{head}}\) changes both the head count and attention geometry. Because the implementation uses \(q\cdot k/d_{\mathrm{head}}\), record attention-logit scales and entropy on selected configurations. A difference across head dimensions should not automatically be attributed only to the number of averaged heads.

## 4. A mechanism to measure: random slope divided by curvature

Near an isolated interior minimum, write

$$
F_s(x)=\overline F(x)+\delta_s(x),
\qquad
\overline F(x)=\mathbb E_s F_s(x),
\qquad
x^\star=\arg\min_x\overline F(x).
$$

Expanding \(F_s'(x_s^\star)=0\) around \(x^\star\), when the perturbation is small in the relevant derivatives and curvature is nonzero, gives

$$
x_s^\star-x^\star
\approx
-\frac{\delta_s'(x^\star)}{\overline F''(x^\star)}.
$$

Consequently,

$$
\operatorname{Var}(x_s^\star)
\approx
\frac{\operatorname{Var}(\delta_s'(x^\star))}
     {[\overline F''(x^\star)]^2}.
$$

This suggests a concrete explanatory analysis:

- Estimate variation in loss-curve slope near the common optimum.
- Estimate the curvature of the seed-mean curve.
- Compare their combination with observed optimum dispersion across scales.

A shrinking loss variance need not imply a shrinking optimizer variance: curvature may shrink too. Conversely, random vertical shifts can give large loss variance and little optimizer variance.

For a target curve with local curvature \(c_s>0\), the loss penalty from a nearby transferred optimum is approximately

$$
r_s \approx \frac{c_s}{2}e_s^2.
$$

These are local approximations, not asserted theorems for the full training pipeline. Flat, multimodal, poorly bracketed, or divergent curves require direct regret and near-optimal-set measurements.

The principle already has close antecedents in #17 and #74. Applying it to the observed width-depth-head behavior would connect your theory-informed intuition to measurable mechanisms.

## 5. What the current Stage S can answer, and how to strengthen it

The supplied Stage S setup specifies fixed data order, 50M tokens, five LR values, eight initialization seeds in \(\texttt{var}\), and three in \(\texttt{scale}\). Its main width grid is \(128,256,512\), with \(d_{\mathrm{head}}=16,64\), depths \(8\to16\), and a selected depth-32 extension.

Treat it as a pilot for the hypotheses above.

| Existing element | Useful result | Limitation / next action |
|---|---|---|
| Eight initialization seeds per variance cell | Initial estimate of variability and covariance | Uncertain variance estimates; add seeds selectively where conclusions depend on them. |
| Five half-octave LR values | Broad curve shape and approximate minimum | Flag boundary optima, nonconvex fits, and shallow minima; refine locally where needed. |
| Fixed data order | Initialization variability conditional on one training sequence | Add a smaller data-order experiment before making claims about total training variability. |
| Identical repeats at the central LR | Numerical repeatability at that LR | Repeat some whole curves to assess its effect on fitted optima. |
| Depths 8 and 16 | A concrete transfer contrast | Insufficient for a depth exponent; intermediate/deeper values are needed for a rate claim. |
| Several widths at fixed head dimension | A practical head/width scaling trend | Does not isolate residual dimension from head count. |
| A shared depth-8 baseline for both alpha choices | Efficient matched comparison | Resampling must preserve the shared-baseline dependence. |

For orientation, under ideal independent Gaussian observations, the relative standard error of a sample variance is \(\sqrt{2/(S-1)}\): approximately 53% with 8 seeds, 37% with 16, and 25% with 32. Actual uncertainty can be larger when optima are fitted noisily or distributions are non-Gaussian. This motivates adaptive repetition, not a universal minimum seed count.

Bootstrap entire seed-indexed LR curves, preserving any intended proxy-target pairing and shared baselines. Do not bootstrap each LR independently: the same initialization induces correlated losses along the curve.

Avoid mechanically subtracting the central-LR duplicate variance from \(\operatorname{Var}(e_s)\). The fitted vertex is nonlinear, and its error depends on noise across the whole curve.

### Minimal figure set

1. **Loss curves across seeds:** a few representative cells, showing whether randomness shifts curves vertically or horizontally.
2. **Marginal optimal-LR dispersion:** \(\operatorname{Var}_s x_s^\star\) versus \(W\), separately for each \(L,d_{\mathrm{head}},\alpha\).
3. **Transfer decomposition:** mean shift, shift variance, and proxy-target covariance.
4. **Practical regret:** target penalty when tuning on a proxy, including evaluation on fresh target seeds.
5. **Slope/curvature diagnostic:** does the local perturbation approximation explain which cells have unstable optima?

These figures would turn “there is seed variance” into an explanation of when that variance affects tuning.

## 6. A small bridge experiment, if you want a closer test of the draft

Keep the practical Transformer study as the main experiment. Add a modest controlled experiment only if you need to identify the stochastic-flow mechanism more directly:

- Use a model matching the draft's scaling and fixed state dimension.
- Increase depth and the number of units or heads independently.
- Examine the distribution of smooth outputs and entire LR curves after a small fixed number of training steps.
- For paired cross-depth comparisons, explicitly specify how fine and coarse models share their random initialization; verify the correct marginal initialization laws.
- Compare independent and coupled pairs.

This would distinguish convergence toward a random response from concentration toward a deterministic response. It should not consume most of the practical study's compute.

For the theorem's weak rate, compare averaged smooth observables against a sufficiently resolved reference and account for the reference error. Do not substitute a pathwise distance or an optimizer variance for the observable in the theorem.

## 7. Which papers now matter most, and why

| Reading order | Repository entry | Connection to the practical question |
|---|---|---|
| 1 | #7 — Infinite Limits of Multi-head Transformer Dynamics | The most direct architecture/head-scaling precedent, including multiple initializations. |
| 2 | #60 — Feature-Learning Networks Are Consistent Across Widths | Separate systematic finite-width changes from seed-dependent fluctuations. |
| 3 | #16 — Quantifying Hyperparameter Transfer | Useful transfer metrics; its fixed-depth, single-seed experiments leave a concrete extension. |
| 4 | #17 and #74 — Linear-model optimal-LR fluctuations | Connect random training dynamics to the optimizer of a loss curve. |
| 5 | #8 and #44 — CompleteP and Complete^(d)P | Implement the comparison correctly and understand the competing empirical depth-transfer findings. |
| 6 | #5 and #6 — Depth-muP limits | Explain why the depth scaling suggests a stochastic-dynamics question. |
| 7 | #14 — Mechanisms of Fast Hyperparameter Transfer | Relate the measured variability and regret to the value of proxy tuning. |
| 8 | #11, #61 and #62 | Candidate diagnostics involving optimization geometry, function-space updates, and feature-learning strength. |
| 9 | #43, #55–58 and #64 | Controls for embedding LR, decay, and optimizer scaling that may explain apparent variance changes. |

The literature does not leave all ingredients untouched: head-count/seed experiments exist (#7), finite-width bias/variance decompositions exist (#60), transfer-quality metrics exist (#16), and optimal-LR fluctuation results exist (#17, #74). Your practical opportunity is to study their intersection in depth-scaled Transformers and explain the observed behavior.

### Relevant references from the draft outside the repository list

These help interpret the experiment; they do not replace the empirical papers above.

- [The Hidden Width of Deep ResNets](https://arxiv.org/abs/2509.10167): a fixed-embedding-dimension Mean-ODE comparison. It clarifies why unit count and residual dimension must be distinguished. The current version states an output error involving \(1/L+1/\sqrt{LM}\); compare the precise error metric before using the \(1/(LM)\) entry in the draft's heuristic table.
- [ResNets of All Shapes and Sizes](https://arxiv.org/abs/2603.18168): makes embedding-dimension dependence explicit in a different scaling regime. It motivates investigating changes in \(W\), rather than silently treating the fixed-state-dimension constants as uniform.
- [Feature Learning Dynamics in Infinite-Depth Neural Networks](https://arxiv.org/abs/2512.21075): studies forward/backward correlations under Depth-muP. Useful when interpreting correlations created during training, rather than assuming independent random contributions.
- [Uniform Scaling Limits in AdamW-Trained Transformers](https://arxiv.org/abs/2605.11059): an optimizer- and attention-specific comparison in an ODE regime. Relevant to bridging simplified dynamics and practical adaptive optimization.

## 8. What to conclude from possible outcomes

| Observation | Supported interpretation | What is not established |
|---|---|---|
| Preferred-LR variance decreases with width | Tuning becomes more reproducible in the tested regime | A universal \(1/W\) law |
| Marginal variance persists but paired shift variance decreases | Proxy and target fluctuations increasingly cancel under this pairing | Reliability for independent new target seeds |
| Optimal-LR variance is large but regret is tiny | Precise LR identification is unnecessary in these cells | Failure of useful transfer |
| Variance and regret both persist | Seed variability is operationally relevant | Proof that a stochastic-flow limit alone causes it |
| Alpha choices differ in slope variance or curvature | A measurable mechanism for different tuning reliability | A causal attribution to residual scaling independent of the other prescribed rules |
| Behavior changes at a longer token horizon | Short-run tuning statistics do not fully predict longer training | Failure of a fixed-horizon limiting theorem |

A suitable framing for the empirical part is:

> Motivated by the random limiting dynamics of Depth-muP, we investigate how the distribution of learning-rate response curves changes with width and depth. At fixed head dimension, we separate fluctuations of the preferred learning rate, systematic transfer shifts, and the resulting loss penalty, and compare these effects across residual parameterizations.

This connects the manuscript to practice while keeping the testable claims distinct from the theorem.

## 9. Paper-by-paper guide: all 74 repository entries

The entries below retain the complete repository coverage. Their priorities concern the practical variance/transfer project: **A = core reading**, **B = useful explanation or control**, **C = peripheral or later extension**. “Remaining question” identifies a distinction from the results checked, not a guarantee that every appendix excludes the topic.

Primary abstracts/publication records were checked for broad screening, with relevant full-text checks for the closest results. Some OpenReview sources were available only through primary indexed excerpts; entry #70 remains metadata-level. The original repository snapshot had README SHA `9eae34361370713c2ceebd6bef73c085f3ca9664`; blogs, talks, and software resources are outside this 74-entry count.

### Key papers (width-only μP)

#### 1. Tensor Programs IV: Feature Learning in Infinite-Width Neural Networks

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2011.14522)

**What it treats:** Establishes feature-learning infinite-width parameterizations and contrasts them with kernel limits.

**Why it matters for you:** Provides the basic reason to expect comparable training across widths.

**Remaining question / limit of relevance:** A nontrivial limiting dynamics does not itself quantify finite-width fluctuations of a depth-transferred optimum.

#### 2. Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer

**Priority A.** [Paper / repository link](https://arxiv.org/abs/2203.03466)

**What it treats:** Introduces practical zero-shot transfer from cheap proxy models to larger targets.

**Why it matters for you:** Your experiment measures the reliability of the operation this paper makes useful.

**Remaining question / limit of relevance:** Extend the proxy-to-target protocol to distributions of transfer error across depth and fixed-head-dimension families; simply showing transfer is not new.

#### 3. Tensor Programs IVb: Adaptive Optimization in the Infinite-Width Limit

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2308.01814)

**What it treats:** Extends infinite-width feature-learning analysis to adaptive optimizers.

**Why it matters for you:** AdamW needs its own parameter and update scaling; SGD prescriptions cannot simply be copied.

**Remaining question / limit of relevance:** Adaptive infinite-width dynamics alone do not supply your finite-width, finite-depth LR variance law.

### Depth extensions

#### 4. Depth Dependence of μP Learning Rates in ReLU MLPs

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2305.07810)

**What it treats:** Analyzes depth dependence of maximal-update learning rates in fully connected ReLU networks, using an early-update criterion.

**Why it matters for you:** Shows why depth cannot be ignored even after width scaling is corrected.

**Remaining question / limit of relevance:** Its plain-network setup and update criterion differ from residual Transformer training and final validation-loss minimization; do not import its depth exponent unchanged.

#### 5. Tensor Programs VI: Feature Learning in Infinite-Depth Neural Networks

**Priority A.** [Paper / repository link](https://arxiv.org/abs/2310.02244)

**What it treats:** Develops infinite-depth feature-learning theory and examines the tension between feature diversity and learning within residual blocks.

**Why it matters for you:** Supplies the theoretical baseline for comparing depth parameterizations.

**Remaining question / limit of relevance:** Your target is finite-scale reliability of optimized hyperparameters. A limiting feature-learning classification is not a distributional theorem for that statistic.

#### 6. Depthwise Hyperparameter Transfer in Residual Networks: Dynamics and Scaling Limit

**Priority A.** [Paper / repository link](https://arxiv.org/abs/2309.16620)

**What it treats:** Studies depth transfer through residual dynamics and scaling limits.

**Why it matters for you:** Connects residual normalization to depth-stable training and motivates a width-by-depth design.

**Remaining question / limit of relevance:** Finite approximation of states or kernels is not automatically a rate for an LR argmin; loss sensitivity and curvature must enter.

#### 7. Infinite Limits of Multi-head Transformer Dynamics

**Priority A.** [Paper / repository link](https://arxiv.org/abs/2405.15712)

**What it treats:** Separates large-head-count and large-head-dimension Transformer limits. Figure 4 varies head count at fixed head dimension and averages ten initializations.

**Why it matters for you:** This is the closest architectural precedent for your fixed-d_head slices.

**Remaining question / limit of relevance:** It already studies seed-dependent loss/prediction fluctuations. Your extension is the distribution and cost of LR transfer across depth, under your language-model and AdamW protocol.

#### 8. Don’t be lazy: CompleteP enables compute-efficient deep transformers

**Priority A.** [Paper / repository link](https://arxiv.org/abs/2505.01618)

**What it treats:** CompleteP combines depth-wise transfer with non-lazy learning inside Transformer layers.

**Why it matters for you:** It supplies the central parameterization and the reason to compare residual-scaling choices.

**Remaining question / limit of relevance:** Measure finite-size bias, seed variability, and target-loss regret. Its non-laziness argument should not be interpreted as a theorem that every finite-model optimal LR is seed-independent.

#### 9. Width and Depth Limits Commute During Training

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2610.30729)

**What it treats:** The current title specifies linear residual networks; it establishes commuting width/depth training limits under its assumptions.

**Why it matters for you:** Motivates testing whether finite-scale conclusions depend on the path through the width-depth plane.

**Remaining question / limit of relevance:** A commuting-limit result in linear networks does not establish rates or LR-optimizer fluctuations for nonlinear Transformers.

#### 10. Sliding Networks: A Family of Residual Structures Preserving Feature Learning and Feature Diversity

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2610.33840)

**What it treats:** Introduces residual structures intended to preserve both feature learning and diversity.

**Why it matters for you:** Suggests that the tension between these properties may depend on architecture and initialization, not only a scalar residual exponent.

**Remaining question / limit of relevance:** A useful later architecture comparison, but changing residual structure would expand your initial study substantially.

### Understanding hyperparameter transfer

#### 11. Super Consistency of Neural Network Landscapes and Learning Rate Transfer

**Priority A.** [Paper / repository link](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ba1d33849b963efc6b5d3082ad68f480-Abstract-Conference.html)

**What it treats:** Studies consistency of optimization geometry, including sharpness, across scales.

**Why it matters for you:** Offers a possible mechanism behind stable useful learning-rate ranges.

**Remaining question / limit of relevance:** Parameter-space Hessian sharpness is different from curvature of final loss as a function of the training LR. Measure or distinguish both; neither alone specifies seed-wise transfer regret.

#### 12. On the Provable Separation of Scales in Maximal Update Parameterization

**Priority B.** [Paper / repository link](https://openreview.net/forum?id=csB1njlpjM) · [Accessible primary version](https://proceedings.mlr.press/v267/hong25h.html)

**What it treats:** Proves a separation of scales under maximal-update parameterization in its analyzed setting.

**Why it matters for you:** Motivates investigating whether useful tuning information stabilizes before final performance does.

**Remaining question / limit of relevance:** Do not assume the theorem establishes your Transformer seed statistics or that a short-token pilot always selects the long-token optimum.

#### 13. A Proof of Learning Rate Transfer under μP

**Priority A.** [Paper / repository link](https://arxiv.org/abs/2511.01734)

**What it treats:** Proves learning-rate transfer in a linear-network setting.

**Why it matters for you:** Provides a direct mathematical antecedent for convergence of an optimal LR, beyond bounded update sizes.

**Remaining question / limit of relevance:** The extension to joint width-depth limits, attention, adaptive optimization, and quantitative fluctuation laws remains a separate problem.

#### 14. Understanding the Mechanisms of Fast Hyperparameter Transfer

**Priority A.** [Paper / repository link](https://openreview.net/forum?id=Q7mLKxQ8qk) · [Accessible primary version](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6a9ac2ea5d562e5c17dba42d3ae34751-Abstract-Conference.html)

**What it treats:** Formalizes fast hyperparameter transfer and gives both positive examples and failures, including failures under muP.

**Why it matters for you:** Makes the economic question precise: when does cheap tuning actually save compute at acceptable performance?

**Remaining question / limit of relevance:** Your study can test fast-transfer behavior across depth and seeds; mere boundedness or apparent alignment of optimal LRs is a weaker conclusion.

#### 15. Optimal learning rate scaling depends on data in deep scalar linear networks

**Priority B.** [Paper / repository link](https://openreview.net/forum?id=ij3ZS20xMS) · [Accessible primary version](https://arxiv.org/abs/2607.07884)

**What it treats:** Shows data-dependent optimal LR scaling in deep scalar linear models.

**Why it matters for you:** Motivates checking whether apparent depth laws survive a change of data or task.

**Remaining question / limit of relevance:** This is not a general law for Transformer head dimensions; it cautions against declaring a universal exponent from one corpus.

#### 16. Quantifying Hyperparameter Transfer and the Importance of Embedding Layer Learning Rate

**Priority A.** [Paper / repository link](https://arxiv.org/abs/2605.21486)

**What it treats:** Defines quantitative transfer metrics and investigates embedding-LR effects in AdamW Transformers.

**Why it matters for you:** Direct precedent for evaluating transfer quality rather than only plotting minima.

**Remaining question / limit of relevance:** The limitations explicitly specify fixed depth and one seed per configuration. Your depth-and-seed study addresses a stated empirical limitation; the proposed metrics themselves are prior work.

#### 17. Fast Learning Rate Transfer for Gradient Descent in Sketched Linear Regression

**Priority A.** [Paper / repository link](https://openreview.net/forum?id=WMHm9bkItE) · [Accessible primary version](https://openreview.net/attachment?id=WMHm9bkItE&name=pdf)

**What it treats:** In sketched linear regression, derives a CLT for optimal LR and tuned loss at fixed optimization horizon, and analyzes growing horizons.

**Why it matters for you:** Direct theoretical precedent for studying randomness of the optimal learning rate.

**Remaining question / limit of relevance:** Your contribution must concern the nonlinear Transformer/depth setting or a new mechanism; claiming the first study of optimal-LR fluctuations would be incorrect.

### Spectral perspective

#### 18. A Spectral Condition for Feature Learning

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2310.17813)

**What it treats:** Expresses feature-learning conditions through spectral scaling of weights and updates.

**Why it matters for you:** Provides implementation diagnostics for checking whether a parameterization behaves as intended.

**Remaining question / limit of relevance:** Spectral update conditions do not by themselves identify the best finite-budget LR or its seed variance.

#### 19. Extending μP: Spectral Conditions for Feature Learning Across Optimizers

**Priority B.** [Paper / repository link](https://openreview.net/forum?id=TfJ67nPJl2) · [Accessible primary version](https://www.opt-ml.org/papers/2025/paper123.pdf)

**What it treats:** Extends spectral feature-learning conditions across several optimizer families.

**Why it matters for you:** Motivates optimizer-specific coordinate/update checks before interpreting a failed transfer experiment.

**Remaining question / limit of relevance:** The primary practical value is excluding implementation and optimizer-scaling errors, not providing a law for your transfer-error statistic.

#### 20. Spectral Condition for $\mu$P under Width–Depth Scaling

**Priority B.** [Paper / repository link](https://openreview.net/forum?id=HTYA4vOKbD) · [Accessible primary version](https://arxiv.org/abs/2603.00541)

**What it treats:** Extends spectral parameterization conditions to width-depth scaling and distinguishes residual-block structures.

**Why it matters for you:** Relevant to whether all matrices inside your attention and feedforward blocks receive compatible scaling.

**Remaining question / limit of relevance:** These conditions concern updates and feature learning; a joint empirical distribution of LR shift and regret still requires measurement.

#### 21. Towards a Principled Muon under μ𝖯: Ensuring Spectral Conditions throughout Training

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2601.01306)

**What it treats:** Develops a Muon variant designed to maintain spectral conditions through training.

**Why it matters for you:** Shows why a coordinate check only at initialization may miss later failures.

**Remaining question / limit of relevance:** Useful if you add Muon; it is not necessary to broaden an initial AdamW study to another optimizer.

#### 22. Controlled LLM Training on Spectral Sphere

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2601.08393)

**What it treats:** Controls LLM weights and updates through spectral constraints.

**Why it matters for you:** An alternative route to stable deep training and a potential later baseline.

**Remaining question / limit of relevance:** It changes the training method; it does not isolate the fixed-head-dimension seed question under your current optimizer.

### Other optimisers

#### 23. On the Parameterization of Second-Order Optimization Effective Towards the Infinite Width

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2312.12226)

**What it treats:** Derives parameterization rules for second-order or matrix-preconditioned optimization, including damping considerations.

**Why it matters for you:** Shows that the transferable quantity depends on optimizer geometry.

**Remaining question / limit of relevance:** Relevant only if you extend beyond AdamW; its scaling prescriptions are not a direct replacement for your baseline.

#### 24. Effective Sharpness Aware Minimization Requires Layerwise Perturbation Scaling

**Priority C.** [Paper / repository link](https://openreview.net/forum?id=Qo6KUhQkPw) · [Accessible primary version](https://arxiv.org/abs/2411.00075)

**What it treats:** Studies layerwise perturbation scaling needed for effective sharpness-aware minimization.

**Why it matters for you:** An example where transferring LR alone omits another essential hyperparameter.

**Remaining question / limit of relevance:** For your current project, keep SAM out of the main grid; consider it only as an optimizer extension.

#### 25. Learning Rate Scaling across LoRA Ranks and Transfer to Full Finetuning

**Priority C.** [Paper / repository link](https://www.arxiv.org/abs/2602.06204)

**What it treats:** Studies learning-rate scaling across LoRA rank and transfer toward full fine-tuning.

**Why it matters for you:** Illustrates transfer across an architectural axis other than width or depth.

**Remaining question / limit of relevance:** Rank is not head dimension, and fine-tuning starts from learned weights. This is a separate extension, not direct evidence for pretraining seed concentration.

#### 26. Hyperparameter Transfer Enables Consistent Gains of Matrix-Preconditioned Optimizers Across Scales

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2512.05620)

**What it treats:** Studies cross-scale transfer for matrix-preconditioned optimizers and finite-width deviations.

**Why it matters for you:** Motivates distinguishing asymptotic prescriptions from finite-width LR drift.

**Remaining question / limit of relevance:** A useful comparison for optimizer dependence; your distinct target is depth transfer and repeated-seed uncertainty in a controlled head-scaling family.

#### 27. On the Width Scaling of Neural Optimizers Under Matrix Operator Norms I: Row/Column Normalization and Hyperparameter Transfer

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2603.09952)

**What it treats:** Analyzes width scaling using matrix operator norms and row/column-normalized updates.

**Why it matters for you:** Provides an alternative perspective on width-independent optimization behavior.

**Remaining question / limit of relevance:** Worst-case norm or smoothness control is not a prediction of the realized optimal-LR distribution in your AdamW models.

### Recurrent models

#### 28. On Feature Learning in Structured State Space Models

**Priority C.** [Paper / repository link](https://openreview.net/forum?id=aQv5AbN1wF) · [Accessible primary version](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9c7eeda2dc98e61baa9a5884afd231bc-Abstract-Conference.html)

**What it treats:** Investigates feature learning and scaling in structured state-space models.

**Why it matters for you:** Illustrates why architecture-specific derivation matters.

**Remaining question / limit of relevance:** State-space structure differs from attention; this does not motivate an additional factor in your initial Transformer grid.

#### 29. Local Loss Optimization in the Infinite Width: Stable Parameterization of Predictive Coding Networks and Target Propagation

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2411.02001)

**What it treats:** Studies stable infinite-width scaling for predictive coding and target propagation.

**Why it matters for you:** Shows that the learning rule itself changes the scaling problem.

**Remaining question / limit of relevance:** Its local objectives differ from backpropagated language-model loss; use as background, not as a direct competitor.

#### 30. On the Infinite Width and Depth Limits of Predictive Coding Networks

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2602.07697)

**What it treats:** Studies width-depth limits of predictive-coding networks and their relationship with backpropagation.

**Why it matters for you:** A conceptual analogue of joint-limit questions.

**Remaining question / limit of relevance:** The learning dynamics and assumptions differ; your head-dimension experiment does not test this paper's principal claim.

#### 31. Hyperparameter Transfer for Dense Associative Memories

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2605.10164)

**What it treats:** Develops transfer for dense associative memories with architecture-specific nonlinearities or shared structure.

**Why it matters for you:** Reminds you that width definitions and recurrence alter transfer rules.

**Remaining question / limit of relevance:** Peripheral to untied decoder-only Transformer depth transfer.

#### 32. Unlocking Feature Learning in Gated Delta Networks at Scale

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2606.04048)

**What it treats:** Analyzes scalable feature learning in gated delta networks.

**Why it matters for you:** An example of why gating and recurrent state require dedicated parameterizations.

**Remaining question / limit of relevance:** Not direct prior art on your dense attention seed statistic; reserve for a later cross-architecture project.

#### 33. DeepLoop: Depth Scaling for Looped Transformers

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2607.13491?utm_source=chatgpt.com)

**What it treats:** Studies depth scaling in looped Transformers.

**Why it matters for you:** Motivates distinguishing unique layer count from repeated applications of tied weights.

**Remaining question / limit of relevance:** Your untied-depth experiment cannot establish a rule for loops, where repeated weights introduce additional correlations.

#### 34. Loop-μP: Residual Scaling and Hyperparameter Transfer in Looped Transformers

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2606.18524?utm_source=chatgpt.com)

**What it treats:** Develops residual scaling and transfer for looped models.

**Why it matters for you:** Highlights that effective depth and parameter sharing interact.

**Remaining question / limit of relevance:** A later extension could compare tied and untied depth, but mixing them now would obscure the intended question.

### Mixture of Experts (MoEs)

#### 35. μ-Parametrization for Mixture of Experts

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2508.09752)

**What it treats:** Extends maximal-update parameterization to mixture-of-experts models.

**Why it matters for you:** Shows that expert structure introduces further scale choices.

**Remaining question / limit of relevance:** Expert count and routing are absent from your proposed dense-model study.

#### 36. Hyperparameter Transfer with Mixture-of-Experts Layers

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2601.20205)

**What it treats:** Studies transfer with MoE layers, including several model-scaling axes.

**Why it matters for you:** Provides an example of multi-axis dynamical analysis.

**Remaining question / limit of relevance:** It does not make expert count interchangeable with attention-head count; the routing mechanism changes the problem.

#### 37. How to Scale Mixture-of-Experts: From muP to the Maximally Scale-Stable Parameterization

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2605.14200)

**What it treats:** Distinguishes maximal updates from stronger scale-stability conditions in MoEs.

**Why it matters for you:** Supports the conceptual warning that a valid update scaling need not guarantee practical transfer.

**Remaining question / limit of relevance:** Use this as an analogy about criteria, not as direct evidence about dense Transformer seed variance.

#### 38. Why Routers Freeze: Infinite Width Learning Dynamics for Mixture of Experts

**Priority C.** [Paper / repository link](https://openreview.net/forum?id=AhwB471ARJ&referrer=%5Bthe%20profile%20of%20Volkan%20Cevher%5D(%2Fprofile%3Fid%3D~Volkan_Cevher1)) · [Accessible primary version](https://openreview.net/pdf/15b3c742282f44e4391eab235096849810cd08ff.pdf)

**What it treats:** Analyzes when routers freeze in infinite-width MoE dynamics and how finite-width effects can matter.

**Why it matters for you:** A cautionary example where fluctuations can affect qualitative learning behavior.

**Remaining question / limit of relevance:** Router symmetry breaking is not evidence that your dense attention optimum has the same fluctuation mechanism. Primary indexed abstract checked; full text was inaccessible.

### Other architectures

#### 39. u-μP: The Unit-Scaled Maximal Update Parametrization

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2407.17465)

**What it treats:** Combines unit-scaled activations with maximal-update parameterization.

**Why it matters for you:** Relevant when introducing low-precision training and comparing numerical behavior across widths.

**Remaining question / limit of relevance:** Stable numerical scales do not remove initialization variance; precision and parameterization should be controlled separately.

#### 40. μnit Scaling: Simple and Scalable FP8 LLM Training

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2502.05967)

**What it treats:** Studies simple scalable FP8 training through unit scaling.

**Why it matters for you:** Motivates treating numerical precision as an experimental factor when transferring implementations.

**Remaining question / limit of relevance:** FP8 results do not imply that your BF16 implementation preserves a small transfer-error signal. Validate a few complete LR curves across precision modes.

#### 41. Sparse maximal update parameterization: A holistic approach to sparse training dynamics

**Priority C.** [Paper / repository link](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3b6aaffec941f98930753fa6d6de7263-Abstract-Conference.html)

**What it treats:** Extends maximal-update ideas to sparse training.

**Why it matters for you:** Illustrates that sparsity changes the effective scaling axes.

**Remaining question / limit of relevance:** Not a direct motivation for the present dense width-depth grid; useful if sparsity becomes a later intervention.

#### 42. Scaling Diffusion Transformers Efficiently via μP

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2505.15270)

**What it treats:** Studies transfer in diffusion Transformers.

**Why it matters for you:** A possible future test of whether your conclusions generalize beyond autoregressive pretraining.

**Remaining question / limit of relevance:** Task and noise-conditioning differences prevent treating it as evidence for your current seed/depth law.

#### 43. Optimal Embedding Learning Rate in LLMs: The Effect of Vocabulary Size

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2506.15025)

**What it treats:** Examines the dependence of optimal embedding LR on vocabulary size.

**Why it matters for you:** Your fixed small vocabulary can influence which module controls the global LR optimum.

**Remaining question / limit of relevance:** Add a small embedding-LR sensitivity check before attributing all observed drift to head dimension or depth.

#### 44. Transfer Paramatters: Optimal per-Module Hyperparameters Across All Scaling Axes

**Priority A.** [Paper / repository link](https://openreview.net/forum?id=elB9k4nTL1) · [Accessible primary version](https://arxiv.org/abs/2512.22382)

**What it treats:** The repository's Transfer Paramatters entry corresponds to Completed Hyperparameter Transfer (Complete^(d)P), arXiv:2512.22382, covering modules and multiple scaling axes.

**Why it matters for you:** Direct practical baseline for correct depth, optimizer, batch, and duration conventions.

**Remaining question / limit of relevance:** Page 24's marginal loss quantiles vary other hyperparameters; they are not fixed-configuration seed variance. Repeated curves at fixed settings address a different question.

#### 45. GQA-μP: The Maximal Parameterization Update for Grouped Query Attention and Fully Sharded Data Parallel

**Priority B.** [Paper / repository link](https://openreview.net/forum?id=UJB2uOS9MR) · [Accessible primary version](https://arxiv.org/abs/2605.15290)

**What it treats:** Extends parameterization to grouped-query attention and associated implementation choices.

**Why it matters for you:** Shows why attention parameter sharing and dimensions must be specified explicitly.

**Remaining question / limit of relevance:** GQA grouping is not identical to changing d_head in ordinary multihead attention; use only if your architecture includes GQA.

#### 46. μLO: Compute-Efficient Meta-Generalization of Learned Optimizers

**Priority C.** [Paper / repository link](https://openreview.net/forum?id=f8z2bzOLK2) · [Accessible primary version](https://arxiv.org/abs/2406.00153)

**What it treats:** Uses muP to improve cross-scale generalization of learned optimizers.

**Why it matters for you:** Another example of using cheap models to make expensive-model optimization economical.

**Remaining question / limit of relevance:** Its learned optimizer and meta-training objective differ from your fixed AdamW protocol.

#### 47. Arithmetic-Mean μP for Modern Architectures: A Unified Learning-Rate Scale for CNNs and ResNets

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2510.04327)

**What it treats:** Proposes an arithmetic-mean maximal-update criterion for CNNs and residual networks.

**Why it matters for you:** Warns that different definitions of a maximal update can produce different LR scaling prescriptions.

**Remaining question / limit of relevance:** Compare definitions before comparing exponents; its update criterion is not automatically your final-loss optimum.

#### 48. Hyperparameter Transfer Laws for Non-Recurrent Multi-Path Neural Networks

**Priority B.** [Paper / repository link](https://openreview.net/forum?id=Q2tAR1xDFQ) · [Accessible primary version](https://arxiv.org/abs/2602.07494)

**What it treats:** Studies transfer laws in non-recurrent networks with multiple computational paths.

**Why it matters for you:** Motivates care about residual branches and effective path depth.

**Remaining question / limit of relevance:** The derived update-scale law should not be imported directly as a Transformer validation-loss law.

#### 49. μpscaling small models: Principled warm starts and hyperparameter transfer

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2602.10545)

**What it treats:** Studies principled width expansion and warm starts from trained small models.

**Why it matters for you:** Relevant if you later construct an explicit coupling between scales.

**Remaining question / limit of relevance:** Warm-started models have different initialization distributions from independent fresh training, so they are not a neutral seed-pairing device.

#### 50. Scaling Probabilistic Transformer via Efficient Cross-Scale Hyperparameter Transfer

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2604.25409)

**What it treats:** Studies cross-scale transfer for probabilistic Transformers.

**Why it matters for you:** A further architecture-specific application.

**Remaining question / limit of relevance:** Its probabilistic formulation and training task differ from your decoder-only baseline; peripheral to the main contribution.

#### 51. Learning Rate Transfer in Normalized Transformers

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2604.27077)

**What it treats:** Studies learning-rate transfer in normalized Transformer architectures.

**Why it matters for you:** Motivates recording precisely which normalization and residual conventions define each experimental family.

**Remaining question / limit of relevance:** Changing to a normalized architecture is a different comparison, not a harmless implementation detail.

#### 52. Hyperparameter Transfer in Graph Neural Networks

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2607.05017)

**What it treats:** Develops transfer rules for graph neural networks.

**Why it matters for you:** Illustrates how data and graph normalization enter scale prescriptions.

**Remaining question / limit of relevance:** No direct head/depth seed claim for language models follows from this setting.

#### 53. Maximal Update Parametrization and Zero-Shot Hyperparameter Transfer for Fourier Neural Operators

**Priority C.** [Paper / repository link](https://openreview.net/forum?id=fHt4Nau7FW) · [Accessible primary version](https://proceedings.mlr.press/v267/li25do.html)

**What it treats:** Develops maximal-update scaling for Fourier neural operators.

**Why it matters for you:** An example in which mode count and operator architecture determine the relevant scaling axes.

**Remaining question / limit of relevance:** Peripheral to the proposed Transformer experiment; do not expand the project to operator learning without a separate objective.

#### 54. ShellElastic: Scalable Elastic Pretraining with Simultaneous Maximal Updates and Hyperparameter Transfer

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2610.15124)

**What it treats:** Studies elastic pretraining with nested subnetworks and simultaneous maximal updates.

**Why it matters for you:** Relevant to later work on sharing training across widths or extracting subnetworks.

**Remaining question / limit of relevance:** Shared weights couple optimization across sizes. Those runs are not equivalent to independently trained architectures in your variance study.

### On weight decay

#### 55. How to set AdamW's weight decay as you scale model and dataset size

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2405.13698)

**What it treats:** Analyzes AdamW weight decay through its effective timescale and how that should change with training scale.

**Why it matters for you:** A fixed numerical decay coefficient need not keep regularization comparable when LR or duration changes.

**Remaining question / limit of relevance:** Your reported transfer error is conditional on a decay convention; document it and run a targeted sensitivity check.

#### 56. Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2505.13738)

**What it treats:** Studies weight-decay and batch-size scaling in LLM pretraining.

**Why it matters for you:** Motivates controlling batch, token horizon, and regularization together.

**Remaining question / limit of relevance:** Do not interpret a change induced by these axes as a pure width or depth effect.

#### 57. Weight Decay may matter more than muP for Learning Rate Transfer in Practice

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2510.19093)

**What it treats:** Argues that weight decay can be central to practical LR transfer.

**Why it matters for you:** A competing explanation if your preferred parameterization transfers better.

**Remaining question / limit of relevance:** Test whether the result survives a modest decay ablation; avoid claiming that a single residual exponent explains everything.

#### 58. Robust Layerwise Scaling Rules by Proper Weight Decay Tuning

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2510.15262)

**What it treats:** Studies layerwise decay rules and robustness of scaling.

**Why it matters for you:** Shows that weight decay may act differently across modules and scales.

**Remaining question / limit of relevance:** An auxiliary control, not a reason to run an enormous joint decay-by-LR-by-architecture sweep initially.

### Miscellaneous

#### 59. Lecture Notes on Infinite-Width Limits of Neural Networks

**Priority C.** [Paper / repository link](https://mlschool.princeton.edu/sites/g/files/toruqf5946/files/documents/Princeton___Lecture_Notes_0.pdf)

**What it treats:** Pedagogical notes on infinite-width limits and dynamical mean-field methods.

**Why it matters for you:** Useful for deriving which observables should concentrate and what the limiting objects are.

**Remaining question / limit of relevance:** Lecture notes provide foundations, not a direct empirical claim that your finite-scale optimizer concentrates.

#### 60. Feature-Learning Networks Are Consistent Across Widths At Realistic Scales

**Priority A.** [Paper / repository link](https://proceedings.neurips.cc/paper_files/paper/2023/hash/03600ae6c3392fd65ad7c3a90c6f7ce8-Abstract-Conference.html)

**What it treats:** Separates initialization-dependent output variance from systematic finite-width bias, and reports stronger deviations on harder tasks or later training.

**Why it matters for you:** The closest conceptual precedent for your mean-versus-variance decomposition.

**Remaining question / limit of relevance:** Its output/prediction decomposition does not automatically determine fluctuations of an argmin over learning rates.

#### 61. Function-Space Learning Rates

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2502.17405)

**What it treats:** Defines learning-rate calibration through function-space updates.

**Why it matters for you:** Provides an observable that could explain why nominally matched base LRs produce different behavior.

**Remaining question / limit of relevance:** Function-space update matching is a diagnostic or alternative transfer method; it is not itself seed-wise optimal-LR transfer.

#### 62. The Optimization Landscape of SGD Across the Feature Learning Strength

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2410.04642)

**What it treats:** Studies optimization geometry as feature-learning strength changes.

**Why it matters for you:** Motivates examining whether residual scaling changes the effective strength of feature learning as well as depth.

**Remaining question / limit of relevance:** An LR sweep alone may not distinguish those mechanisms; use selected representation/update diagnostics if you pursue this explanation.

#### 63. Over-Alignment vs Over-Fitting: The Role of Feature Learning Strength in Generalization

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2602.00827)

**What it treats:** Studies generalization as a function of feature-learning strength and excessive alignment.

**Why it matters for you:** Warns that stronger feature learning is not automatically better finite-budget generalization.

**Remaining question / limit of relevance:** Do not rank parameterizations solely by non-laziness; compare actual validation performance and transfer cost.

#### 64. Scaling Exponents Across Parameterizations and Optimizers

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2407.05872)

**What it treats:** Compares scaling exponents across parameterizations and optimizers, including the role of alignment assumptions.

**Why it matters for you:** Motivates checking the full optimizer prescription and not treating one conventional rule as inevitable.

**Remaining question / limit of relevance:** Its broad scaling comparison does not settle your conditional distribution across initialization seeds.

#### 65. Scaling Collapse Reveals Universal Dynamics in Compute-Optimally Trained Neural Networks

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2507.02119)

**What it treats:** Reports collapse of training dynamics under coordinated model and horizon scaling, including collapse below seed noise.

**Why it matters for you:** Strong motivation to compare transfer signals against the empirical noise floor.

**Remaining question / limit of relevance:** Collapse across jointly scaled training budgets is not the same experiment as fixed-token depth transfer.

#### 66. On the Surprising Effectiveness of Large Learning Rates under Standard Width Scaling

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2505.22491)

**What it treats:** Studies effective feature learning at large LRs under standard width scaling.

**Why it matters for you:** Motivates distinguishing the stability boundary from the LR minimizing final validation loss.

**Remaining question / limit of relevance:** A large stable LR is not necessarily an optimal LR; finite-time cross-entropy dynamics can complicate simple scaling interpretations.

#### 67. A thorough reproduction and evaluation of μP

**Priority B.** [Paper / repository link](https://openreview.net/forum?id=AFxEdJwQcp) · [Accessible primary version](https://www.research-collection.ethz.ch/entities/publication/27be2937-1c80-401e-88b4-549c4143ee96)

**What it treats:** A large reproduction and evaluation of muP across many architectures and scales.

**Why it matters for you:** Demonstrates that empirical reliability and generalization deserve independent testing.

**Remaining question / limit of relevance:** A new paper needs a sharper question than another broad reproduction; your specific fluctuation/regret analysis can provide it.

#### 68. The lazy (NTK) & rich (μP) regimes: A gentle tutorial

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2404.19719)

**What it treats:** A tutorial contrasting lazy and rich feature-learning regimes.

**Why it matters for you:** Useful background for interpreting the parameterizations.

**Remaining question / limit of relevance:** Not an independent empirical result establishing depth-transfer robustness or a new seed-variance law.

#### 69. An Empirical Study of μP Learning Rate Transfer

**Priority A.** [Paper / repository link](https://arxiv.org/abs/2404.05728)

**What it treats:** An empirical study of muP LR transfer with practical Transformer ablations.

**Why it matters for you:** A close methodological precedent for checking which implementation details make transfer work.

**Remaining question / limit of relevance:** Your additional focus should be repeated-seed depth transfer across head-dimension slices, rather than width transfer alone.

#### 70. μP for RL: Mitigating Feature Inconsistencies During Reinforcement Learning

**Priority C.** [Paper / repository link](https://openreview.net/forum?id=Wuy631kHwH)

**What it treats:** The repository lists an RL application under this title; the original OpenReview text was not accessible in this review.

**Why it matters for you:** It appears related to the CompleteP-for-RL entry below, but I do not count it as independent corroboration.

**Remaining question / limit of relevance:** Metadata-level assessment only. Verify the relationship between submission versions before citing a distinct result.

#### 71. MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies

**Priority C.** [Paper / repository link](https://arxiv.org/abs/2404.06395)

**What it treats:** Uses scalable training strategies, including small-model experimentation, in practical language-model development.

**Why it matters for you:** Supports the practical value of inexpensive proxy tuning.

**Remaining question / limit of relevance:** An application case does not isolate the distribution of finite-scale transfer error; your proposed controlled experiment serves a different purpose.

#### 72. CompleteP for RL: Maintaining Feature Learning When Scaling Deep Reinforcement Learning

**Priority C.** [Paper / repository link](https://openreview.net/forum?id=3uXAGWqCny) · [Accessible primary version](https://proceedings.mlr.press/v306/lee26ai.html)

**What it treats:** Tests rich versus lazy parameterizations in reinforcement learning with nonstationary, policy-dependent data.

**Why it matters for you:** A possible future generalization beyond fixed-corpus pretraining.

**Remaining question / limit of relevance:** Your fixed-data experiment cannot establish RL transfer; initialization, data, and policy randomness are intertwined there.

#### 73. Quantitative Gaussian-process Limits of Tensor Programs

**Priority B.** [Paper / repository link](https://arxiv.org/abs/2607.06290)

**What it treats:** Gives quantitative Gaussian-process approximation results for tensor programs.

**Why it matters for you:** A source of techniques for quantitative finite-width approximation.

**Remaining question / limit of relevance:** A GP approximation for specified random programs is not automatically a theorem about adaptive training, feature-learning dynamics, or the LR argmin.

#### 74. Fast Learning Rate Transfer in Shallow Linear Networks at Growing Training Horizons

**Priority A.** [Paper / repository link](https://arxiv.org/abs/2609.35029)

**What it treats:** Derives optimal-LR distributions and transfer rates in a shallow linear model, including growing training horizons under spectral assumptions.

**Why it matters for you:** Direct precedent for relating finite-width perturbations, LR sensitivity, and local curvature.

**Remaining question / limit of relevance:** Your nonlinear depth/head experiment can test whether analogous mechanisms are informative; its theorem and horizon condition should not be asserted for Transformers.

## Source checks supporting the practical interpretation

- #7: Section 3.3, Figure 4 and caption; fixed head dimension, ten initializations, and prediction convergence. Section 3.4 distinguishes residual-scaling limits. [PDF](https://arxiv.org/pdf/2405.15712).
- #14: Introduction and framework for fast transfer; distinguishes asymptotic usefulness from a valid parameterization. [Conference PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/6a9ac2ea5d562e5c17dba42d3ae34751-Paper-Conference.pdf).
- #16: Section 8, limitations on PDF page 10: fixed depth and one random seed per configuration. [PDF](https://arxiv.org/pdf/2605.21486).
- #17: Primary indexed workshop abstract explicitly states a CLT for optimal LR and optimized loss. [Workshop PDF](https://openreview.net/attachment?id=WMHm9bkItE&name=pdf). [Author publication record](https://nikhilgsh.github.io/publications/).
- #44: Figure 18 on PDF page 24 describes marginal quantiles across independently sampled hyperparameters. Section D.3 uses different seeds, affecting both initialization and data order, across search trials. Randomizing a search trial is not repeated-seed estimation at a fixed configuration. [PDF](https://arxiv.org/pdf/2512.22382).
- #60: Primary abstract explicitly distinguishes initialization variance from finite-width bias. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/03600ae6c3392fd65ad7c3a90c6f7ce8-Abstract-Conference.html).
- #74: Abstract and model/theoretical sections establish the restricted shallow-linear, full-batch setting and growing-horizon assumptions. [PDF](https://arxiv.org/pdf/2609.35029).

For designing the experiment, combine #7's head-scaling perspective, #60's bias/variance distinction, #16's transfer metrics, and #17/#74's analysis of random optima.

