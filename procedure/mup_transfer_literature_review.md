# Where your width–depth–head experiment fits in the muP literature

Prepared for Hugo Koubbi — 13 November 2026.

## Scope and evidential limits

This review covers all **74 paper/lecture-note entries** in the paper sections of [francesco-innocenti/mup-papers](https://github.com/francesco-innocenti/mup-papers), in repository order. It excludes the separate blog, talk, and software resources. The README snapshot retrieved had SHA `9eae34361370713c2ceebd6bef73c085f3ca9664`. Entries are not necessarily 74 independent works: titles and submission versions can overlap.

I checked primary abstracts or publication records for the broad screening, and relevant full-text passages for the central claims. The specific checks include Transformer head/seed experiments (#7), fast-transfer definitions (#14), stated experimental limitations (#16), and the sensitivity/search appendix of Complete^(d)P (#44). Some workshop/OpenReview material was accessible only as primary indexed excerpts; #70 remains metadata-level. This is a literature-positioning review, not an exhaustive proof-and-appendix audit of every paper.

**A remaining question below means a distinction from the results checked, not a certified claim that no author has ever studied it.** Publication-quality novelty claims need comparison against the full closest papers and their newer citing literature.

## Your actual research question

For each fixed head dimension d_head, vary model width W and depth L, with H = W/d_head attention heads; repeat for several d_head. Compare fully specified depth parameterizations, particularly the residual-scaling choices alpha = 1/2 and alpha = 1. Study how reliable hyperparameter transfer is across initializations, at a specified training horizon.

The potentially useful contribution is **a quantitative account of finite-scale depth-transfer bias, variability, and performance cost in Transformers**, conditional on head dimension. Adding more seeds by itself is a stronger replication; identifying how reliability depends on architecture, horizon, and loss-curve geometry makes it a research result.

Four different questions must remain separate:

1. Do states, predictions, or kernels converge with scale?
2. Does the LR-dependent loss curve converge sufficiently well near its optimum?
3. Does the minimizing LR concentrate across seeds?
4. Does transferring an imperfectly estimated LR incur an appreciable loss or compute penalty?

Results about the first do not automatically answer the last three. A broad, flat minimum can produce an unstable estimated optimizer but negligible performance cost.

## Most relevant papers: reading order

| Order | Entry | What to extract |
|---|---|---|
| 1 | #16 — Quantifying Hyperparameter Transfer | Transfer metrics; explicit fixed-depth/single-seed limitation. |
| 2 | #7 — Infinite Limits of Multi-head Transformer Dynamics | Fixed-head-dimension scaling; existing multi-seed prediction/loss experiments. |
| 3 | #8 and #44 — CompleteP and Complete^(d)P | Exact implementation prescriptions, depth comparisons, and empirical protocol differences. |
| 4 | #14 — Mechanisms of Fast Hyperparameter Transfer | What makes proxy tuning computationally worthwhile. |
| 5 | #17 and #74 — Linear-model transfer fluctuations | Existing optimal-LR fluctuation theory; sensitivity/curvature and training-horizon dependence. |
| 6 | #60 — Feature-Learning Networks Are Consistent Across Widths | Separate systematic finite-width bias from initialization variance. |
| 7 | #5 and #6 — Infinite-depth / depthwise transfer | Limiting dynamics and the meaning of residual scaling. |
| 8 | #11 — Super Consistency | Optimization-geometry diagnostics and their distinction from LR-curve curvature. |
| 9 | #2 and #69 — Zero-shot transfer / empirical muP | Practical baseline protocol and implementation ablations. |
| 10 | #43, #55–58, #64 | Embedding LR, decay, optimizer conventions, and alternative explanations. |

## Claims that are already treated, and the narrower opportunity

| Too broad a novelty claim | Existing work | A defensible narrower question |
|---|---|---|
| “Head count at fixed head dimension has not been investigated.” | #7; this width-scaling path is also used in Transformer parameterization work. | How does depth-transfer reliability vary across several such head-dimension families? |
| “Initialization variance has been ignored.” | #7 and #60 measure finite-scale variability. | How does randomness propagate from a loss curve to its fitted optimum and transfer regret? |
| “No theory studies randomness of the optimal LR.” | #17 and #74 explicitly derive limiting distributions. | Which aspects survive in nonlinear attention models trained with AdamW and varying depth? |
| “Transfer is only judged by eyeballing aligned minima.” | #14 and #16 formalize transfer quality. | Extend quantitative assessment to depth and uncertainty, using repeated curves and held-out seeds. |
| “CompleteP proves identical finite-model optimal LRs.” | #8 establishes different theoretical and empirical statements. | Quantify the finite-scale departures under a verified implementation. |
| “Training horizon is irrelevant once width scaling is correct.” | #44, #65 and #74 address horizon dependence in different settings. | Test whether an observed short-run law persists at longer horizons. |

A strong candidate framing is:

> We quantify the finite-scale reliability of depth-wise learning-rate transfer in Transformers. At fixed head dimension, we separate systematic transfer bias from initialization variability and measure the resulting target-loss penalty across widths, depths, and residual parameterizations.

The potential novelty is this **intersection and the mechanism you establish**, not any of its ingredients in isolation.

## Measurements that match the literature

Use the base LR after applying all prescribed per-module scaling factors. Write x = log2(eta), and let F_s(W,L,d_head,x) be final validation loss at a fixed, documented token horizon for initialization s.

- **Seed-mean optimum:** x_star = argmin_x E_s F_s(x).
- **Per-seed optimum:** x_star_s = argmin_x F_s(x).
- **Mean depth-transfer shift:** x_star(W,L,d_head) - x_star(W,L0,d_head).
- **Practical transfer regret:** expected target loss using the LR chosen on the proxy, minus the best achievable seed-mean target loss under the same search protocol.

The mean of per-seed optimizers need not equal the optimizer of the mean curve. State which is being estimated. If tuning and evaluation reuse the same seeds and validation noise, the apparent best value can be optimistic; use held-out seeds or clearly label an in-sample diagnostic.

For paired per-seed shifts e_s = x_star_s(L) - x_star_s(L0),

Var(e_s) = Var(x_star_s(L)) + Var(x_star_s(L0)) - 2 Cov(x_star_s(L), x_star_s(L0)).

That covariance depends on the coupling. Reusing an integer seed across differently shaped architectures does not define a meaningful mathematical alignment of their weights. Report marginal dispersion as well as any paired statistic, and specify the coupling. A finite reference depth L0 also contributes its own bias: transfer error relative to L0 need not vanish as target depth grows.

A useful local diagnostic is the standard argmin perturbation relation. If F_s(x) = F_bar(x) + delta_s(x), and F_bar has a unique interior minimum with nonzero curvature, then locally

x_star_s - x_star approximately equals -delta_s'(x_star) / F_bar''(x_star).

This is not a new result or a theorem for your training setup. It explains why variability in the slope and curvature matters more for the optimizer than vertical loss noise alone. Papers #17 and #74 are particularly relevant antecedents. Near a flat minimum, report a near-optimal LR interval and regret rather than forcing a precise argmin.

## Consequences for the experiment

1. **Keep the fixed-d_head slices.** They represent an established and theoretically meaningful scaling path. Within a slice, increasing W also increases H; it is not an independent identification of head-count versus width effects. Across slices, changing d_head also changes attention geometry and possibly effective logit scale.
2. **Verify entire parameterization prescriptions.** Residual exponents alone do not define CompleteP or Complete^(d)P. Record attention normalization, embedding and output scaling, normalization parameters, Adam epsilon, decay, and layerwise LR rules. Use current corrected versions.
3. **Prioritize reliable LR curves over a huge architecture grid.** Bracket minima, refine only where needed, and label boundary optima. A five-point grid can manufacture apparent discrete seed shifts.
4. **Separate sources of randomness.** Fixed data order estimates initialization-conditional variability; it is not total pretraining variability. Include a smaller data-order replication if broader claims matter.
5. **Repeat some whole curves identically.** Duplicate runs at a single central LR only measure numerical repeatability there; they do not show whether numerical variation moves the selected optimum.
6. **Use multiple depths if claiming a depth rate.** Two depths give a contrast, not a credible power law. Intermediate depths and uncertainty in the fitted law matter more than a visually straight two-point line.
7. **Check a longer horizon on selected configurations.** A short-token sweep can establish a short-horizon result. It does not automatically predict a fully trained model.
8. **Treat BF16 as a validated implementation change.** Benchmark throughput, but compare selected complete curves and minima with the reference precision before merging results. The scientific target is small enough that numerical effects could matter.
9. **Spend the compute on uncertainty and informative contrasts.** With a finite GPU-hour allocation, prioritize the core parameterizations and a compact width-depth design; add optimizer, vocabulary, or decay ablations only to distinguish a plausible competing explanation. No paper review can replace measured GPU-hours per run.

Possible informative outcomes include: small mean shift but large seed dispersion; stable optimum with meaningful residual regret; noisy optima on a flat curve with negligible regret; or a strong dependence on head dimension or horizon. Each supports a different conclusion.

## Paper-by-paper review

Priority: **A = core reading**, **B = useful theory, diagnostic, or control**, **C = peripheral background or a later extension**. For abstract-level entries, “remaining question” is deliberately scoped to your proposed experiment, not a negative claim about every appendix.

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

## Specific source checks supporting the main assessment

- #7: Section 3.3, Figure 4 and caption; fixed head dimension, ten initializations, and prediction convergence. Section 3.4 distinguishes residual-scaling limits. [PDF](https://arxiv.org/pdf/2405.15712).
- #14: Introduction and framework for fast transfer; distinguishes asymptotic usefulness from a valid parameterization. [Conference PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/6a9ac2ea5d562e5c17dba42d3ae34751-Paper-Conference.pdf).
- #16: Section 8, limitations on PDF page 10: fixed depth and one random seed per configuration. [PDF](https://arxiv.org/pdf/2605.21486).
- #17: Primary indexed workshop abstract explicitly states a CLT for optimal LR and optimized loss. [Workshop PDF](https://openreview.net/attachment?id=WMHm9bkItE&name=pdf). [Author publication record](https://nikhilgsh.github.io/publications/).
- #44: Figure 18 on PDF page 24 describes marginal quantiles across independently sampled hyperparameters. Section D.3 uses different seeds, affecting both initialization and data order, across search trials. Randomizing a search trial is not repeated-seed estimation at a fixed configuration. [PDF](https://arxiv.org/pdf/2512.22382).
- #60: Primary abstract explicitly distinguishes initialization variance from finite-width bias. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/03600ae6c3392fd65ad7c3a90c6f7ce8-Abstract-Conference.html).
- #74: Abstract and model/theoretical sections establish the restricted shallow-linear, full-batch setting and growing-horizon assumptions. [PDF](https://arxiv.org/pdf/2609.35029).

The strongest directly documented empirical opening is #16's fixed-depth, single-seed limitation. The strongest challenge to an overly broad novelty claim is the combination of #7, #60, #17, and #74.

