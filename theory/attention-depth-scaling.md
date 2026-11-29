# Why Q and K use the depth learning rate

Q and K determine **which values** attention reads. V determines **what those values contain**. Moving any of the three weights can change what the attention branch writes back to the residual stream. The shared learning-rate factor controls the size of that change across depth. Your intuition about V applies to the **forward** pass, where scaling V is one way to scale the output of ordinary attention.

## Where the forward factor enters

Let $m_L=L/L_0$ for a model with $L$ blocks and reference depth $L_0$. The repo counts block applications, so a looped model uses `depth * loop_count / base_depth`. For one head, suppress the batch and head axes and write the pre-normalized input as $X$. Q, K and V each have shape $T\times d_h$ after projection and head splitting. Take Q and K here to be the activations after RoPE and optional QK-norm. [Attention forward pass](../depthlab/model.py#L110), [scaling rules](../depthlab/parameterization.py#L78)

$$
S = c\,QK^\top + M, \qquad P = \operatorname{softmax}_{\mathrm{row}}(S), \qquad Y = PV.
$$

$M$ is the causal mask, $c=1/d_h$ in recipe 2, and $P$ has shape $T\times T$. The block combines the heads, projects through $W_O$, and adds the result to the stream with $b=m_L^{-\alpha}$:

$$
h^+ = h + b\,\operatorname{Concat}_{\mathrm{heads}}(Y) W_O^\top.
$$

At fixed Q and K, $P(bV)=b(PV)$. That is the sense in which V can carry the forward scale. Scaling Q or K on the way into the dot product instead changes the softmax temperature. The repo keeps the multiplier at the residual addition after the output projection. [Residual addition](../depthlab/model.py#L233), [attention scale choices](../depthlab/parameterization.py#L69)

## Why changing Q or K also affects the residual update

Hold the block input and $W_O$ fixed for one small parameter perturbation. The two paths through attention are visible in the first-order expansion:

$$
\delta Y = P\,\delta V + \delta P\,V,
\qquad
\delta P = J_{\mathrm{softmax}}(S)\big[c\,(\delta Q\,K^\top + Q\,\delta K^\top)\big].
$$

A change to $W_V$ acts through the first term. A change to $W_Q$ or $W_K$ moves the weights on the **existing** values through the second term. Both terms pass through $W_O$ and get multiplied by $b$. A change to $W_O$ enters the residual with the same $b$. For example, if a query attends equally to two earlier tokens with different values, a Q update that shifts the probabilities from $(0.5,0.5)$ to $(0.6,0.4)$ changes the head output by $0.1(V_1-V_2)$ with V held fixed.

The backward pass follows the same paths. If $G$ is the loss gradient arriving at $h^+$ and $A$ denotes the whole unscaled attention branch, then $\nabla_{W_i}\mathcal L=b\,(D_{W_i}A)^\ast G$ for each $i\in\{Q,K,V,O\}$. The explicit factor $b$ in the raw gradient and the depth factor in the learning rate do different jobs. When a positive scalar multiplies a gradient history uniformly and epsilon is small relative to $\sqrt{\hat v}$, Adam's first moment and the square root of its second moment both inherit that scalar and it approximately cancels in their ratio. AdamH also normalizes the resulting update direction. The configured LR still sets the size of the optimizer step. [CompleteP, Table 1 and Appendix D.5](https://arxiv.org/html/2505.01618v4), [AdamH update](../depthlab/optim.py#L178)

## Where the depth exponent comes from

At fixed width, suppose a small hidden-weight step of size $r$ makes an $O(r)$ change to the unscaled branch and downstream Jacobians keep that order. The aligned sum of the contributions from $L$ blocks then has scale $Lbr$. Keeping that scale order one gives $r\propto 1/(Lb)\propto m_L^{\alpha-1}$ at fixed $L_0$. The corresponding upper bound follows by summing magnitudes. The actual change depends on downstream sensitivity and cancellation across layers. This argument applies to all four attention matrices when their local sensitivities are order one. [CompleteP, Section 6 and Appendix C.2](https://arxiv.org/html/2505.01618v4), [HyperP, Theorem 3](https://arxiv.org/html/2603.28743v1#S3.SS3)

| Quantity | Factor in recipe 2 | Where it applies |
| --- | --- | --- |
| Forward branch scale | $m_L^{-\alpha}$ | Attention and MLP outputs before the residual adds |
| AdamW hidden LR | $m_L^{\alpha-1}/m_w$ | Q, K, V, output projection and MLP weights, with $m_w=\mathrm{width}/\mathrm{base\ width}$ |
| AdamH hidden LR | $m_L^{\alpha-1}$ | Same matrices, using a step relative to each matrix's radius |
| AdamH readout LR | $1$ in depth | The single readout outside the residual stack |

The table assumes the default module multipliers and fixed batch and token budget. At $\alpha=1$, raising depth from 8 to 64 cuts the forward branch factor from $1/4$ to $1/32$ with $L_0=2$, while the depth factor in the LR stays at 1. At $\alpha=1/2$ the two powers happen to coincide, so both factors change from $0.5$ to about $0.177$. [Parameterization implementation](../depthlab/parameterization.py#L92), [AdamH multipliers](../depthlab/parameterization.py#L146)

## What a V-only learning-rate rule would test

At $\alpha=1/2$, applying the LR depth factor only to V within Q/K/V would multiply the Q/K-to-V learning-rate ratio by $\sqrt{m_L}$. That is an explicit choice to favor faster changes in attention routing at larger depth. It could help if the Q/K route is under-updating, for instance when softmax sensitivity drops. It could also sharpen attention too quickly. The repo's displacement study found different Q/K behavior from V and observed large attention logits near the AdamW stability edge. A comparison would need to track validation loss, attention logits and entropy, and Q/K versus V movement at matched depths. [Displacement and attention-logit report](../results/hp_transfer/report_2026-11-25_displacement.tex)

The repo packs Q, K and V into `w_qkv`. AdamH gives each slice its own Frobenius radius and normalizes its update separately, then uses the same scheduled coefficient for all three. `optim.module_lr_mults.attn` multiplies the whole attention group, including `w_out`. A V-only LR experiment would require per-slice coefficients or separate optimizer parameters. [Grouping and packed blocks](../depthlab/optim.py#L19), [AdamH tuning guide](adamh-experiment-guide.md)
