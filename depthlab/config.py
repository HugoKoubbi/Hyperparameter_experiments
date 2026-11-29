"""Typed run configuration: strict JSON loading, dotted CLI overrides, validation, hashing.

Every scientific setting lives here. Unknown keys are errors, and the resolved
configuration (including CLI overrides and the resolved alpha) is what gets saved
and hashed with each run.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PRESETS = ("standard", "sp_paper", "mup", "depth_mup_adamw", "completep", "alpha_family", "complete_d_p")
ATTN_SCALES = ("inv_head_dim", "inv_sqrt_head_dim", "inv_width")
ATTN_BACKENDS = ("sdpa", "reference")
DEVICES = ("cpu", "cuda", "mps")
PRECISIONS = ("fp32", "bf16_autocast", "fp16_autocast")
DEPTH_WEIGHT_DECAY = ("coupled", "independent", "relative")
DECAYS = ("linear", "constant", "cosine", "wsd")
NORMS = ("rmsnorm", "layernorm")
MODULES = ("embedding", "attn", "mlp", "norms", "readout")
ADAMW_IMPLS = ("auto", "standard", "foreach", "fused")
ATTN_GATES = ("none", "headwise", "tokenwise")
ATTN_GATE_POSITIONS = ("sdpa_output", "dense_output", "query", "key", "value")


@dataclass
class ModelConfig:
    vocab_size: int = 257
    context_length: int = 128
    d_model: int | None = None  # public name for the transformer hidden dimension
    width: int = 256  # legacy alias; normalized from d_model by validate()
    depth: int = 2  # number of attention+MLP blocks; two residual additions per block
    loop_count: int = 1  # > 1: the depth blocks are applied loop_count times with shared weights
    head_dim: int = 64
    ffn_dim: int = 704  # SwiGLU inner width
    norm: str = "rmsnorm"
    norm_eps: float = 1e-5  # inside the norm; unrelated to Adam epsilon
    activation: str = "swiglu"
    position: str = "rope"
    rope_theta: float = 10000.0
    attn_scale: str = "inv_head_dim"
    attn_backend: str = "sdpa"
    # Sigmoid gate on the attention branch (Qiu et al. 2025): one scalar per (token, head) or per token,
    # applied to the SDPA output before w_out (their G1), to the w_out output (their G5), or to the
    # query, key or value projection.
    attn_gate: str = "none"
    attn_gate_position: str = "sdpa_output"
    # RMSNorm on each head's query and key (gain of size head_dim shared by the heads), before RoPE (Complete^(d)P).
    qk_norm: bool = False
    tie_embeddings: bool = False
    # Forward multiplier on the embedding output (muP implementations often use 10); 1.0 = none.
    embedding_multiplier: float = 1.0
    bias: bool = False

    @property
    def n_heads(self) -> int:
        return self.width // self.head_dim

    @property
    def attn_gate_dim(self) -> int:
        """Rows of each block's gate projection: gate scalars per token."""
        return {"none": 0, "headwise": self.n_heads, "tokenwise": 1}[self.attn_gate]


@dataclass
class ParamConfig:
    preset: str = "completep"
    alpha: float | None = None  # resolved by validate(); only alpha_family takes a free value
    base_width: int = 256
    base_depth: int = 2
    init_std: float = 0.02  # sigma_base, a standard deviation
    # Complete^(d)P batch / horizon factors (Mlodozeniec et al. Table 1): with both set, m_B = global batch tokens /
    # base_batch_tokens and m_D = train_tokens / base_train_tokens; LR and weight decay x sqrt(m_B/m_D), AdamW eps
    # x sqrt(m_D/m_B), (1 - beta) x m_B/m_D. Unset (default): all factors 1.
    base_batch_tokens: int | None = None
    base_train_tokens: int | None = None
    # Hidden-matrix weight decay across depth. "coupled" (Table 1 of [S1]): lambda unchanged, so the effective decay
    # eta*lambda follows the hidden LR, m_L^(alpha-1). "independent" (Kosson et al. 2510.19093, Sec. 3): lambda x
    # m_L^(1-alpha), so eta*lambda, and with it the equilibrium relative update sqrt(2 eta lambda), is the same at every
    # depth. "relative": lambda x m_L^(alpha-1), the hidden LR's own depth factor, so eta/lambda (the equilibrium weight
    # RMS sqrt(eta/2 lambda), against a depth-free init) is depth-free and the equilibrium relative update scales as
    # m_L^(alpha-1), like depth-muP's initial one. All three coincide at alpha = 1. (Width is already independent:
    # lambda x m_w against an LR / m_w.)
    depth_weight_decay: str = "coupled"


@dataclass
class OptimConfig:
    name: str = "adamw"
    lr: float = 3e-3  # eta_base
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-16  # Adam epsilon_base [S1 Sec. 3]
    weight_decay: float = 0.0  # lambda_base for hidden matrices
    embedding_weight_decay: float = 0.0
    readout_weight_decay: float = 0.0
    grad_clip: float | None = None  # None: never clip, but the norm is always logged
    warmup_tokens: int = 0
    decay: str = "linear"  # linear decay to min_lr_ratio after warmup, or constant
    min_lr_ratio: float = 0.0
    decay_fraction: float = 0.2  # wsd only: share of the post-warmup steps spent decaying
    impl: str = "auto"
    muon_lr: float | None = None
    muon_momentum: float = 0.95
    muon_weight_decay: float | None = None
    z_loss: float = 0.0  # training loss + z_loss * mean(logsumexp(logits)^2); evaluation reports plain cross-entropy
    # Extra LR factor per module (ablations): keys in MODULES; hidden matrices split into attention and MLP groups.
    module_lr_mults: dict | None = None
    # name = "adam_h" (Adam + Hyperball, Wen et al. arXiv:2606.16899; Marin's Delphi recipe): hidden matrices (each packed
    # q/k/v and gate/up slice on its own sphere) and, if hyperball_readout, the readout keep the Frobenius norm they were
    # initialized with; each step moves them by hyperball_lr x schedule x depth factor relative to that norm
    # (depthlab/optim.py HyperballAdamW, docs/hyperball.tex). Embeddings and norm gains stay on AdamW with lr.
    hyperball_lr: float | None = None  # eta_H, a relative (angular) step size; None = lr
    hyperball_readout: bool = True


@dataclass
class DataConfig:
    manifest: str = ""
    microbatch_sequences: int = 8
    accumulation_steps: int = 1
    data_seed: int = 0
    val_sequences: int = 32
    probe_sequences: int = 16
    probe_length: int = 128


@dataclass
class TrainConfig:
    seed: int = 0
    train_tokens: int = 0
    log_interval_steps: int = 10
    eval_interval_steps: int = 50
    checkpoint_interval_steps: int = 50
    keep_full_checkpoints: int = 1
    device: str = "cpu"
    precision: str = "fp32"
    compile: bool = False
    world_size: int = 1  # DDP is not implemented yet; validate() rejects anything else
    # Log, per logged step, the mean squared gradient norm of a microbatch (every microbatch of the step) and of the
    # full batch since the previous log, in total and per module group (gradient noise scale, McCandlish et al.
    # 2018); needs accumulation_steps >= 2 and one fp32 copy of the parameters.
    log_grad_noise: bool = False
    # False: the final checkpoint of a completed run keeps the weights, RNG and cursor but not the Adam moments (two
    # thirds of the file; a completed run is never resumed). Intermediate checkpoints always keep them.
    final_optimizer_state: bool = True
    # Every N optimizer steps, per-module gradient norm, weight RMS, update/weight ratio and distance from the
    # initialization (depthlab/monitor.py) in metrics.jsonl and W&B; 0 = off. Logging only: training is unchanged.
    log_module_stats: int = 0


@dataclass
class LoggingConfig:
    wandb: bool = False
    project: str = "depthlab"
    entity: str | None = None
    name: str | None = None
    mode: str = "online"
    save_checkpoints: bool = False


@dataclass
class RunConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    param: ParamConfig = field(default_factory=ParamConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @property
    def global_batch_tokens(self) -> int:
        return (
            self.train.world_size
            * self.data.microbatch_sequences
            * self.model.context_length
            * self.data.accumulation_steps
        )

    @property
    def total_steps(self) -> int:
        return self.train.train_tokens // self.global_batch_tokens


def _build(cls, raw: dict[str, Any], where: str):
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(raw) - set(fields)
    if unknown:
        raise ValueError(f"unknown config keys in {where or 'root'}: {sorted(unknown)}")
    kwargs = {}
    for name, value in raw.items():
        sub = fields[name].default_factory if fields[name].default_factory is not dataclasses.MISSING else None
        if sub is not None and dataclasses.is_dataclass(sub):
            kwargs[name] = _build(sub, value, f"{where}.{name}".lstrip("."))
        else:
            kwargs[name] = value
    return cls(**kwargs)


def from_dict(raw: dict[str, Any]) -> RunConfig:
    model_raw = raw.get("model", {})
    if "d_model" in model_raw and "width" in model_raw and model_raw["d_model"] != model_raw["width"]:
        raise ValueError(f"d_model {model_raw['d_model']} conflicts with width {model_raw['width']}")
    return _build(RunConfig, raw, "")


def to_dict(cfg: RunConfig) -> dict[str, Any]:
    return dataclasses.asdict(cfg)


def apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply `section.key=value` overrides; values parse as JSON, else as plain strings."""
    raw = json.loads(json.dumps(raw))
    for item in overrides:
        key, sep, text = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        *parents, leaf = key.split(".")
        node = raw
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return raw


def load(path: str | Path, overrides: list[str] = ()) -> RunConfig:
    raw = json.loads(Path(path).read_text())
    cfg = from_dict(apply_overrides(raw, list(overrides)))
    validate(cfg)
    return cfg


# Keys added after runs were launched, with the value those runs implicitly used. At that value
# the key is left out of the hash, so checkpoints written before it existed still resume.
_LATER_KEYS = {
    ("model", "loop_count"): 1,
    ("model", "attn_gate"): "none",
    ("model", "attn_gate_position"): "sdpa_output",
    ("model", "qk_norm"): False,
    ("optim", "z_loss"): 0.0,
    ("param", "base_batch_tokens"): None,
    ("param", "base_train_tokens"): None,
    ("optim", "decay_fraction"): 0.2,
    ("train", "log_grad_noise"): False,
    ("model", "embedding_multiplier"): 1.0,
    ("optim", "module_lr_mults"): None,
    ("param", "depth_weight_decay"): "coupled",
    ("train", "final_optimizer_state"): True,
    ("train", "log_module_stats"): 0,
    ("optim", "hyperball_lr"): None,
    ("optim", "hyperball_readout"): True,
}


def config_hash(cfg: RunConfig) -> str:
    raw = to_dict(cfg)
    for (section, key), implicit in _LATER_KEYS.items():
        if raw[section][key] == implicit:
            del raw[section][key]
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def validate(cfg: RunConfig) -> None:
    """Reject unsupported combinations instead of falling back; resolve alpha in place."""
    m, p, o, d, t, l = cfg.model, cfg.param, cfg.optim, cfg.data, cfg.train, cfg.logging

    def need(ok: bool, msg: str):
        if not ok:
            raise ValueError(msg)

    if m.d_model is not None:
        need(m.d_model > 0, "d_model must be positive")
        if m.width != ModelConfig().width and m.width != m.d_model:
            raise ValueError(f"d_model {m.d_model} conflicts with width {m.width}")
        m.width = m.d_model
    m.d_model = m.width
    need(m.width % m.head_dim == 0, f"width {m.width} not divisible by head_dim {m.head_dim}")
    need(m.head_dim % 2 == 0, "RoPE needs an even head_dim")
    need(m.depth >= 1 and m.ffn_dim >= 1 and m.context_length >= 1, "depth/ffn_dim/context_length must be positive")
    need(isinstance(m.loop_count, int) and m.loop_count >= 1, "loop_count must be a positive integer")
    need(m.norm in NORMS, f"norm must be one of {NORMS}")
    need(m.activation == "swiglu", f"activation={m.activation!r} is not implemented")
    need(m.position == "rope", f"position={m.position!r} is not implemented")
    need(not m.tie_embeddings, "tied embeddings are not implemented (role table assumes untied readout)")
    need(not m.bias, "biases are not implemented (hidden-bias role is unused)")
    need(m.attn_scale in ATTN_SCALES, f"attn_scale must be one of {ATTN_SCALES}")
    need(m.attn_backend in ATTN_BACKENDS, f"attn_backend must be one of {ATTN_BACKENDS}")
    need(m.attn_gate in ATTN_GATES, f"attn_gate must be one of {ATTN_GATES}")
    need(m.attn_gate_position in ATTN_GATE_POSITIONS, f"attn_gate_position must be one of {ATTN_GATE_POSITIONS}")
    need(m.attn_gate != "none" or m.attn_gate_position == "sdpa_output",
         "attn_gate_position has no effect without attn_gate; leave it unset")
    need(m.vocab_size <= 2**32, "vocab too large")

    need(p.preset in PRESETS, f"preset must be one of {PRESETS}")
    fixed_alpha = {"depth_mup_adamw": 0.5, "completep": 1.0}
    if p.preset in fixed_alpha:
        need(p.alpha in (None, fixed_alpha[p.preset]), f"{p.preset} fixes alpha={fixed_alpha[p.preset]}")
        p.alpha = fixed_alpha[p.preset]
    elif p.preset in ("alpha_family", "complete_d_p"):
        need(p.alpha is not None and 0.0 < p.alpha <= 1.0, f"{p.preset} needs 0 < alpha <= 1")
    else:
        need(p.alpha is None, f"{p.preset} has no depth exponent; leave alpha unset")
    need(p.base_width > 0 and p.base_depth > 0 and p.init_std > 0, "base dims and init_std must be positive")
    need((p.base_batch_tokens is None) == (p.base_train_tokens is None),
         "set both param.base_batch_tokens and param.base_train_tokens, or neither")
    need(p.base_batch_tokens is None or (p.base_batch_tokens > 0 and p.base_train_tokens > 0),
         "base batch / train tokens must be positive")

    need(o.name in ("adamw", "muon", "adam_h"), "optimizer name must be one of ('adamw', 'muon', 'adam_h')")
    need(o.decay in DECAYS, f"decay must be one of {DECAYS}")
    need(o.impl in ADAMW_IMPLS, f"optim.impl must be one of {ADAMW_IMPLS}")
    need(o.eps > 0 and o.lr > 0, "lr and eps must be positive")
    need(o.muon_lr is None or o.muon_lr > 0, "muon_lr must be positive or null")
    need(o.hyperball_lr is None or (o.hyperball_lr > 0 and math.isfinite(o.hyperball_lr)),
         "hyperball_lr must be positive or null")
    need(o.name != "adam_h" or o.weight_decay == 0.0,
         "adam_h keeps the hidden matrices on a fixed sphere: weight_decay must be 0 (it would be a first-order no-op)")
    need(o.name != "adam_h" or not o.hyperball_readout or o.readout_weight_decay == 0.0,
         "adam_h with hyperball_readout: readout_weight_decay must be 0")
    need(0.0 <= o.muon_momentum < 1.0, "muon_momentum must be in [0, 1)")
    need(o.muon_weight_decay is None or o.muon_weight_decay >= 0, "muon_weight_decay must be non-negative or null")
    need(o.grad_clip is None or o.grad_clip > 0, "grad_clip must be null or positive")
    need(o.z_loss >= 0, "z_loss must be non-negative")
    need(o.module_lr_mults is None or (isinstance(o.module_lr_mults, dict) and set(o.module_lr_mults) <= set(MODULES)
                                        and all(v > 0 for v in o.module_lr_mults.values())),
         f"module_lr_mults: a dict with keys in {MODULES} and positive values")
    need(m.embedding_multiplier > 0, "embedding_multiplier must be positive")
    need(0.0 <= o.min_lr_ratio <= 1.0, "min_lr_ratio must be in [0, 1]")
    need(0.0 < o.decay_fraction <= 1.0, "decay_fraction must be in (0, 1]")

    need(d.microbatch_sequences >= 1 and d.accumulation_steps >= 1, "batch sizes must be positive")
    need(d.probe_length <= m.context_length, "probe_length exceeds context_length")

    need(t.device in DEVICES, f"device must be one of {DEVICES}")
    need(t.precision in PRECISIONS, f"precision must be one of {PRECISIONS}")
    need(t.precision == "fp32" or t.device == "cuda", f"{t.precision} is only supported on CUDA")
    need(p.depth_weight_decay in DEPTH_WEIGHT_DECAY, f"depth_weight_decay must be one of {DEPTH_WEIGHT_DECAY}")
    need(t.world_size == 1, "only world_size=1 is implemented")
    need(not t.log_grad_noise or d.accumulation_steps >= 2, "log_grad_noise needs accumulation_steps >= 2")
    need(t.log_module_stats >= 0, "log_module_stats must be >= 0 (0 = off)")
    need(t.keep_full_checkpoints >= 1, "keep_full_checkpoints must be >= 1")
    need(min(t.log_interval_steps, t.eval_interval_steps, t.checkpoint_interval_steps) >= 1, "intervals must be >= 1")
    need(t.train_tokens > 0, "train.train_tokens must be set")
    need(
        t.train_tokens % cfg.global_batch_tokens == 0,
        f"train_tokens {t.train_tokens} is not a multiple of global batch tokens {cfg.global_batch_tokens}",
    )
    need(o.warmup_tokens <= t.train_tokens, "warmup longer than training")
    need(math.isfinite(o.lr), "lr must be finite")
    need(l.mode in ("online", "offline", "disabled"), "logging.mode must be online, offline, or disabled")
