"""Versioned experiment configurations, paths, and fingerprints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_OUT = PROJECT_ROOT / "work" / "v1"
RAW_ROOT = PROJECT_ROOT / "datasets_raw"
ASSETS_DIR = DATA_OUT / "uploads" / "dino"
LOCAL_DIR = DATA_OUT / "local"
EXP_ROOT = PROJECT_ROOT / "work" / "v1_exp"
RUNS_DIR = EXP_ROOT / "runs"
SYNTH_DIR = EXP_ROOT / "dev_synth"
EVAL_CACHE_DIR = EXP_ROOT / "eval_features"
RESULTS_DIR = EXP_ROOT / "results"
LOCK_PATH = EXP_ROOT / "EVAL_LOCK.json"
PROTOCOL_PATH = EXP_ROOT / "PROTOCOL.json"
PROGRESS_PATH = EXP_ROOT / "PROGRESS.json"
TEST_MARKER_PATH = EXP_ROOT / "TEST_CONSUMED.json"
WORKER_LOCK_PATH = LOCAL_DIR / "worker.lock"
PAUSE_PATHS = (LOCAL_DIR / "pause", EXP_ROOT / "pause")


@dataclass(frozen=True)
class ModelConfig:
    family: str = "dinomaly"  # "dinomaly" | "vae"
    arch: str = "2x96"  # "2x96" | "3x128" | "3x96" | "2x128" | "4x160" | "compact2" | "mid126"
    size: int = 252
    bottleneck_hidden: int = 192
    decoder_dim: int = 96
    decoder_blocks: int = 2
    num_heads: int = 3
    mlp_ratio: float = 2.0
    dropout: float = 0.2
    head_indices: tuple[int, ...] = (0, 1)  # indices after which projection heads attach (deep -> shallow)
    init_mode: str = "default"  # "default" matches SmallDino; "trunc_normal" optional


@dataclass(frozen=True)
class LossConfig:
    padding_aware: bool = False
    mining: str = "original"  # "original" | "gradual_per_image"
    mining_max_p: float = 0.85
    mining_ramp_frac: float = 0.35
    easy_grad_weight: float = 0.1
    image_weight_mode: str = "uniform"  # "uniform" | "inv_sqrt"
    kl_weight: float = 0.001
    min_patch_cov: float = 0.0  # > min_patch_cov considered valid for mining/loss


@dataclass(frozen=True)
class ScoringConfig:
    level_weights: tuple[float, float] = (0.5, 0.5)  # (shallow, deep)
    agg: str = "max"  # "max" | "top3" | "top5" | "top2pct"
    smooth_sigma: float = 0.0  # Gaussian sigma on 18x18 patch grid; 0 disables
    min_valid_cov: float = 0.0  # valid patch threshold (cov > min_valid_cov)
    norm_mode: str = "none"  # "none" | "fit_zscore" | "fit_iqr"


@dataclass(frozen=True)
class ExperimentConfig:
    exp_id: str
    description: str
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    sampler: str = "natural"  # "natural" | "sqrt_balanced"
    batch: int = 2
    epochs: int = 4
    lr: float = 0.001
    weight_decay: float = 1e-4
    grad_clip: float = 0.1
    fused_adamw: bool = True
    seed: int = 42
    threads: int = 6
    device: str = "auto"  # "auto" | "cpu" | "gpu"
    use_cache: bool = True
    version: str = "exp-v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def dino_arch_preset(arch: str) -> ModelConfig:
    presets = {
        "2x96": ModelConfig(
            family="dinomaly",
            arch="2x96",
            size=252,
            bottleneck_hidden=192,
            decoder_dim=96,
            decoder_blocks=2,
            num_heads=3,
            mlp_ratio=2.0,
            dropout=0.2,
            head_indices=(0, 1),
            init_mode="default",
        ),
        "3x128": ModelConfig(
            family="dinomaly",
            arch="3x128",
            size=252,
            bottleneck_hidden=256,
            decoder_dim=128,
            decoder_blocks=3,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.2,
            head_indices=(0, 2),  # blk0 -> deeper (en[1]), blk2 -> shallower (en[0])
            init_mode="default",
        ),
        "3x96": ModelConfig(
            family="dinomaly",
            arch="3x96",
            size=252,
            bottleneck_hidden=192,
            decoder_dim=96,
            decoder_blocks=3,
            num_heads=3,
            mlp_ratio=2.0,
            dropout=0.2,
            head_indices=(0, 2),
            init_mode="default",
        ),
        "2x128": ModelConfig(
            family="dinomaly",
            arch="2x128",
            size=252,
            bottleneck_hidden=256,
            decoder_dim=128,
            decoder_blocks=2,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.2,
            head_indices=(0, 1),
            init_mode="default",
        ),
        "4x160": ModelConfig(
            family="dinomaly",
            arch="4x160",
            size=252,
            bottleneck_hidden=256,
            decoder_dim=160,
            decoder_blocks=4,
            num_heads=5,
            mlp_ratio=2.0,
            dropout=0.2,
            head_indices=(0, 3),
            init_mode="default",
        ),
    }
    if arch not in presets:
        raise ValueError(f"Unknown Dinomaly arch preset: {arch}")
    return presets[arch]


def get_experiment_preset(name: str) -> ExperimentConfig:
    if name == "A":
        return ExperimentConfig(
            exp_id="A",
            description="Original compact 2x96 with cache (baseline)",
            model=dino_arch_preset("2x96"),
            loss=LossConfig(padding_aware=False, mining="original"),
            sampler="natural",
        )
    if name == "B":
        return ExperimentConfig(
            exp_id="B",
            description="A + padding-aware cosine loss and mining eligibility",
            model=dino_arch_preset("2x96"),
            loss=LossConfig(padding_aware=True, mining="original"),
            sampler="natural",
        )
    if name == "C":
        return ExperimentConfig(
            exp_id="C",
            description="B + sqrt category-balanced sampling",
            model=dino_arch_preset("2x96"),
            loss=LossConfig(padding_aware=True, mining="original"),
            sampler="sqrt_balanced",
        )
    if name == "C_wt":
        return ExperimentConfig(
            exp_id="C_wt",
            description="B + inv-sqrt per-image loss weighting (no resampling)",
            model=dino_arch_preset("2x96"),
            loss=LossConfig(padding_aware=True, mining="original", image_weight_mode="inv_sqrt"),
            sampler="natural",
        )
    if name == "D":
        return ExperimentConfig(
            exp_id="D",
            description="C + gradual per-image valid hard-patch mining",
            model=dino_arch_preset("2x96"),
            loss=LossConfig(
                padding_aware=True,
                mining="gradual_per_image",
                mining_max_p=0.85,
                mining_ramp_frac=0.35,
                easy_grad_weight=0.1,
            ),
            sampler="sqrt_balanced",
        )
    if name == "D_nowt_nobal":
        return ExperimentConfig(
            exp_id="D_nowt_nobal",
            description="B + gradual per-image hard-patch mining (toggle isolation without balancing)",
            model=dino_arch_preset("2x96"),
            loss=LossConfig(
                padding_aware=True,
                mining="gradual_per_image",
                mining_max_p=0.85,
                mining_ramp_frac=0.35,
                easy_grad_weight=0.1,
            ),
            sampler="natural",
        )
    if name == "E":
        return ExperimentConfig(
            exp_id="E",
            description="D + 3x128 decoder (4 heads, MLP ratio 2, bottleneck 384->256->128)",
            model=dino_arch_preset("3x128"),
            loss=LossConfig(
                padding_aware=True,
                mining="gradual_per_image",
                mining_max_p=0.85,
                mining_ramp_frac=0.35,
                easy_grad_weight=0.1,
            ),
            sampler="sqrt_balanced",
        )
    if name == "E_3x96":
        return ExperimentConfig(
            exp_id="E_3x96",
            description="D + 3x96 decoder (intermediate budget fallback)",
            model=dino_arch_preset("3x96"),
            loss=LossConfig(
                padding_aware=True,
                mining="gradual_per_image",
                mining_max_p=0.85,
                mining_ramp_frac=0.35,
                easy_grad_weight=0.1,
            ),
            sampler="sqrt_balanced",
        )
    if name == "E_2x128":
        return ExperimentConfig(
            exp_id="E_2x128",
            description="D + 2x128 decoder (intermediate budget fallback)",
            model=dino_arch_preset("2x128"),
            loss=LossConfig(
                padding_aware=True,
                mining="gradual_per_image",
                mining_max_p=0.85,
                mining_ramp_frac=0.35,
                easy_grad_weight=0.1,
            ),
            sampler="sqrt_balanced",
        )
    if name == "E_4x160":
        return ExperimentConfig(
            exp_id="E_4x160",
            description="D + 4x160 decoder (5 heads, optional wider check)",
            model=dino_arch_preset("4x160"),
            loss=LossConfig(
                padding_aware=True,
                mining="gradual_per_image",
                mining_max_p=0.85,
                mining_ramp_frac=0.35,
                easy_grad_weight=0.1,
            ),
            sampler="sqrt_balanced",
        )
    if name == "vae_compact2":
        return ExperimentConfig(
            exp_id="vae_compact2",
            description="Compact Conv-VAE baseline (252px, 63->252 upsample)",
            model=ModelConfig(family="vae", arch="compact2", size=252, decoder_dim=0, decoder_blocks=0, num_heads=0),
            loss=LossConfig(padding_aware=True, mining="original", kl_weight=0.001),
            sampler="natural",
            batch=8,
            epochs=12,
            lr=0.001,
            weight_decay=0.01,
            grad_clip=5.0,
            fused_adamw=True,
            use_cache=False,
        )
    if name == "vae_mid126":
        return ExperimentConfig(
            exp_id="vae_mid126",
            description="Conv-VAE 252px with 7x7 latent, learned recon to 126x126, final 2x interp",
            model=ModelConfig(family="vae", arch="mid126", size=252, decoder_dim=0, decoder_blocks=0, num_heads=0),
            loss=LossConfig(padding_aware=True, mining="original", kl_weight=0.001),
            sampler="natural",
            batch=8,
            epochs=12,
            lr=0.001,
            weight_decay=0.01,
            grad_clip=5.0,
            fused_adamw=True,
            use_cache=False,
        )
    raise ValueError(f"Unknown experiment preset: {name}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def code_fingerprint() -> str:
    exp_dir = Path(__file__).parent
    h = hashlib.sha256()
    for p in sorted(exp_dir.glob("*.py")):
        if p.name == "tests.py":
            continue
        h.update(p.name.encode())
        h.update(p.read_bytes())
    for name in ("compact.py", "dinomaly.py", "split_dino.py", "local_data.py", "feature_cache.py", "train.py"):
        p = exp_dir.parent / name
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
