"""Immutable runtime configuration and annealing schedules for Generative Retriever RL."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
import os
from typing import Literal, cast

Doc2kMode = Literal["relevance_guided", "disabled"]
UniqueAnnealMode = Literal["cosine", "linear", "none", "off"]
AdvantageMode = Literal["pos_mean_quota", "pos_mean", "causal_tree"]
DocidDenomMode = Literal["sqrt", "sat_base"]
WatermarkMode = Literal["rollout", "base_ratchet"]
RewardModeLiteral = Literal["discrete_relevance_unique", "continuous_relevance_unique"]

DOC2K_MODES: tuple[Doc2kMode, ...] = ("relevance_guided", "disabled")
UNIQUE_ANNEAL_MODES: tuple[UniqueAnnealMode, ...] = ("cosine", "linear", "none", "off")
ADVANTAGE_MODES: tuple[AdvantageMode, ...] = (
    "pos_mean_quota",
    "pos_mean",
    "causal_tree",
)
DOCID_DENOM_MODES: tuple[DocidDenomMode, ...] = ("sqrt", "sat_base")
WATERMARK_MODES: tuple[WatermarkMode, ...] = ("rollout", "base_ratchet")

GR_CONFIG_ENV_VAR = "GR_CONFIG_JSON"
DEFAULT_STEP_TEMPERATURES: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
DEFAULT_UNIQUE_WEIGHT = 0.5
DEFAULT_SGLANG_WATCHDOG_TIMEOUT_SECONDS = 600
DEFAULT_HBM_KW_MEMORY_FRACTION = 0.20
DEFAULT_EEM_THRESHOLD = 0.99
DEFAULT_ECPM_CLIP_MIN = 0.3
DEFAULT_ECPM_CLIP_MAX = 1.3

RAY_GRPC_KEEPALIVE_ENV: dict[str, str] = {
    "RAY_grpc_client_idle_timeout_ms": "36000000",
    "RAY_grpc_client_keepalive_time_ms": "30000",
    "RAY_grpc_client_keepalive_timeout_ms": "600000",
    "RAY_grpc_keepalive_time_ms": "30000",
    "RAY_grpc_keepalive_timeout_ms": "600000",
    "RAY_timeout_ms_task_wait_for_death_info": "600000",
    "RAY_core_worker_rpc_server_reconnect_timeout_max_s": "600",
}


def apply_ray_keepalive_env(target_env: MutableMapping[str, str] | None = None) -> None:
    """Populate Ray transport-level HTTP/2 keepalive settings without import-time side effects."""
    env = os.environ if target_env is None else target_env
    for key, value in RAY_GRPC_KEEPALIVE_ENV.items():
        env.setdefault(key, value)


def parse_step_temperatures(raw: str | Sequence[float], *, code_num: int = 4) -> tuple[float, ...]:
    """Parse either a single uniform temperature (e.g. ``'0.4'``) or per-depth values (``'0.2,0.25,0.6,0.8'``)."""
    if isinstance(raw, str):
        parts = [float(item.strip()) for item in raw.split(",") if item.strip()]
    else:
        parts = [float(item) for item in raw]
    if len(parts) == 1:
        parts = parts * code_num
    if len(parts) != code_num or any(val <= 0.0 for val in parts):
        raise ValueError(f"Expected 1 or {code_num} positive step temperatures, got {raw!r}")
    return tuple(parts)


@dataclass(frozen=True, slots=True)
class GRConfig:
    """Single source of truth for Generative Retriever algorithm and runtime settings."""

    reward_mode: RewardModeLiteral = "discrete_relevance_unique"
    step_temperatures: tuple[float, ...] = DEFAULT_STEP_TEMPERATURES
    doc2k_mode: Doc2kMode = "disabled"
    unique_anneal_mode: UniqueAnnealMode = "off"
    advantage_mode: AdvantageMode = "pos_mean_quota"
    unique_weight_start: float = DEFAULT_UNIQUE_WEIGHT
    unique_weight_end: float = 0.0
    unique_anneal_warmup_ratio: float = 0.0
    local_rollout_batch_size: int = 125
    tree_query_chunk_size: int = 128
    hbm_kw_memory_fraction: float = DEFAULT_HBM_KW_MEMORY_FRACTION
    market_filter: bool = False
    docid_denom_mode: DocidDenomMode = "sqrt"
    watermark_mode: WatermarkMode = "rollout"
    ref_kl_coef: float = 0.0
    online_retrieve_index: str = ""
    enable_eem_head: bool = False
    eem_threshold: float = DEFAULT_EEM_THRESHOLD
    keyword_ecpm_index: str = ""
    ecpm_clip_min: float = DEFAULT_ECPM_CLIP_MIN
    ecpm_clip_max: float = DEFAULT_ECPM_CLIP_MAX

    def __post_init__(self) -> None:
        normalized_temps = parse_step_temperatures(self.step_temperatures)
        object.__setattr__(self, "step_temperatures", normalized_temps)
        if self.doc2k_mode not in DOC2K_MODES:
            raise ValueError(f"Unsupported doc2k_mode: {self.doc2k_mode!r}")
        if self.unique_anneal_mode not in UNIQUE_ANNEAL_MODES:
            raise ValueError(f"Unsupported unique_anneal_mode: {self.unique_anneal_mode!r}")
        if self.advantage_mode not in ADVANTAGE_MODES:
            raise ValueError(f"Unsupported advantage_mode: {self.advantage_mode!r}")
        if self.docid_denom_mode not in DOCID_DENOM_MODES:
            raise ValueError(f"Unsupported docid_denom_mode: {self.docid_denom_mode!r}")
        if self.watermark_mode not in WATERMARK_MODES:
            raise ValueError(f"Unsupported watermark_mode: {self.watermark_mode!r}")
        if self.unique_weight_start < 0.0 or self.unique_weight_end < 0.0:
            raise ValueError("unique_weight_start and unique_weight_end must be non-negative")
        if not (0.0 <= self.unique_anneal_warmup_ratio < 1.0):
            raise ValueError("unique_anneal_warmup_ratio must be in [0.0, 1.0)")
        if not (0.0 <= self.hbm_kw_memory_fraction < 1.0):
            raise ValueError("hbm_kw_memory_fraction must be in [0.0, 1.0)")
        if not isinstance(self.market_filter, bool):
            raise TypeError(f"market_filter must be a bool, got {type(self.market_filter)!r}")
        if isinstance(self.ref_kl_coef, bool) or not math.isfinite(self.ref_kl_coef) or self.ref_kl_coef < 0.0:
            raise ValueError(f"ref_kl_coef must be a finite non-negative float, got {self.ref_kl_coef!r}")
        object.__setattr__(self, "ref_kl_coef", float(self.ref_kl_coef))
        if not isinstance(self.online_retrieve_index, str):
            raise TypeError(f"online_retrieve_index must be a str, got {type(self.online_retrieve_index)!r}")
        object.__setattr__(self, "online_retrieve_index", self.online_retrieve_index.strip())
        if not isinstance(self.enable_eem_head, bool):
            raise TypeError(f"enable_eem_head must be a bool, got {type(self.enable_eem_head)!r}")
        if (
            isinstance(self.eem_threshold, bool)
            or not math.isfinite(self.eem_threshold)
            or not (0.0 < self.eem_threshold <= 1.0)
        ):
            raise ValueError(f"eem_threshold must be in (0.0, 1.0], got {self.eem_threshold!r}")
        object.__setattr__(self, "eem_threshold", float(self.eem_threshold))
        if not isinstance(self.keyword_ecpm_index, str):
            raise TypeError(f"keyword_ecpm_index must be a str, got {type(self.keyword_ecpm_index)!r}")
        object.__setattr__(self, "keyword_ecpm_index", self.keyword_ecpm_index.strip())
        if (
            isinstance(self.ecpm_clip_min, bool)
            or isinstance(self.ecpm_clip_max, bool)
            or not math.isfinite(self.ecpm_clip_min)
            or not math.isfinite(self.ecpm_clip_max)
            or self.ecpm_clip_min < 0.0
            or self.ecpm_clip_min >= self.ecpm_clip_max
        ):
            raise ValueError(
                f"Require 0 <= ecpm_clip_min < ecpm_clip_max, got "
                f"({self.ecpm_clip_min!r}, {self.ecpm_clip_max!r})"
            )
        object.__setattr__(self, "ecpm_clip_min", float(self.ecpm_clip_min))
        object.__setattr__(self, "ecpm_clip_max", float(self.ecpm_clip_max))

    @property
    def doc2k_disabled(self) -> bool:
        return self.doc2k_mode == "disabled"

    @property
    def has_ref_kl(self) -> bool:
        return self.ref_kl_coef > 0.0

    @property
    def has_online_retrieve_index(self) -> bool:
        return bool(self.online_retrieve_index)

    @property
    def has_keyword_ecpm_index(self) -> bool:
        return bool(self.keyword_ecpm_index)

    @property
    def requires_market_sideband(self) -> bool:
        return self.market_filter or self.has_keyword_ecpm_index

    def resolve_unique_weight(self, rollout_id: int, num_rollout: int) -> float:
        """Compute exact step ``unique_bonus`` weight from ``rollout_id`` (resume-invariant)."""
        if self.unique_anneal_mode == "off":
            return 0.0
        if self.unique_anneal_mode == "none":
            return float(self.unique_weight_start)
        total_spans = max(1, int(num_rollout) - 1)
        progress = min(1.0, max(0.0, float(rollout_id) / float(total_spans)))
        if progress <= self.unique_anneal_warmup_ratio:
            return float(self.unique_weight_start)
        decay_progress = (progress - self.unique_anneal_warmup_ratio) / (1.0 - self.unique_anneal_warmup_ratio)
        if self.unique_anneal_mode == "linear":
            factor = 1.0 - decay_progress
        elif self.unique_anneal_mode == "cosine":
            factor = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
        else:
            raise ValueError(f"Unsupported unique_anneal_mode: {self.unique_anneal_mode!r}")
        return float(self.unique_weight_end + (self.unique_weight_start - self.unique_weight_end) * factor)

    def to_json(self) -> str:
        data = asdict(self)
        data["step_temperatures"] = list(self.step_temperatures)
        return json.dumps(data, sort_keys=True)

    def to_env_dict(self) -> dict[str, str]:
        return {GR_CONFIG_ENV_VAR: self.to_json()}

    @classmethod
    def from_json(cls, payload: str) -> GRConfig:
        raw = json.loads(payload)
        if not isinstance(raw, dict):
            raise ValueError("GR_CONFIG_JSON must decode to a JSON object")
        if "step_temperatures" in raw:
            raw["step_temperatures"] = tuple(float(x) for x in raw["step_temperatures"])
        return cls(**raw)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> GRConfig:
        env = os.environ if environ is None else environ
        payload = env.get(GR_CONFIG_ENV_VAR, "").strip()
        if payload:
            return cls.from_json(payload)
        if "GR_REWARD_MODE" in env:
            return cls(reward_mode=cast(RewardModeLiteral, env["GR_REWARD_MODE"]))
        return cls()
