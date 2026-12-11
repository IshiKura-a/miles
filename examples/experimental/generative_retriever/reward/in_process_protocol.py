"""Shared wire protocol, u32 DocID bit-packing, and linear unique_weight unpacking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from examples.experimental.generative_retriever.reward.relevance_reward import (
    DOCID_TOKEN_OFFSET,
    RQ_CODE_NUM,
)

PROMPT_QUERY_PREFIX = 'Given the user Query: "'
PROMPT_QUERY_SUFFIX = '", summarize it in one token:'

# Per-beam wire columns: [tok0, tok1, tok2, tok3, lp0, lp1, lp2, lp3, base_docid_val, unit_ub_docid_val]
# Optional +4 columns when ref_kl_coef > 0: [..., ref_lp0, ref_lp1, ref_lp2, ref_lp3]
IN_PROCESS_BEAM_COLS = 10
IN_PROCESS_BEAM_COLS_WITH_REF = 14

IN_PROCESS_METRIC_KEYS: tuple[str, ...] = (
    "pm_score",
    "sm_score",
    "pm_pass",
    "sm_pass",
    "normalized_pm",
    "normalized_sm",
    "pm_relevance",
    "sm_relevance",
    "relevance_quality",
    "pm_unique_bonus",
    "sm_unique_bonus",
    "unique_bonus",
    "discrete_base",
    "continuous_base",
    "discrete_total",
    "continuous_total",
    "reward",
    "pm_unique_keyword_rate",
    "sm_unique_keyword_rate",
    "unique_keyword_rate",
    "relevance_eligible_rate",
    "pm_unique_eligible_rate",
    "sm_unique_eligible_rate",
    "unique_eligible_rate",
    "unique_quality",
    "train_total",
    "score/latency_seconds",
    "score/request_count",
    "cache_gauge/baseline/size",
    "cache_gauge/reward/size",
    "cache_gauge/query_features/size",
    "cache_gauge/keyword_features/size",
    "cache_delta/baseline/hits",
    "cache_delta/baseline/misses",
    "cache_delta/reward/hits",
    "cache_delta/reward/misses",
    "cache_delta/query_features/hits",
    "cache_delta/query_features/misses",
    "cache_delta/keyword_features/hits",
    "cache_delta/keyword_features/misses",
    "eem_score",
    "eem_pass",
    "ecpm_eta_mean",
    "ecpm_dead_rate",
)


def expected_in_process_embedding_width(
    group_size: int,
    *,
    include_ref_logprobs: bool = False,
) -> int:
    beam_cols = IN_PROCESS_BEAM_COLS_WITH_REF if include_ref_logprobs else IN_PROCESS_BEAM_COLS
    return group_size * beam_cols + len(IN_PROCESS_METRIC_KEYS)


def resolve_physical_gpu_id(device: torch.device | None = None) -> int:
    """Resolve the node-local physical GPU index for per-GPU /tmp staging files."""
    argv = sys.argv
    for idx, arg in enumerate(argv[:-1]):
        if arg == "--base-gpu-id":
            return int(argv[idx + 1])
        if arg.startswith("--base-gpu-id="):
            return int(arg.split("=", 1)[1])
    for env_key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        val = os.environ.get(env_key, "").strip()
        if val and "," not in val:
            return int(val)
    local_rank = os.environ.get("LOCAL_RANK", "").strip()
    if local_rank.isdigit():
        return int(local_rank)
    if device is not None and device.type == "cuda" and device.index is not None:
        return int(device.index)
    if torch.cuda.is_available():
        return int(torch.cuda.current_device())
    raise RuntimeError("Cannot resolve node-local physical GPU ID")


def pack_docids_u32_from_tokens(tok_ids: np.ndarray) -> np.ndarray:
    """Pack ``[..., 4]`` decoder token IDs (with ``DOCID_TOKEN_OFFSET``) into ``[...]`` ``uint32``."""
    pos = tok_ids.astype(np.int64, copy=False) - DOCID_TOKEN_OFFSET
    return (
        (pos[..., 0].astype(np.uint32) << np.uint32(24))
        | ((pos[..., 1] - 256).astype(np.uint32) << np.uint32(16))
        | ((pos[..., 2] - 512).astype(np.uint32) << np.uint32(8))
        | (pos[..., 3] - 768).astype(np.uint32)
    )


def pack_in_process_embedding(
    *,
    token_ids: torch.Tensor,
    token_logprobs: torch.Tensor,
    base_docid_mat: np.ndarray,
    unit_ub_docid_mat: np.ndarray,
    metrics_mat: np.ndarray,
    ref_token_logprobs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack rollout tokens, logprobs, linear reward components, optional ref logprobs, and metrics."""
    device = token_ids.device
    base_t = torch.from_numpy(base_docid_mat).to(device=device, dtype=torch.float32).unsqueeze(-1)
    unit_ub_t = torch.from_numpy(unit_ub_docid_mat).to(device=device, dtype=torch.float32).unsqueeze(-1)
    parts = [token_ids.float(), token_logprobs.float(), base_t, unit_ub_t]
    if ref_token_logprobs is not None:
        parts.append(ref_token_logprobs.to(device=device, dtype=torch.float32))
    core = torch.cat(parts, dim=-1).flatten(1)
    metrics_t = torch.from_numpy(metrics_mat).to(device=device, dtype=torch.float32)
    return torch.cat((core, metrics_t), dim=-1)


def unpack_in_process_embedding_with_ref(
    out_mat: np.ndarray,
    group_size: int,
    unique_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack wire matrix with or without ``ref_token_logprobs`` and apply linear ``unique_weight`` scaling.

    Returns ``(tok_i32, lp_f32, ref_lp_f32, u32_mat, raw_rewards_f64, scaled_metrics_f64)``.
    """
    squeeze_batch = out_mat.ndim == 1
    mat_2d = out_mat[None, :] if squeeze_batch else out_mat
    num_q, total_width = mat_2d.shape
    w_no_ref = expected_in_process_embedding_width(group_size, include_ref_logprobs=False)
    w_with_ref = expected_in_process_embedding_width(group_size, include_ref_logprobs=True)
    if total_width == w_no_ref:
        beam_cols = IN_PROCESS_BEAM_COLS
        has_ref = False
    elif total_width == w_with_ref:
        beam_cols = IN_PROCESS_BEAM_COLS_WITH_REF
        has_ref = True
    else:
        raise ValueError(
            f"Unexpected in-process embedding width {total_width} for group_size={group_size} "
            f"(expected {w_no_ref} or {w_with_ref})"
        )

    core_cols = group_size * beam_cols
    core = mat_2d[:, :core_cols].reshape(num_q, group_size, beam_cols)

    tok_i32 = core[:, :, :4].astype(np.int32)
    lp_f32 = np.ascontiguousarray(core[:, :, 4:8], dtype=np.float32)
    base_f64 = core[:, :, 8].astype(np.float64)
    unit_ub_f64 = core[:, :, 9].astype(np.float64)
    ref_lp_f32 = np.ascontiguousarray(core[:, :, 10:14], dtype=np.float32) if has_ref else None
    raw_f64 = base_f64 + float(unique_weight) * unit_ub_f64
    u32_mat = pack_docids_u32_from_tokens(tok_i32)

    metrics_f64 = mat_2d[:, core_cols:].astype(np.float64, copy=True)
    w = float(unique_weight)
    metrics_f64[:, 9] *= w
    metrics_f64[:, 10] *= w
    metrics_f64[:, 11] *= w
    metrics_f64[:, 14] = metrics_f64[:, 12] + metrics_f64[:, 11]
    metrics_f64[:, 15] = metrics_f64[:, 13] + metrics_f64[:, 11]
    actual_mean_rew = metrics_f64[:, 16] + w * metrics_f64[:, 25]
    metrics_f64[:, 16] = actual_mean_rew
    metrics_f64[:, 25] = actual_mean_rew

    if squeeze_batch:
        return (
            tok_i32[0],
            lp_f32[0],
            None if ref_lp_f32 is None else ref_lp_f32[0],
            u32_mat[0],
            raw_f64[0],
            metrics_f64[0],
        )
    return tok_i32, lp_f32, ref_lp_f32, u32_mat, raw_f64, metrics_f64


def unpack_in_process_embedding(
    out_mat: np.ndarray,
    group_size: int,
    unique_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack wire matrix and return ``(tok_i32, lp_f32, u32_mat, raw_rewards_f64, scaled_metrics_f64)``."""
    tok_i32, lp_f32, _, u32_mat, raw_f64, metrics_f64 = unpack_in_process_embedding_with_ref(
        out_mat,
        group_size,
        unique_weight,
    )
    return tok_i32, lp_f32, u32_mat, raw_f64, metrics_f64


def pack_group_tokens_flat(
    prompt_ids_list: Sequence[Sequence[int]],
    tok_i32: np.ndarray,
    *,
    pad_tok_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``[B, G, 4]`` beam tokens with deduplicated group prompts into flat ``int32`` buffers."""
    num_q = len(prompt_ids_list)
    if num_q == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    group_size = int(tok_i32.shape[1])
    n_samples = num_q * group_size
    tok_chunks: list[np.ndarray] = []
    if group_size > 1:
        tail_5 = np.empty((num_q, group_size - 1, RQ_CODE_NUM + 1), dtype=np.int32)
        tail_5[:, :, 0] = pad_tok_id
        tail_5[:, :, 1:] = tok_i32[:, 1:, :]
        tail_flat = tail_5.reshape(num_q, -1)
        len_2d = np.full((num_q, group_size), RQ_CODE_NUM + 1, dtype=np.int32)
        for q_i, p_ids in enumerate(prompt_ids_list):
            p_arr = np.asarray(p_ids, dtype=np.int32)
            len_2d[q_i, 0] = int(p_arr.shape[0]) + RQ_CODE_NUM
            tok_chunks.extend((p_arr, tok_i32[q_i, 0], tail_flat[q_i]))
        return np.concatenate(tok_chunks), len_2d.reshape(n_samples)

    len_1d = np.empty(num_q, dtype=np.int32)
    for q_i, p_ids in enumerate(prompt_ids_list):
        p_arr = np.asarray(p_ids, dtype=np.int32)
        len_1d[q_i] = int(p_arr.shape[0]) + RQ_CODE_NUM
        tok_chunks.extend((p_arr, tok_i32[q_i, 0]))
    return np.concatenate(tok_chunks), len_1d


def extract_query_from_decoded_prompt(decoded: str) -> str | None:
    """Extract normalized query text between ``PROMPT_QUERY_PREFIX`` and ``PROMPT_QUERY_SUFFIX``."""
    start = decoded.find(PROMPT_QUERY_PREFIX)
    if start < 0:
        return None
    content_start = start + len(PROMPT_QUERY_PREFIX)
    end = decoded.rfind(PROMPT_QUERY_SUFFIX)
    if end < content_start:
        return None
    q_str = decoded[content_start:end]
    return q_str if q_str.strip() else " "


def baseline_cache_key(query: str, market: str | None) -> str:
    if market is None:
        return query
    return f"{market.strip().upper()}\x00{query}"


def rollout_market_sideband_path(local_gpu_id: int) -> Path:
    shm = Path("/dev/shm")
    base_dir = shm if shm.is_dir() else Path(tempfile.gettempdir())
    return base_dir / f"gr_rollout_markets_gpu{int(local_gpu_id)}.json"


def write_rollout_market_sideband(
    local_gpu_id: int,
    market_by_query: Mapping[str, str],
    *,
    merge: bool = False,
) -> None:
    """Atomically publish per-GPU ``query -> market`` sideband metadata in ``/dev/shm``."""
    dst = rollout_market_sideband_path(local_gpu_id)
    payload: dict[str, str]
    if merge and dst.is_file():
        existing = json.loads(dst.read_text(encoding="utf-8"))
        payload = {**existing, **market_by_query} if isinstance(existing, dict) else dict(market_by_query)
    else:
        payload = dict(market_by_query)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", dir=dst.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(dst)
    finally:
        tmp_path.unlink(missing_ok=True)


class RolloutMarketReader:
    """Cached ``/dev/shm`` reader reloading ``query -> market`` only when ``st_mtime_ns`` changes."""

    def __init__(self) -> None:
        self._stamp_by_gpu: dict[int, tuple[int, int]] = {}
        self._map_by_gpu: dict[int, dict[str, str]] = {}

    def load(self, local_gpu_id: int) -> dict[str, str]:
        path = rollout_market_sideband_path(local_gpu_id)
        if not path.is_file():
            raise FileNotFoundError(f"Rollout market sideband file missing for GPU {local_gpu_id}: {path}")
        st = path.stat()
        stamp = (st.st_mtime_ns, st.st_size)
        if self._stamp_by_gpu.get(local_gpu_id) == stamp:
            return self._map_by_gpu[local_gpu_id]
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid rollout market sideband JSON in {path}")
        parsed = {str(k): str(v).strip().upper() for k, v in raw.items()}
        self._stamp_by_gpu[local_gpu_id] = stamp
        self._map_by_gpu[local_gpu_id] = parsed
        return parsed


def partition_conflict_free_waves(
    query_keys: Sequence[str],
    markets: Sequence[str],
    batch_sz: int,
) -> list[tuple[dict[str, str], list[tuple[int, int]]]]:
    """Partition ``[0..N)`` into ``(market_map, [(st, ed), ...])`` waves with no ``query -> market`` ambiguity."""
    num_q = len(query_keys)
    if len(markets) != num_q:
        raise ValueError(f"query_keys length {num_q} != markets length {len(markets)}")
    if num_q == 0:
        return []
    if batch_sz <= 0:
        raise ValueError(f"batch_sz must be positive, got {batch_sz}")

    chunks: list[tuple[int, int, dict[str, str]]] = []
    st = 0
    while st < num_q:
        limit = min(st + batch_sz, num_q)
        chunk_map: dict[str, str] = {}
        ed = st
        while ed < limit:
            qk = query_keys[ed]
            mkt = markets[ed].strip().upper()
            if not mkt:
                raise ValueError(f"Empty market at rollout index {ed}")
            prev = chunk_map.get(qk)
            if prev is not None and prev != mkt:
                break
            chunk_map[qk] = mkt
            ed += 1
        chunks.append((st, ed, chunk_map))
        st = ed

    waves: list[tuple[dict[str, str], list[tuple[int, int]]]] = []
    cur_map: dict[str, str] = {}
    cur_spans: list[tuple[int, int]] = []
    for c_st, c_ed, c_map in chunks:
        if any(cur_map.get(k, v) != v for k, v in c_map.items()):
            waves.append((cur_map, cur_spans))
            cur_map = dict(c_map)
            cur_spans = [(c_st, c_ed)]
        else:
            cur_map.update(c_map)
            cur_spans.append((c_st, c_ed))
    if cur_spans:
        waves.append((cur_map, cur_spans))
    return waves

