"""GPU-vectorized batch reward, novelty, metrics, and doc2k vote reducer."""

from __future__ import annotations

from collections.abc import Sequence
import time
from typing import cast

import numpy as np
import torch

from examples.experimental.generative_retriever.index.doc2k_voting import (
    Doc2kVoteDelta,
    compute_head_cutoff,
    compute_natural_winner_counts,
    partition_head_and_tail_indices,
    record_query_enrichment_votes,
)
from examples.experimental.generative_retriever.reward.in_process_protocol import (
    IN_PROCESS_METRIC_KEYS,
    baseline_cache_key,
)
from examples.experimental.generative_retriever.reward.keyword_ecpm_store import (
    KeywordEcpmStore,
    compute_baseline_eta_and_vref,
)
from examples.experimental.generative_retriever.reward.online_retrieve_store import (
    OnlineRetrieveStore,
)
from examples.experimental.generative_retriever.reward.precompiled_keywords import (
    BaselineKidSets,
    PackedPairScorer,
)
from examples.experimental.generative_retriever.reward.relevance_reward import (
    DOC2K_MIN_GROUP_SAMPLES,
    DOC2K_PRUNE_FLOOR,
    PM_THRESHOLD,
    SM_THRESHOLD,
)
from examples.experimental.generative_retriever.runtime.gr_config import (
    DocidDenomMode,
    GRConfig,
)
from examples.experimental.generative_retriever.services.lru_cache import LRUCache
from examples.experimental.generative_retriever.services.mapping_service import ResidentMapping

_TOTAL_METRIC_COLS = len(IN_PROCESS_METRIC_KEYS)


def gpu_not_in_sorted(keys_i64: torch.Tensor, sorted_set_i64: torch.Tensor) -> torch.Tensor:
    n_set = int(sorted_set_i64.numel())
    if n_set == 0 or keys_i64.numel() == 0:
        return torch.ones_like(keys_i64, dtype=torch.bool)
    pos = torch.searchsorted(sorted_set_i64, keys_i64)
    clamped = pos.clamp_max(n_set - 1)
    return (pos >= n_set) | (sorted_set_i64[clamped] != keys_i64)


def docid_denominator_gpu(
    lens_f64: torch.Tensor,
    *,
    denom_mode: DocidDenomMode = "sqrt",
    base_mean_len_per_sample: torch.Tensor | None = None,
) -> torch.Tensor:
    clamped = lens_f64.clamp_min(1.0)
    if denom_mode == "sqrt":
        return torch.sqrt(clamped)
    if denom_mode == "sat_base":
        if base_mean_len_per_sample is None:
            raise ValueError("base_mean_len_per_sample is required when denom_mode='sat_base'")
        kappa = base_mean_len_per_sample.to(dtype=torch.float64, device=lens_f64.device).clamp_min(1.0)
        excess = (lens_f64 - 1.0).clamp_min(0.0)
        return torch.sqrt(clamped * (1.0 + excess / kappa))
    raise ValueError(f"Unsupported docid_denom_mode: {denom_mode!r}")


def pack_vk_sorted(sets_per_v: list[frozenset[int]], device: torch.device) -> torch.Tensor:
    parts = [
        (np.int64(v_idx) << np.int64(32)) | np.fromiter(item, dtype=np.int64, count=len(item))
        for v_idx, item in enumerate(sets_per_v)
        if item
    ]
    if not parts:
        return torch.empty(0, dtype=torch.int64, device=device)
    merged = np.concatenate(parts)
    merged.sort()
    return torch.from_numpy(merged).to(device=device, non_blocking=True)


def _populate_missing_baselines(
    *,
    miss_q_list: list[str],
    miss_markets: Sequence[str | None] | None,
    base_lens_2d_np: np.ndarray,
    base_edge_m_np: np.ndarray,
    base_edge_kid_np: np.ndarray,
    eem_gpu: torch.Tensor | None,
    pm_sm_gpu: torch.Tensor,
    inv_base_gpu: torch.Tensor,
    baseline_kid_cache: LRUCache[str, BaselineKidSets],
    gr_config: GRConfig,
    keyword_ecpm_store: KeywordEcpmStore | None = None,
) -> None:
    if not miss_q_list:
        return
    base_scores_np = pm_sm_gpu[inv_base_gpu].to(torch.float32).detach().cpu().numpy()
    base_pm_np = base_scores_np[:, 0]
    base_sm_np = base_scores_np[:, 1]
    base_pm_ok_np = base_pm_np >= PM_THRESHOLD
    base_sm_ok_np = base_sm_np >= SM_THRESHOLD
    base_eem_np = (
        eem_gpu[inv_base_gpu].to(torch.float32).detach().cpu().numpy()
        if eem_gpu is not None
        else None
    )
    eem_thresh = gr_config.eem_threshold
    m_bounds = np.searchsorted(base_edge_m_np, np.arange(len(miss_q_list) + 1))
    for m_idx, q_str in enumerate(miss_q_list):
        st, ed = int(m_bounds[m_idx]), int(m_bounds[m_idx + 1])
        kids_sl = base_edge_kid_np[st:ed]
        full_pm = frozenset(int(x) for x in kids_sl[base_pm_ok_np[st:ed]].tolist())
        full_sm = frozenset(int(x) for x in kids_sl[base_sm_ok_np[st:ed]].tolist())
        full_eem = (
            frozenset(int(x) for x in kids_sl[base_eem_np[st:ed] >= eem_thresh].tolist())
            if base_eem_np is not None
            else frozenset()
        )
        u_kids, u_idx = np.unique(kids_sl, return_index=True)
        total_u = int(u_kids.size)
        if total_u > 0:
            u_pm = base_pm_np[st:ed][u_idx]
            u_sm = base_sm_np[st:ed][u_idx]
            u_pm_ok = u_pm >= PM_THRESHOLD
            u_sm_ok = u_sm >= SM_THRESHOLD
            u_eem = base_eem_np[st:ed][u_idx] if base_eem_np is not None else np.zeros(total_u, dtype=np.float32)
            u_eem_ok = u_eem >= eem_thresh
            if keyword_ecpm_store is not None:
                mkt_str = None if miss_markets is None else miss_markets[m_idx]
                mkt_row = keyword_ecpm_store.market_index(mkt_str)
                if mkt_row >= 0:
                    u_v = keyword_ecpm_store.lookup_values_cpu(mkt_row, u_kids)
                    u_eta, v_ref = compute_baseline_eta_and_vref(
                        u_v,
                        u_pm_ok | u_sm_ok,
                        market_median_v=keyword_ecpm_store.market_median_v(mkt_row),
                        clip_min=gr_config.ecpm_clip_min,
                        clip_max=gr_config.ecpm_clip_max,
                    )
                else:
                    u_eta = np.ones(total_u, dtype=np.float64)
                    v_ref = 0.0
            else:
                u_eta = np.ones(total_u, dtype=np.float64)
                v_ref = 0.0
            disc_eem_sum = float(np.sum(u_eta[u_eem_ok]))
            disc_pm_sum = float(np.sum(u_eta[u_pm_ok]))
            disc_sm_sum = float(np.sum(u_eta[u_sm_ok]))
            norm_eem_sum = float(np.sum(u_eta * np.clip(u_eem * (1.0 / eem_thresh), 0.0, 1.0)))
            norm_pm_sum = float(np.sum(u_eta * np.clip(u_pm * (1.0 / PM_THRESHOLD), 0.0, 1.0)))
            norm_sm_sum = float(np.sum(u_eta * np.clip(u_sm * (1.0 / SM_THRESHOLD), 0.0, 1.0)))
        else:
            disc_eem_sum = disc_pm_sum = disc_sm_sum = 0.0
            norm_eem_sum = norm_pm_sum = norm_sm_sum = 0.0
            v_ref = 0.0
        row_lens = base_lens_2d_np[m_idx]
        ne_lens = row_lens[row_lens > 0]
        mean_ne_len = float(np.mean(ne_lens)) if ne_lens.size > 0 else 1.0
        baseline_kid_cache.put(
            q_str,
            BaselineKidSets(
                pm=full_pm,
                sm=full_sm,
                total_unique_kids=total_u,
                mean_nonempty_bucket_len=mean_ne_len,
                norm_pm_sum=norm_pm_sum,
                norm_sm_sum=norm_sm_sum,
                eem=full_eem,
                disc_eem_sum=disc_eem_sum,
                disc_pm_sum=disc_pm_sum,
                disc_sm_sum=disc_sm_sum,
                norm_eem_sum=norm_eem_sum,
                ecpm_v_ref=v_ref,
            ),
        )


def compute_dinkelbach_watermarks_gpu(
    *,
    num_queries: int,
    edge_query_idx: torch.Tensor,
    inv_freq: torch.Tensor,
    pm_rel: torch.Tensor,
    sm_rel: torch.Tensor,
    unit_ub: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-query deduplicated ``(p_ref_pm, p_ref_sm, u_ref)`` rollout watermarks."""
    _, p_pm, p_sm, u_ref = compute_dinkelbach_watermarks_3head_gpu(
        num_queries=num_queries,
        edge_query_idx=edge_query_idx,
        inv_freq=inv_freq,
        eem_rel=torch.zeros_like(pm_rel),
        pm_rel=pm_rel,
        sm_rel=sm_rel,
        unit_ub=unit_ub,
    )
    return p_pm, p_sm, u_ref


def compute_dinkelbach_watermarks_3head_gpu(
    *,
    num_queries: int,
    edge_query_idx: torch.Tensor,
    inv_freq: torch.Tensor,
    eem_rel: torch.Tensor,
    pm_rel: torch.Tensor,
    sm_rel: torch.Tensor,
    unit_ub: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-query deduplicated ``(p_ref_eem, p_ref_pm, p_ref_sm, u_ref)`` rollout watermarks."""
    zeros = torch.zeros(num_queries, dtype=torch.float64, device=inv_freq.device)
    if edge_query_idx.numel() == 0:
        return zeros, zeros, zeros, zeros
    grp_u_cols = torch.stack(
        (inv_freq, eem_rel * inv_freq, pm_rel * inv_freq, sm_rel * inv_freq, unit_ub * inv_freq),
        dim=1,
    )
    grp_u_sums = torch.zeros((num_queries, 5), dtype=torch.float64, device=inv_freq.device)
    grp_u_sums.index_add_(0, edge_query_idx, grp_u_cols)
    denom_u = grp_u_sums[:, 0].clamp_min(1.0)
    return (
        grp_u_sums[:, 1] / denom_u,
        grp_u_sums[:, 2] / denom_u,
        grp_u_sums[:, 3] / denom_u,
        grp_u_sums[:, 4] / denom_u,
    )


def _reduce_edge_metrics_gpu(
    *,
    n_valid: int,
    group_size: int,
    pol_lens_gpu: torch.Tensor,
    pol_edge_s_gpu: torch.Tensor,
    pol_edge_v_gpu: torch.Tensor,
    pol_edge_kid_gpu: torch.Tensor,
    eem_pol: torch.Tensor | None,
    pm_sm_pol: torch.Tensor,
    sorted_bpm_gpu: torch.Tensor,
    sorted_bsm_gpu: torch.Tensor,
    base_p_eem_gpu: torch.Tensor,
    base_p_pm_gpu: torch.Tensor,
    base_p_sm_gpu: torch.Tensor,
    base_mean_len_gpu: torch.Tensor,
    gr_config: GRConfig,
    has_unique_query_mask: torch.Tensor | None = None,
    eta_pol_gpu: torch.Tensor | None = None,
    dead_pol_gpu: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = pol_lens_gpu.device
    n_samples = n_valid * group_size
    e_pol = int(pol_edge_kid_gpu.numel())
    lens_f64 = pol_lens_gpu.to(torch.float64).clamp_min(1.0)
    inv_n_f64 = 1.0 / lens_f64

    pm_f = pm_sm_pol[:, 0].to(torch.float64)
    sm_f = pm_sm_pol[:, 1].to(torch.float64)
    eem_f = eem_pol.to(torch.float64) if eem_pol is not None else torch.zeros_like(pm_f)
    norm_eem = torch.clamp(eem_f * (1.0 / gr_config.eem_threshold), max=1.0)
    norm_pm = torch.clamp(pm_f * (1.0 / PM_THRESHOLD), max=1.0)
    norm_sm = torch.clamp(sm_f * (1.0 / SM_THRESHOLD), max=1.0)
    e_ok = eem_f >= gr_config.eem_threshold
    p_ok = pm_f >= PM_THRESHOLD
    s_ok = sm_f >= SM_THRESHOLD
    eem_p = e_ok.to(torch.float64)
    pm_p = p_ok.to(torch.float64)
    sm_p = s_ok.to(torch.float64)

    eta_f64 = torch.ones_like(pm_f) if eta_pol_gpu is None else eta_pol_gpu
    dead_f64 = torch.zeros_like(pm_f) if dead_pol_gpu is None else dead_pol_gpu
    use_eem = gr_config.enable_eem_head
    disc_b = eta_f64 * ((eem_p + pm_p + sm_p) if use_eem else (pm_p + sm_p))
    cont_b = eta_f64 * ((norm_eem + norm_pm + norm_sm) if use_eem else (norm_pm + norm_sm))
    rel_q = 0.5 * (norm_pm + norm_sm)

    vk_pol_gpu = (pol_edge_v_gpu << 32) | pol_edge_kid_gpu
    _, inv_vk, counts_vk = torch.unique(vk_pol_gpu, return_inverse=True, return_counts=True)
    inv_freq = 1.0 / counts_vk[inv_vk].to(torch.float64)

    u_pm = gpu_not_in_sorted(vk_pol_gpu, sorted_bpm_gpu)
    u_sm = gpu_not_in_sorted(vk_pol_gpu, sorted_bsm_gpu)
    if has_unique_query_mask is not None:
        edge_has_u = has_unique_query_mask[pol_edge_v_gpu]
        u_pm = u_pm & edge_has_u
        u_sm = u_sm & edge_has_u
    pm_u_el = u_pm & p_ok
    sm_u_el = u_sm & s_ok
    u_el = pm_u_el | sm_u_el
    rel_el = p_ok | s_ok
    any_u = u_pm | u_sm

    unit_pm_ub = torch.where(pm_u_el, 0.5 * rel_q, 0.0)
    unit_sm_ub = torch.where(sm_u_el, 0.5 * rel_q, 0.0)
    unit_ub = unit_pm_ub + unit_sm_ub

    is_cont = gr_config.reward_mode == "continuous_relevance_unique"
    eem_rel_raw = (norm_eem if is_cont else eem_p) if use_eem else torch.zeros_like(pm_p)
    pm_rel_raw = norm_pm if is_cont else pm_p
    sm_rel_raw = norm_sm if is_cont else sm_p
    eem_rel = eta_f64 * eem_rel_raw
    pm_rel = eta_f64 * pm_rel_raw
    sm_rel = eta_f64 * sm_rel_raw
    base_raw = cont_b if is_cont else disc_b
    centered_ub = unit_ub
    zeros_q = torch.zeros(n_valid, dtype=torch.float64, device=device)
    if e_pol > 0:
        p_roll_eem, p_roll_pm, p_roll_sm, u_ref = compute_dinkelbach_watermarks_3head_gpu(
            num_queries=n_valid,
            edge_query_idx=pol_edge_v_gpu,
            inv_freq=inv_freq,
            eem_rel=eem_rel,
            pm_rel=pm_rel,
            sm_rel=sm_rel,
            unit_ub=unit_ub,
        )
        if gr_config.watermark_mode == "base_ratchet":
            p_ref_eem = torch.maximum(base_p_eem_gpu, p_roll_eem) if use_eem else zeros_q
            p_ref_pm = torch.maximum(base_p_pm_gpu, p_roll_pm)
            p_ref_sm = torch.maximum(base_p_sm_gpu, p_roll_sm)
        else:
            p_ref_eem = p_roll_eem if use_eem else zeros_q
            p_ref_pm = p_roll_pm
            p_ref_sm = p_roll_sm
        water_sum = p_ref_eem + p_ref_pm + p_ref_sm
        base_raw = base_raw - water_sum[pol_edge_v_gpu]
        centered_ub = unit_ub - u_ref[pol_edge_v_gpu]
    else:
        if gr_config.watermark_mode == "base_ratchet":
            p_ref_eem = base_p_eem_gpu if use_eem else zeros_q
            p_ref_pm = base_p_pm_gpu
            p_ref_sm = base_p_sm_gpu
        else:
            p_ref_eem = p_ref_pm = p_ref_sm = zeros_q
        water_sum = p_ref_eem + p_ref_pm + p_ref_sm
        u_ref = zeros_q
    base_rew = base_raw * inv_freq
    unit_ub_rew = centered_ub * inv_freq

    edge_cols = torch.stack(
        (
            pm_f,
            sm_f,
            pm_p,
            sm_p,
            norm_pm,
            norm_sm,
            pm_rel_raw,
            sm_rel_raw,
            rel_q,
            unit_pm_ub,
            unit_sm_ub,
            unit_ub,
            disc_b,
            cont_b,
            disc_b + unit_ub,
            cont_b + unit_ub,
            base_rew,
            u_pm.to(torch.float64),
            u_sm.to(torch.float64),
            (u_pm & u_sm).to(torch.float64),
            rel_el.to(torch.float64),
            pm_u_el.to(torch.float64),
            sm_u_el.to(torch.float64),
            u_el.to(torch.float64),
            torch.where(any_u, rel_q, 0.0),
            any_u.to(torch.float64),
            unit_ub_rew,
            eem_f,
            eem_p,
            eta_f64,
            dead_f64,
        ),
        dim=1,
    )
    sample_sums = torch.zeros((n_samples, 31), dtype=torch.float64, device=device)
    if e_pol > 0:
        sample_sums.index_add_(0, pol_edge_s_gpu, edge_cols)
        empty_mask_1d = pol_lens_gpu == 0
        if bool(empty_mask_1d.any().item()):
            sample_v_gpu = torch.div(
                torch.arange(n_samples, device=device, dtype=torch.int64),
                group_size,
                rounding_mode="floor",
            )
            empty_v = sample_v_gpu[empty_mask_1d]
            sample_sums[empty_mask_1d, 16] = -water_sum[empty_v]
            sample_sums[empty_mask_1d, 26] = -u_ref[empty_v]

    base_mean_per_sample = (
        base_mean_len_gpu.repeat_interleave(group_size)
        if gr_config.docid_denom_mode == "sat_base"
        else None
    )
    denom_f64 = docid_denominator_gpu(
        pol_lens_gpu.to(torch.float64),
        denom_mode=gr_config.docid_denom_mode,
        base_mean_len_per_sample=base_mean_per_sample,
    )
    base_docid_np = (sample_sums[:, 16] / denom_f64).view(n_valid, group_size).detach().cpu().numpy().astype(np.float32)
    unit_ub_docid_np = (sample_sums[:, 26] / denom_f64).view(n_valid, group_size).detach().cpu().numpy().astype(np.float32)
    sample_has_pm_np = (sample_sums[:, 2] > 0.0).view(n_valid, group_size).detach().cpu().numpy()

    per_sample_means = sample_sums[:, :24] * inv_n_f64.unsqueeze(1)
    any_u_cnt = sample_sums[:, 25]
    u_qual_sample = torch.where(any_u_cnt > 0.0, sample_sums[:, 24] / any_u_cnt.clamp_min(1.0), 0.0)
    unit_ub_rew_mean = (sample_sums[:, 26] * inv_n_f64).unsqueeze(1)
    group_acc_np = (
        torch.cat((per_sample_means, u_qual_sample.unsqueeze(1), unit_ub_rew_mean), dim=1)
        .view(n_valid, group_size, 26)
        .mean(dim=1)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    extra_acc_np = (
        (sample_sums[:, 27:31] * inv_n_f64.unsqueeze(1))
        .view(n_valid, group_size, 4)
        .mean(dim=1)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    ug_mask = p_ok & s_ok & u_pm & u_sm
    return (
        base_docid_np,
        unit_ub_docid_np,
        group_acc_np,
        extra_acc_np,
        sample_has_pm_np,
        p_ok,
        ug_mask,
        pol_edge_kid_gpu,
    )


def accumulate_batch_doc2k_votes(
    *,
    pol_valid_u32: np.ndarray,
    pol_lens_np: np.ndarray,
    pol_edge_s_gpu: torch.Tensor,
    pol_edge_kid_gpu: torch.Tensor,
    p_ok: torch.Tensor,
    ug_mask: torch.Tensor,
    sample_has_pm_np: np.ndarray,
    token_logprobs: torch.Tensor,
    valid_rows: list[int],
    group_size: int,
    head_cutoffs: np.ndarray | None = None,
) -> Doc2kVoteDelta:
    """Extract fat-bucket survival edges and head-enrichment votes into a compact ``Doc2kVoteDelta``."""
    delta = Doc2kVoteDelta()
    n_valid = len(valid_rows)
    lens_2d = pol_lens_np.reshape(n_valid, group_size)
    r_offs = np.empty(len(pol_lens_np) + 1, dtype=np.int64)
    r_offs[0] = 0
    np.cumsum(pol_lens_np, out=r_offs[1:])

    fat_sample_mask_gpu = torch.from_numpy(pol_lens_np > DOC2K_PRUNE_FLOOR).to(device=p_ok.device)
    if pol_edge_s_gpu.numel() > 0:
        fp_idx = torch.nonzero(p_ok & fat_sample_mask_gpu[pol_edge_s_gpu], as_tuple=False).squeeze(-1)
        fp_s_np = pol_edge_s_gpu[fp_idx].detach().cpu().numpy()
        fp_kid_np = pol_edge_kid_gpu[fp_idx].detach().cpu().numpy()
        ug_idx = torch.nonzero(ug_mask, as_tuple=False).squeeze(-1)
        ug_s_np = pol_edge_s_gpu[ug_idx].detach().cpu().numpy()
        ug_kid_np = pol_edge_kid_gpu[ug_idx].detach().cpu().numpy()
        all_kids_cpu = pol_edge_kid_gpu.detach().cpu().numpy()
    else:
        fp_s_np = fp_kid_np = ug_s_np = ug_kid_np = all_kids_cpu = np.empty(0, dtype=np.int64)

    fp_bounds = np.searchsorted(fp_s_np, np.arange(n_valid * group_size + 1))
    ug_bounds = np.searchsorted(ug_s_np, np.arange(n_valid * group_size + 1))
    lp_np_all = token_logprobs[valid_rows].detach().cpu().numpy().sum(axis=-1)
    default_cutoff = compute_head_cutoff(group_size)

    for v in range(n_valid):
        s_base = v * group_size
        row_u32 = pol_valid_u32[v]
        row_lens = lens_2d[v]

        fat_cols = np.flatnonzero(row_lens > DOC2K_PRUNE_FLOOR)
        if fat_cols.size > 0:
            seen_fat: set[int] = set()
            for col in fat_cols.tolist():
                u32_val = int(row_u32[col])
                if u32_val in seen_fat:
                    continue
                seen_fat.add(u32_val)
                s_idx = s_base + col
                delta.docid_q_count[u32_val] = delta.docid_q_count.get(u32_val, 0) + 1
                fst, fed = int(fp_bounds[s_idx]), int(fp_bounds[s_idx + 1])
                for kid_p in fp_kid_np[fst:fed].tolist():
                    edge = (u32_val, int(kid_p))
                    delta.edge_passes[edge] = delta.edge_passes.get(edge, 0) + 1

        row_cutoff = int(head_cutoffs[v]) if head_cutoffs is not None else default_cutoff
        if (
            group_size < DOC2K_MIN_GROUP_SAMPLES
            or not (0 < row_cutoff < group_size)
            or int(ug_bounds[s_base + group_size]) == int(ug_bounds[s_base])
        ):
            continue
        head_indices, tail_indices = partition_head_and_tail_indices(
            group_size,
            lp_np_all[v],
            head_cutoff=row_cutoff,
        )
        head_chunks = [all_kids_cpu[r_offs[s_base + hi] : r_offs[s_base + hi + 1]] for hi in head_indices]
        head_kids_set = set(np.concatenate(head_chunks).tolist()) if head_chunks else set()
        tail_ug_slices = [ug_kid_np[int(ug_bounds[s_base + ti]) : int(ug_bounds[s_base + ti + 1])] for ti in tail_indices]
        record_query_enrichment_votes(
            row_u32=[int(x) for x in row_u32.tolist()],
            sample_lens=[int(x) for x in row_lens.tolist()],
            sample_has_pm=[bool(x) for x in sample_has_pm_np[v].tolist()],
            head_indices=head_indices,
            tail_indices=tail_indices,
            head_kids_set=head_kids_set,
            tail_unique_good_kids=tail_ug_slices,
            delta=delta,
        )
    return delta


def _lookup_policy_and_baseline_edges(
    *,
    mapping_engine: ResidentMapping,
    pol_valid_u32: np.ndarray,
    valid_queries: list[str],
    valid_markets: list[str] | None,
    q_to_uidx: dict[str, int],
    miss_entries: list[tuple[str, str, str | None, np.ndarray]],
    group_size: int,
    device: torch.device,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[str],
    list[str | None] | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    v_quidx_gpu = torch.as_tensor([q_to_uidx[q] for q in valid_queries], dtype=torch.int64, device=device)
    if valid_markets is None:
        pol_lens_np, pol_edge_s_np, pol_edge_kid_np = mapping_engine.lookup_flat_kids_csr(
            pol_valid_u32.reshape(-1),
            use_initial=False,
        )
    else:
        pol_lens_np, pol_edge_s_np, pol_edge_kid_np = mapping_engine.lookup_flat_kids_csr(
            pol_valid_u32.reshape(-1),
            use_initial=False,
            group_markets=valid_markets,
            group_size=group_size,
        )
    e_pol = int(pol_edge_kid_np.shape[0])
    pol_edge_v_np = pol_edge_s_np // group_size
    pol_edge_s_gpu = torch.from_numpy(pol_edge_s_np).to(device=device, non_blocking=True)
    pol_edge_kid_gpu = torch.from_numpy(pol_edge_kid_np).to(device=device, non_blocking=True)
    pol_edge_v_gpu = torch.div(pol_edge_s_gpu, group_size, rounding_mode="floor")
    pol_qk_gpu = (v_quidx_gpu[pol_edge_v_gpu] << 32) | pol_edge_kid_gpu

    miss_keys = [entry[0] for entry in miss_entries]
    miss_markets: list[str | None] | None = (
        [entry[2] for entry in miss_entries] if valid_markets is not None else None
    )
    if miss_entries:
        base_u32_stack = np.stack([entry[3] for entry in miss_entries], axis=0)
        b_cols = base_u32_stack.shape[1]
        if miss_markets is None:
            base_lens_np, base_edge_s_np, base_edge_kid_np = mapping_engine.lookup_flat_kids_csr(
                base_u32_stack.reshape(-1),
                use_initial=True,
            )
        else:
            base_lens_np, base_edge_s_np, base_edge_kid_np = mapping_engine.lookup_flat_kids_csr(
                base_u32_stack.reshape(-1),
                use_initial=True,
                group_markets=cast(list[str], miss_markets),
                group_size=b_cols,
            )
        base_lens_2d_np = base_lens_np.reshape(len(miss_entries), b_cols)
        base_edge_m_np = base_edge_s_np // b_cols
        miss_quidx_gpu = torch.as_tensor([q_to_uidx[entry[1]] for entry in miss_entries], dtype=torch.int64, device=device)
        base_edge_m_gpu = torch.from_numpy(base_edge_m_np).to(device=device, non_blocking=True)
        base_edge_kid_gpu = torch.from_numpy(base_edge_kid_np).to(device=device, non_blocking=True)
        all_qk_gpu = torch.cat((pol_qk_gpu, (miss_quidx_gpu[base_edge_m_gpu] << 32) | base_edge_kid_gpu), dim=0)
    else:
        base_lens_2d_np = np.empty((0, 0), dtype=np.int64)
        base_edge_m_np = base_edge_kid_np = np.empty(0, dtype=np.int64)
        all_qk_gpu = pol_qk_gpu

    unique_qk_gpu, inv_all_gpu = torch.unique(all_qk_gpu, sorted=True, return_inverse=True)
    return (
        pol_lens_np,
        pol_edge_v_np,
        pol_edge_kid_np,
        pol_edge_s_gpu,
        pol_edge_v_gpu,
        pol_edge_kid_gpu,
        miss_keys,
        miss_markets,
        base_lens_2d_np,
        base_edge_m_np,
        base_edge_kid_np,
        unique_qk_gpu,
        inv_all_gpu,
        e_pol,
    )


def score_batch_gpu_vectorized(
    *,
    scorer: PackedPairScorer,
    mapping_engine: ResidentMapping,
    baseline_kid_cache: LRUCache[str, BaselineKidSets],
    queries: list[str | None],
    markets: Sequence[str | None] | None = None,
    pol_u32: np.ndarray,
    token_logprobs: torch.Tensor,
    baseline_u32_by_q: dict[str, np.ndarray],
    base_hits: int,
    base_misses: int,
    gr_config: GRConfig,
    online_retrieve_store: OnlineRetrieveStore | None = None,
    keyword_ecpm_store: KeywordEcpmStore | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Doc2kVoteDelta]:
    """Score a batch of generated docID groups on GPU and return linear reward components + doc2k delta."""
    started = time.perf_counter()
    device = scorer.device
    batch_size, group_size = pol_u32.shape
    need_markets = gr_config.market_filter or keyword_ecpm_store is not None
    if need_markets and (markets is None or len(markets) != batch_size):
        raise ValueError("score_batch_gpu_vectorized requires per-row markets when market_filter or keyword_ecpm_store is enabled")
    valid_rows: list[int] = []
    valid_queries: list[str] = []
    valid_markets: list[str] | None = [] if need_markets else None
    for idx, q in enumerate(queries):
        if q is not None:
            valid_rows.append(idx)
            valid_queries.append(q)
            if valid_markets is not None:
                assert markets is not None
                raw_mkt = markets[idx]
                if not isinstance(raw_mkt, str) or not raw_mkt.strip():
                    raise ValueError(f"Empty market for valid rollout query at row {idx}: {q!r}")
                valid_markets.append(raw_mkt.strip().upper())
    n_valid = len(valid_rows)
    if n_valid == 0:
        zeros_2d = np.zeros((batch_size, group_size), dtype=np.float32)
        return (
            zeros_2d,
            zeros_2d.copy(),
            np.zeros((batch_size, _TOTAL_METRIC_COLS), dtype=np.float32),
            Doc2kVoteDelta(),
        )

    unique_queries: list[str] = list(dict.fromkeys(valid_queries))
    q_to_uidx: dict[str, int] = {q: idx for idx, q in enumerate(unique_queries)}
    pol_valid_u32 = pol_u32[valid_rows]
    valid_bkeys: list[str] = []
    miss_entries: list[tuple[str, str, str | None, np.ndarray]] = []
    seen_miss: set[str] = set()
    filter_markets = valid_markets if gr_config.market_filter else None
    for v_idx, q_str in enumerate(valid_queries):
        mkt_str = None if valid_markets is None else valid_markets[v_idx]
        bkey = baseline_cache_key(q_str, mkt_str)
        valid_bkeys.append(bkey)
        if bkey in seen_miss or baseline_kid_cache.get(bkey) is not None:
            continue
        u32_row = baseline_u32_by_q.get(bkey)
        if u32_row is None and mkt_str is not None:
            u32_row = baseline_u32_by_q.get(q_str)
        if u32_row is not None:
            seen_miss.add(bkey)
            miss_entries.append((bkey, q_str, mkt_str, u32_row))

    (
        pol_lens_np,
        pol_edge_v_np,
        pol_edge_kid_np,
        pol_edge_s_gpu,
        pol_edge_v_gpu,
        pol_edge_kid_gpu,
        miss_keys,
        miss_filter_markets,
        base_lens_2d_np,
        base_edge_m_np,
        base_edge_kid_np,
        unique_qk_gpu,
        inv_all_gpu,
        e_pol,
    ) = _lookup_policy_and_baseline_edges(
        mapping_engine=mapping_engine,
        pol_valid_u32=pol_valid_u32,
        valid_queries=valid_queries,
        valid_markets=filter_markets,
        q_to_uidx=q_to_uidx,
        miss_entries=miss_entries,
        group_size=group_size,
        device=device,
    )

    raw_scores_gpu, delta_stats = scorer.score_packed_qk_gpu(unique_queries, unique_qk_gpu)
    if raw_scores_gpu.ndim != 2 or raw_scores_gpu.shape[1] not in (2, 3):
        raise ValueError(f"Expected 2 or 3 relevance score columns, got shape {raw_scores_gpu.shape}")
    if raw_scores_gpu.shape[1] == 3:
        eem_all_gpu: torch.Tensor | None = raw_scores_gpu[:, 0]
        pm_sm_gpu = raw_scores_gpu[:, 1:3]
    else:
        if gr_config.enable_eem_head:
            raise ValueError("enable_eem_head=True requires a 3-head (EEM, PM, SM) pair scorer")
        eem_all_gpu = None
        pm_sm_gpu = raw_scores_gpu

    miss_ecpm_markets = [entry[2] for entry in miss_entries] if valid_markets is not None else miss_filter_markets
    _populate_missing_baselines(
        miss_q_list=miss_keys,
        miss_markets=miss_ecpm_markets,
        base_lens_2d_np=base_lens_2d_np,
        base_edge_m_np=base_edge_m_np,
        base_edge_kid_np=base_edge_kid_np,
        eem_gpu=eem_all_gpu,
        pm_sm_gpu=pm_sm_gpu,
        inv_base_gpu=inv_all_gpu[e_pol:],
        baseline_kid_cache=baseline_kid_cache,
        gr_config=gr_config,
        keyword_ecpm_store=keyword_ecpm_store,
    )

    is_cont_mode = gr_config.reward_mode == "continuous_relevance_unique"
    base_pm_list: list[frozenset[int]] = []
    base_sm_list: list[frozenset[int]] = []
    base_p_eem_vals: list[float] = []
    base_p_pm_vals: list[float] = []
    base_p_sm_vals: list[float] = []
    base_mean_lens: list[float] = []
    v_refs_list: list[float] = []
    for bkey in valid_bkeys:
        bset = baseline_kid_cache.get(bkey)
        if bset is None:
            raise KeyError(f"Missing baseline keyword set for key {bkey!r}")
        if online_retrieve_store is None:
            base_pm_list.append(bset.pm)
            base_sm_list.append(bset.sm)
        if bset.total_unique_kids > 0:
            inv_bu = 1.0 / float(bset.total_unique_kids)
            disc_pm = float(len(bset.pm)) if bset.disc_pm_sum is None else bset.disc_pm_sum
            disc_sm = float(len(bset.sm)) if bset.disc_sm_sum is None else bset.disc_sm_sum
            base_p_eem_vals.append((bset.norm_eem_sum if is_cont_mode else bset.disc_eem_sum) * inv_bu)
            base_p_pm_vals.append((bset.norm_pm_sum if is_cont_mode else disc_pm) * inv_bu)
            base_p_sm_vals.append((bset.norm_sm_sum if is_cont_mode else disc_sm) * inv_bu)
        else:
            base_p_eem_vals.append(0.0)
            base_p_pm_vals.append(0.0)
            base_p_sm_vals.append(0.0)
        base_mean_lens.append(bset.mean_nonempty_bucket_len)
        v_refs_list.append(bset.ecpm_v_ref)

    if online_retrieve_store is not None:
        has_unique_query_mask, online_vk_sorted_gpu = online_retrieve_store.lookup_batch_packed(
            valid_bkeys,
            device,
        )
        sorted_bpm_gpu = online_vk_sorted_gpu
        sorted_bsm_gpu = online_vk_sorted_gpu
    else:
        has_unique_query_mask = None
        sorted_bpm_gpu = pack_vk_sorted(base_pm_list, device)
        sorted_bsm_gpu = pack_vk_sorted(base_sm_list, device)

    eta_pol_gpu: torch.Tensor | None = None
    dead_pol_gpu: torch.Tensor | None = None
    if keyword_ecpm_store is not None:
        assert valid_markets is not None
        mkt_rows_np = np.asarray(
            [keyword_ecpm_store.market_index(m) for m in valid_markets],
            dtype=np.int32,
        )
        eta_pol_gpu, dead_pol_gpu = keyword_ecpm_store.compute_policy_edge_eta_gpu(
            mkt_rows_np=mkt_rows_np,
            v_refs_np=np.asarray(v_refs_list, dtype=np.float64),
            pol_edge_v_np=pol_edge_v_np,
            pol_edge_kid_np=pol_edge_kid_np,
            clip_min=gr_config.ecpm_clip_min,
            clip_max=gr_config.ecpm_clip_max,
            device=device,
        )

    pol_inv = inv_all_gpu[:e_pol]
    (
        base_valid_np,
        unit_ub_valid_np,
        group_acc_np,
        extra_acc_np,
        sample_has_pm_np,
        p_ok,
        ug_mask,
        pol_edge_kid_gpu,
    ) = _reduce_edge_metrics_gpu(
        n_valid=n_valid,
        group_size=group_size,
        pol_lens_gpu=torch.from_numpy(pol_lens_np).to(device=device, non_blocking=True),
        pol_edge_s_gpu=pol_edge_s_gpu,
        pol_edge_v_gpu=pol_edge_v_gpu,
        pol_edge_kid_gpu=pol_edge_kid_gpu,
        eem_pol=eem_all_gpu[pol_inv] if eem_all_gpu is not None else None,
        pm_sm_pol=pm_sm_gpu[pol_inv],
        sorted_bpm_gpu=sorted_bpm_gpu,
        sorted_bsm_gpu=sorted_bsm_gpu,
        base_p_eem_gpu=torch.as_tensor(base_p_eem_vals, dtype=torch.float64, device=device),
        base_p_pm_gpu=torch.as_tensor(base_p_pm_vals, dtype=torch.float64, device=device),
        base_p_sm_gpu=torch.as_tensor(base_p_sm_vals, dtype=torch.float64, device=device),
        base_mean_len_gpu=torch.as_tensor(base_mean_lens, dtype=torch.float64, device=device),
        gr_config=gr_config,
        has_unique_query_mask=has_unique_query_mask,
        eta_pol_gpu=eta_pol_gpu,
        dead_pol_gpu=dead_pol_gpu,
    )

    if not gr_config.doc2k_disabled:
        effective_uw = 0.0 if gr_config.unique_anneal_mode == "off" else float(gr_config.unique_weight_start)
        head_cutoffs = (
            compute_natural_winner_counts(base_valid_np + effective_uw * unit_ub_valid_np)
            if gr_config.advantage_mode in {"pos_mean_quota", "pos_mean"}
            else None
        )
        vote_delta = accumulate_batch_doc2k_votes(
            pol_valid_u32=pol_valid_u32,
            pol_lens_np=pol_lens_np,
            pol_edge_s_gpu=pol_edge_s_gpu,
            pol_edge_kid_gpu=pol_edge_kid_gpu,
            p_ok=p_ok,
            ug_mask=ug_mask,
            sample_has_pm_np=sample_has_pm_np,
            token_logprobs=token_logprobs,
            valid_rows=valid_rows,
            group_size=group_size,
            head_cutoffs=head_cutoffs,
        )
    else:
        vote_delta = Doc2kVoteDelta()

    base_mat = np.zeros((batch_size, group_size), dtype=np.float32)
    unit_ub_mat = np.zeros((batch_size, group_size), dtype=np.float32)
    metrics_mat = np.zeros((batch_size, _TOTAL_METRIC_COLS), dtype=np.float32)
    base_mat[valid_rows] = base_valid_np
    unit_ub_mat[valid_rows] = unit_ub_valid_np
    metrics_mat[valid_rows, :26] = group_acc_np

    elapsed = time.perf_counter() - started
    n_vf = float(max(1, n_valid))
    tail = np.array(
        [
            elapsed / n_vf,
            1.0,
            float(baseline_kid_cache.stats().size),
            0.0,
            float(scorer.query_cache_size),
            float(scorer.keyword_cache_size),
            float(base_hits) / n_vf,
            float(base_misses) / n_vf,
            0.0,
            float(int(unique_qk_gpu.numel())) / n_vf,
            float(delta_stats["q_hits"]) / n_vf,
            float(delta_stats["q_misses"]) / n_vf,
            float(delta_stats["k_hits"]) / n_vf,
            0.0,
        ],
        dtype=np.float32,
    )
    metrics_mat[valid_rows, 26:40] = tail[None, :]
    metrics_mat[valid_rows, 40:44] = extra_acc_np
    return base_mat, unit_ub_mat, metrics_mat, vote_delta
