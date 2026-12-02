"""Local /tmp staging and static snapshot helpers for columnar DocID-to-keyword mappings."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any

from filelock import FileLock
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from examples.experimental.generative_retriever.index.id_text_mapping import COLUMNAR_INDEX_FILES
from examples.experimental.generative_retriever.reward.relevance_reward import is_doc2k_disabled
from examples.experimental.generative_retriever.utils.paths import (
    absolute_path,
    atomic_stream_copy_file,
)

RESUME_OVERLAY_FILENAME = "gr_doc2k_resume_overlay.parquet"
STAGED_MAPPING_SENTINEL = ".staged_arrow_v2_ok"
KEYWORDS_ONLY_IPC_FILENAME = "keywords_only.arrow"
KEYWORDS_MARKETS_IPC_FILENAME = "keywords_markets.arrow"
KEYWORD_MKT_FLAGS_FILENAME = "kw_mkt_flags.u8.npy"

MKT_FLAG_IN_NA = np.uint8(1)
MKT_FLAG_HAS_ALL = np.uint8(2)
MKT_FLAG_HAS_INTL_SPECIFIC = np.uint8(4)


def build_keyword_market_flags(in_na_arr: np.ndarray, markets_col: pa.ChunkedArray) -> np.ndarray:
    """Pack per-keyword ``(in_na, has_all, has_intl_specific)`` bitflags into ``uint8``."""
    compute: Any = pc
    has_all_expr = compute.or_(
        compute.match_substring(markets_col, "-ALL"),
        compute.or_(
            compute.equal(markets_col, "ALL"),
            compute.or_(
                compute.starts_with(markets_col, "ALL,"),
                compute.or_(
                    compute.ends_with(markets_col, ",ALL"),
                    compute.match_substring(markets_col, ",ALL,"),
                ),
            ),
        ),
    )
    has_all = has_all_expr.to_numpy(zero_copy_only=False)
    non_na_non_empty = compute.and_(
        compute.not_equal(markets_col, ""),
        compute.not_equal(markets_col, "NA"),
    ).to_numpy(zero_copy_only=False)
    has_intl_spec = np.logical_and(~has_all, non_na_non_empty)
    return (
        np.where(in_na_arr, MKT_FLAG_IN_NA, np.uint8(0))
        | np.where(has_all, MKT_FLAG_HAS_ALL, np.uint8(0))
        | np.where(has_intl_spec, MKT_FLAG_HAS_INTL_SPECIFIC, np.uint8(0))
    )


def _write_ipc_atomic(tbl: pa.Table, dst: Path) -> None:
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", dir=dst.parent)
    os.close(tmp_fd)
    tmp_ipc = Path(tmp_name)
    try:
        with pa.OSFile(str(tmp_ipc), "wb") as sink:
            with pa.ipc.new_file(sink, tbl.schema) as writer:
                writer.write_table(tbl)
        tmp_ipc.replace(dst)
    finally:
        tmp_ipc.unlink(missing_ok=True)


def resolve_mapping_origin_dir(mapping_path: str | Path) -> Path:
    resolved = Path(os.path.expandvars(str(mapping_path))).resolve()
    for sentinel_name in (STAGED_MAPPING_SENTINEL, ".staged_arrow_ok"):
        sentinel = resolved / sentinel_name
        if sentinel.is_file():
            origin_text = sentinel.read_text(encoding="utf-8").strip()
            if origin_text:
                origin_path = Path(origin_text).resolve()
                if origin_path.is_dir():
                    return origin_path
    return resolved


def stage_local_mapping_dir(mapping_path: str | Path) -> Path:
    resolved = Path(mapping_path).resolve()
    origin = resolve_mapping_origin_dir(resolved)
    local_root = Path(tempfile.gettempdir())
    target = resolved if resolved.is_relative_to(local_root) else local_root / f"gr_mapping_{resolved.name}"
    sentinel = target / STAGED_MAPPING_SENTINEL
    if not sentinel.is_file():
        with FileLock(f"{target}.lock"):
            if not sentinel.is_file():
                target.mkdir(parents=True, exist_ok=True)
                for fname in COLUMNAR_INDEX_FILES:
                    src = origin / fname
                    if not src.is_file():
                        raise FileNotFoundError(f"Columnar mapping file missing: {src}")
                    dst = target / fname
                    if dst != src and (not dst.is_file() or dst.stat().st_size != src.stat().st_size):
                        atomic_stream_copy_file(src, dst)
                kw_parquet = target / "keywords.parquet"
                ipc_dst = target / KEYWORDS_ONLY_IPC_FILENAME
                if not ipc_dst.is_file():
                    _write_ipc_atomic(pq.read_table(kw_parquet, columns=["keyword"]), ipc_dst)
                mkt_ipc_dst = target / KEYWORDS_MARKETS_IPC_FILENAME
                flags_dst = target / KEYWORD_MKT_FLAGS_FILENAME
                if not mkt_ipc_dst.is_file() or not flags_dst.is_file():
                    mkt_tbl = pq.read_table(kw_parquet, columns=["in_na", "markets"])
                    in_na_arr = mkt_tbl.column("in_na").to_numpy(zero_copy_only=False)
                    flags_arr = build_keyword_market_flags(in_na_arr, mkt_tbl.column("markets"))
                    if not mkt_ipc_dst.is_file():
                        _write_ipc_atomic(mkt_tbl.select(["markets"]), mkt_ipc_dst)
                    tmp_fd, tmp_flag_name = tempfile.mkstemp(prefix=f".{flags_dst.name}.", dir=target)
                    os.close(tmp_fd)
                    tmp_flags = Path(tmp_flag_name)
                    try:
                        with tmp_flags.open("wb") as f_out:
                            np.save(f_out, flags_arr)
                        tmp_flags.replace(flags_dst)
                    finally:
                        tmp_flags.unlink(missing_ok=True)
                sentinel.write_text(str(origin), encoding="utf-8")
    return target


def stage_local_doc2k_state(
    checkpoint_dir: str | Path | None = None,
    *,
    resume: bool = False,
) -> None:
    local_root = Path(tempfile.gettempdir())
    for gpu_idx in range(16):
        (local_root / f"gr_doc2k_local_gpu{gpu_idx}.pkl").unlink(missing_ok=True)
        (local_root / f"gr_doc2k_local_gpu{gpu_idx}.delta.bin").unlink(missing_ok=True)
        (local_root / f"gr_doc2k_global_gpu{gpu_idx}.pkl").unlink(missing_ok=True)
    resume_dst = local_root / RESUME_OVERLAY_FILENAME
    if is_doc2k_disabled() or not resume or checkpoint_dir is None:
        resume_dst.unlink(missing_ok=True)
        return
    ckpt_root = Path(checkpoint_dir)
    tracker = ckpt_root / "latest_checkpointed_iteration.txt"
    raw_tracker = tracker.read_text(encoding="utf-8").strip() if tracker.is_file() else ""
    iteration = int(raw_tracker) if raw_tracker.isdigit() else -1
    if iteration <= 0:
        resume_dst.unlink(missing_ok=True)
        return
    overlay_src = ckpt_root / f"iter_{iteration:07d}" / "mapping" / "overlay.parquet"
    if not overlay_src.is_file():
        resume_dst.unlink(missing_ok=True)
        return
    atomic_stream_copy_file(overlay_src, resume_dst)


def save_static_mapping_snapshot(
    output_dir: str | Path,
    *,
    base_mapping: str | Path,
    stage_dir: str | Path | None = None,
    async_transfer: bool = True,
) -> dict[str, str]:
    target_dir = absolute_path(output_dir)
    resolved_base = resolve_mapping_origin_dir(base_mapping)

    overlay_table = pa.table({
        "docid_u32": pa.array([], type=pa.uint32()),
        "keyword_ids": pa.array([], type=pa.list_(pa.uint32())),
    }).replace_schema_metadata({b"base_mapping": str(resolved_base).encode()})

    def _link_target_for(fname: str) -> str:
        src_f = resolved_base / fname
        try:
            common = os.path.commonpath([str(target_dir), str(src_f)])
        except ValueError:
            return str(src_f)
        if common not in {"", os.sep}:
            return os.path.relpath(src_f, start=target_dir)
        return str(src_f)

    def _populate_dir(local_d: Path) -> None:
        local_d.mkdir(parents=True, exist_ok=True)
        pq.write_table(overlay_table, local_d / "overlay.parquet", compression="zstd")
        for link_name in COLUMNAR_INDEX_FILES:
            src_f = resolved_base / link_name
            dst_f = local_d / link_name
            if not dst_f.exists() and not dst_f.is_symlink() and src_f.is_file():
                dst_f.symlink_to(_link_target_for(link_name))

    if stage_dir is not None:
        _populate_dir(Path(stage_dir))
        return {"output_dir": str(target_dir), "staged_dir": str(stage_dir)}

    tmp_dir = Path(tempfile.mkdtemp(prefix="gr_save_static_map_"))
    _populate_dir(tmp_dir)

    def _sync_worker() -> None:
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            atomic_stream_copy_file(tmp_dir / "overlay.parquet", target_dir / "overlay.parquet")
            for link_name in COLUMNAR_INDEX_FILES:
                src_link = tmp_dir / link_name
                dst_link = target_dir / link_name
                if src_link.is_symlink() and not dst_link.exists() and not dst_link.is_symlink():
                    dst_link.symlink_to(os.readlink(src_link))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if async_transfer:
        threading.Thread(
            target=_sync_worker,
            name=f"gr-static-map-sync-{target_dir.name}",
            daemon=False,
        ).start()
    else:
        _sync_worker()
    return {"output_dir": str(target_dir)}
