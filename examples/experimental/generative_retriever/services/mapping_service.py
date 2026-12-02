"""Resident official doc-ID to keyword-list service for the unified columnar index.

Run:
    python -m examples.experimental.generative_retriever.services.mapping_service \
        --mapping /path/to/slmgrv3_part25_na_intl_20261028_20261029 --port 30488
"""

from __future__ import annotations

import atexit
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import logging
import os
from pathlib import Path
import shutil
import tempfile
import threading
from threading import RLock
import time
from typing import Any

from fastapi import FastAPI
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from examples.experimental.generative_retriever.index.id_text_mapping import (
    PositionalID,
    is_columnar_index_dir,
    pack_docid_u32,
)
from examples.experimental.generative_retriever.reward.relevance_reward import (
    DOC2K_PRUNE_FLOOR,
    DOCID_MAX_KEYWORDS,
    is_doc2k_disabled,
)
from examples.experimental.generative_retriever.services.mapping_http_app import (
    DeltaMappingIdsRequest,
    DeltaMappingRequest,
    DocidKeywordPair,
    DocidKeywordTextPair,
    KeywordResult,
    LookupResponse,
    build_mapping_app,
    run_mapping_cli,
)
from examples.experimental.generative_retriever.services.mapping_staging import (
    KEYWORDS_MARKETS_IPC_FILENAME,
    KEYWORDS_ONLY_IPC_FILENAME,
    KEYWORD_MKT_FLAGS_FILENAME,
    MKT_FLAG_HAS_ALL,
    MKT_FLAG_HAS_INTL_SPECIFIC,
    MKT_FLAG_IN_NA,
    RESUME_OVERLAY_FILENAME,
    build_keyword_market_flags,
)
from examples.experimental.generative_retriever.utils.paths import (
    absolute_path,
    atomic_stream_copy_file,
    symlink_target,
)

logger = logging.getLogger(__name__)
MAPPING_SERVICE_API_VERSION = 3
_SERVICE_API_VERSION = MAPPING_SERVICE_API_VERSION
_NA_LOCALE_ALIASES = frozenset({"NA", "EN-US", "EN-CA", "ES-US", "FR-CA"})
_NA_OR_ALL_MASK = np.uint8(int(MKT_FLAG_IN_NA) | int(MKT_FLAG_HAS_ALL))


def _has_exact_csv_token(raw: bytes | memoryview, needle: bytes) -> bool:
    raw_bytes = bytes(raw) if isinstance(raw, memoryview) else raw
    n = len(needle)
    raw_len = len(raw_bytes)
    if raw_len < n:
        return False
    if raw_bytes == needle:
        return True
    pos = raw_bytes.find(needle)
    while pos != -1:
        left_ok = pos == 0 or raw_bytes[pos - 1] == 44
        right_ok = pos + n == raw_len or raw_bytes[pos + n] == 44
        if left_ok and right_ok:
            return True
        pos = raw_bytes.find(needle, pos + 1)
    return False


class ResidentMapping:
    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        if not is_columnar_index_dir(path):
            raise ValueError(f"Mapping path must be a columnar index directory: {path}")
        self.path = path
        self.read_only = read_only
        self.version = (
            symlink_target(path / "keywords.parquet").parent.name
            if path.name == "mapping" and (path / "keywords.parquet").is_symlink()
            else path.name
        )
        self._lock = RLock()
        self._owner: str | None = None
        self._active_requests = 0
        self._overlay_kw_ids: dict[int, tuple[int, ...]] = {}
        self._docid_kw_cache: dict[int, list[str]] = {}
        self._text_to_kid: dict[str, int] = {}
        self._decoded_kws: dict[int, str] = {}
        self._kw_array: Any = None
        self._mmap_refs: list[Any] = []
        self._mkt_flags: np.ndarray = np.empty(0, dtype=np.uint8)
        self._mkt_chunk_ends: np.ndarray = np.empty(0, dtype=np.int64)
        self._mkt_chunk_bufs: list[tuple[np.ndarray, memoryview]] = []
        self._unique_docids_u32: np.ndarray = np.empty(0, dtype=np.uint32)
        self._csr_offsets: np.ndarray = np.empty(0, dtype=np.int64)
        self._csr_kw_ids: np.ndarray = np.empty(0, dtype=np.uint32)
        self._kw_degree: np.ndarray = np.empty(0, dtype=np.int32)
        self._async_save_lock = threading.Lock()
        self._async_save_thread: threading.Thread | None = None
        atexit.register(self.flush_async_saves)
        self._load_columnar(path)

    def _bind_markets_column(self, mkt_col: pa.ChunkedArray) -> None:
        self._mmap_refs.append(mkt_col)
        lengths = [len(chunk) for chunk in mkt_col.chunks]
        self._mkt_chunk_ends = np.cumsum(lengths, dtype=np.int64) if lengths else np.empty(0, dtype=np.int64)
        self._mkt_chunk_bufs = [
            (
                np.frombuffer(chunk.buffers()[1], dtype=np.int64, offset=chunk.offset * 8, count=len(chunk) + 1),
                memoryview(chunk.buffers()[2]),
            )
            for chunk in mkt_col.chunks
        ]

    def _raw_markets_slice(self, kw_id: int) -> memoryview:
        c_idx = int(np.searchsorted(self._mkt_chunk_ends, kw_id, side="right"))
        local_k = kw_id if c_idx == 0 else kw_id - int(self._mkt_chunk_ends[c_idx - 1])
        offs, mv = self._mkt_chunk_bufs[c_idx]
        return mv[int(offs[local_k]) : int(offs[local_k + 1])]

    def _load_columnar(self, directory: Path) -> None:
        logger.info("Loading columnar index into memory: %s", directory)
        kw_path = directory / "keywords.parquet"
        pairs_path = directory / "docid_keywords.parquet"
        ipc_path = directory / KEYWORDS_ONLY_IPC_FILENAME
        mkt_ipc_path = directory / KEYWORDS_MARKETS_IPC_FILENAME
        flags_path = directory / KEYWORD_MKT_FLAGS_FILENAME

        if ipc_path.is_file() and mkt_ipc_path.is_file() and flags_path.is_file():
            kw_mmap = pa.memory_map(str(ipc_path), "r")
            mkt_mmap = pa.memory_map(str(mkt_ipc_path), "r")
            self._mmap_refs.extend((kw_mmap, mkt_mmap))
            kw_col = pa.ipc.open_file(kw_mmap).read_all().column("keyword")
            self._kw_array = kw_col if self.read_only else kw_col.combine_chunks()
            n_kw = len(self._kw_array)
            self._mkt_flags = np.load(flags_path, mmap_mode="r")
            mkt_col = pa.ipc.open_file(mkt_mmap).read_all().column("markets")
            if len(self._mkt_flags) != n_kw or len(mkt_col) != n_kw:
                raise ValueError(f"Staged market metadata row count mismatch in {directory}")
            self._bind_markets_column(mkt_col)
        else:
            cols = ["keyword", "in_na", "markets"] if self.read_only else ["keyword_id", "keyword", "in_na", "markets"]
            kw_table = pq.read_table(kw_path, columns=cols, memory_map=True)
            kw_col = kw_table.column("keyword")
            self._kw_array = kw_col if self.read_only else kw_col.combine_chunks()
            n_kw = len(self._kw_array)
            if not self.read_only and n_kw > 0:
                kid_col = kw_table.column("keyword_id")
                if int(kid_col[0].as_py()) != 0 or int(kid_col[n_kw - 1].as_py()) != n_kw - 1:
                    raise ValueError("keywords.parquet keyword_id column must be contiguous 0..N-1")
            in_na_arr = kw_table.column("in_na").to_numpy(zero_copy_only=False)
            mkt_col = kw_table.column("markets")
            self._mkt_flags = build_keyword_market_flags(in_na_arr, mkt_col)
            self._bind_markets_column(mkt_col)

        u_path = directory / "docid_unique.u32.npy"
        off_path = directory / "docid_offsets.i64.npy"
        kid_path = directory / "docid_kw_ids.u32.npy"
        self._unique_docids_u32 = np.load(u_path, mmap_mode="r")
        self._csr_offsets = np.load(off_path, mmap_mode="r")
        self._csr_kw_ids = np.load(kid_path, mmap_mode="r")

        self.rows = int(len(self._csr_kw_ids))
        self._kw_degree = np.bincount(self._csr_kw_ids, minlength=n_kw).astype(np.int32)
        self.byte_count = int(kw_path.stat().st_size + pairs_path.stat().st_size)
        local_overlay = directory / "overlay.parquet"
        staged_resume_overlay = Path(tempfile.gettempdir()) / RESUME_OVERLAY_FILENAME
        doc2k_disabled = is_doc2k_disabled()
        if local_overlay.is_file() and not (self.read_only and doc2k_disabled):
            self.load_overlay_file(local_overlay)
        elif staged_resume_overlay.is_file() and not doc2k_disabled:
            self.load_overlay_file(staged_resume_overlay)
        logger.info(
            "Columnar mapping ready: %d IDs, %d keywords, %d pairs (overlay=%d)",
            len(self._unique_docids_u32),
            n_kw,
            self.rows,
            len(self._overlay_kw_ids),
        )


    @property
    def id_count(self) -> int:
        with self._lock:
            return int(len(self._unique_docids_u32))

    def _market_allows(self, kw_id: int, target_market_upper: str) -> bool:
        flag = int(self._mkt_flags[kw_id])
        if flag & int(MKT_FLAG_HAS_ALL):
            return True
        if target_market_upper in _NA_LOCALE_ALIASES and (flag & int(MKT_FLAG_IN_NA)):
            return True
        if not (flag & int(MKT_FLAG_HAS_INTL_SPECIFIC)):
            return False
        return _has_exact_csv_token(self._raw_markets_slice(kw_id), target_market_upper.encode("ascii"))

    def filter_kids_by_market(self, kids_i64: np.ndarray, target_market: str) -> np.ndarray:
        """Return a boolean mask over ``kids_i64`` indicating which keyword IDs match ``target_market``."""
        n = int(kids_i64.shape[0])
        if n == 0:
            return np.empty(0, dtype=np.bool_)
        target_upper = target_market.strip().upper()
        if not target_upper:
            raise ValueError("target_market must be non-empty when filtering keywords by market")
        uniq_kids, inv = np.unique(kids_i64, return_inverse=True)
        flags = self._mkt_flags[uniq_kids]
        if target_upper in _NA_LOCALE_ALIASES:
            uniq_ok = (flags & _NA_OR_ALL_MASK) != 0
            if target_upper != "NA":
                check_pos = np.flatnonzero((~uniq_ok) & ((flags & MKT_FLAG_HAS_INTL_SPECIFIC) != 0))
            else:
                check_pos = np.empty(0, dtype=np.int64)
        else:
            uniq_ok = (flags & MKT_FLAG_HAS_ALL) != 0
            check_pos = np.flatnonzero((~uniq_ok) & ((flags & MKT_FLAG_HAS_INTL_SPECIFIC) != 0))

        if check_pos.size > 0:
            needle = target_upper.encode("ascii")
            for pos in check_pos.tolist():
                if _has_exact_csv_token(self._raw_markets_slice(int(uniq_kids[pos])), needle):
                    uniq_ok[pos] = True
        return uniq_ok[inv]

    def _base_kw_ids_one(self, target_u32: int) -> tuple[int, ...] | None:
        idx = int(np.searchsorted(self._unique_docids_u32, np.uint32(target_u32)))
        n_unique = len(self._unique_docids_u32)
        if idx >= n_unique or int(self._unique_docids_u32[idx]) != int(target_u32):
            return None
        start = int(self._csr_offsets[idx])
        end = int(self._csr_offsets[idx + 1])
        return tuple(int(k) for k in self._csr_kw_ids[start:end])

    def _decode_kid(self, kid: int) -> str:
        cached = self._decoded_kws.get(kid)
        if cached is not None:
            return cached
        raw_bytes: bytes = self._kw_array[kid].as_py()
        text = raw_bytes.decode("utf-8")
        self._decoded_kws[kid] = text
        if not self.read_only:
            self._text_to_kid[text] = kid
        return text

    @contextmanager
    def access(self, owner: str | None) -> Iterator[None]:
        with self._lock:
            if owner != self._owner:
                raise ValueError("Mapping service is owned by another run")
            self._active_requests += 1
        try:
            yield
        finally:
            with self._lock:
                self._active_requests -= 1

    def replace_overlay(self, overlay: dict[int, tuple[int, ...]]) -> None:
        has_deg = len(self._kw_degree) > 0
        if has_deg:
            for docid in self._overlay_kw_ids.keys() | overlay.keys():
                base = self._base_kw_ids_one(docid) or ()
                previous = set(self._overlay_kw_ids.get(docid, base))
                current = set(overlay.get(docid, base))
                for kid in previous - current:
                    self._kw_degree[kid] -= 1
                for kid in current - previous:
                    self._kw_degree[kid] += 1
        self._overlay_kw_ids = overlay
        self._docid_kw_cache.clear()

    def load_overlay_file(self, overlay_path: str | Path) -> int:
        ov_file = Path(overlay_path)
        if not ov_file.is_file():
            raise FileNotFoundError(f"Mapping overlay file does not exist: {ov_file}")
        tbl = pq.read_table(ov_file, columns=["docid_u32", "keyword_ids"])
        u32_list = tbl.column("docid_u32").to_pylist()
        kids_list = tbl.column("keyword_ids").to_pylist()
        overlay = {
            int(u32): tuple(dict.fromkeys(int(k) for k in kids))
            for u32, kids in zip(u32_list, kids_list, strict=True)
            if kids
        }
        with self._lock:
            self.replace_overlay(overlay)
        return len(overlay)

    def claim(self, owner: str, checkpoint: str | None) -> None:
        overlay: dict[int, tuple[int, ...]] = {}
        if checkpoint is not None:
            table = pq.read_table(Path(checkpoint) / "overlay.parquet")
            metadata = table.schema.metadata or {}
            if metadata.get(b"base_mapping") != str(self.path).encode():
                raise ValueError("Checkpoint belongs to a different base mapping")
            overlay = {
                int(docid): tuple(dict.fromkeys(int(k) for k in kids))
                for docid, kids in zip(
                    table.column("docid_u32").to_pylist(),
                    table.column("keyword_ids").to_pylist(),
                    strict=True,
                )
                if kids
            }
        with self._lock:
            if not owner or self._owner is not None or self._active_requests:
                raise ValueError("Mapping service is already in use")
            self.replace_overlay(overlay)
            self._owner = owner

    def release(self, owner: str) -> None:
        with self._lock:
            if self._owner != owner or self._active_requests:
                raise ValueError("Mapping service is still in use or owned by another run")
            self._owner = None

    def resolve_keywords(self, keywords: list[str]) -> list[int]:
        with self._lock:
            return [self._text_to_kid[keyword] for keyword in keywords]

    def lookup(
        self,
        docids: list[PositionalID],
        *,
        market: str | None = None,
        use_initial: bool = False,
    ) -> LookupResponse:
        target_mkt = market.strip().upper() if market else None
        packed_targets = np.asarray([pack_docid_u32(d) for d in docids], dtype=np.uint32)
        with self._lock:
            positions = np.searchsorted(self._unique_docids_u32, packed_targets)
            n_unique = len(self._unique_docids_u32)
            overlay_map = None if use_initial else self._overlay_kw_ids
            cache = self._docid_kw_cache
            results: list[KeywordResult] = []
            for docid, target_u32, pos in zip(docids, packed_targets.tolist(), positions.tolist(), strict=True):
                u32_int = int(target_u32)
                overlay_kids = None if overlay_map is None else overlay_map.get(u32_int)
                if target_mkt is None and overlay_kids is not None:
                    cached = cache.get(u32_int)
                    if cached is None:
                        cached = [self._decode_kid(int(k)) for k in dict.fromkeys(overlay_kids)]
                        cache[u32_int] = cached
                    results.append(KeywordResult(docid=docid, keywords=list(cached), status="ok"))
                    continue
                if target_mkt is None and (not use_initial or u32_int not in self._overlay_kw_ids):
                    cached = cache.get(u32_int)
                    if cached is not None:
                        results.append(KeywordResult(docid=docid, keywords=list(cached), status="ok"))
                        continue

                if overlay_kids is not None:
                    dedup_kids = dict.fromkeys(int(k) for k in overlay_kids)
                else:
                    idx = int(pos)
                    if idx >= n_unique or int(self._unique_docids_u32[idx]) != u32_int:
                        logger.warning("Columnar mapping ID not found: %s", docid)
                        results.append(KeywordResult(docid=docid, keywords=[], status="not_found"))
                        continue
                    start = int(self._csr_offsets[idx])
                    end = int(self._csr_offsets[idx + 1])
                    dedup_kids = dict.fromkeys(int(x) for x in self._csr_kw_ids[start:end])

                if target_mkt is None:
                    texts = [self._decode_kid(kid) for kid in dedup_kids]
                    if not use_initial or u32_int not in self._overlay_kw_ids:
                        cache[u32_int] = texts
                    results.append(KeywordResult(docid=docid, keywords=list(texts), status="ok"))
                else:
                    texts = [
                        self._decode_kid(kid)
                        for kid in dedup_kids
                        if self._market_allows(kid, target_mkt)
                    ]
                    results.append(KeywordResult(docid=docid, keywords=texts, status="ok"))
            return LookupResponse(mapping_version=self.version, results=results)

    def lookup_u32(
        self,
        packed_u32: np.ndarray,
        *,
        use_initial: bool = False,
    ) -> dict[int, list[str]]:
        """Fast vectorized lookup from packed uint32 docids to deduplicated keyword lists."""
        u32_list: list[int] = packed_u32.tolist()
        out: dict[int, list[str]] = {}
        overlay_map = self._overlay_kw_ids
        cache = self._docid_kw_cache
        missing_u32: list[int] = []
        for u32_int in u32_list:
            if not use_initial and u32_int in overlay_map:
                cached = cache.get(u32_int)
                if cached is not None:
                    out[u32_int] = cached
                else:
                    kws = [self._decode_kid(int(k)) for k in dict.fromkeys(overlay_map[u32_int])]
                    cache[u32_int] = kws
                    out[u32_int] = kws
            elif not use_initial or u32_int not in overlay_map:
                cached = cache.get(u32_int)
                if cached is not None:
                    out[u32_int] = cached
                else:
                    missing_u32.append(u32_int)
            else:
                missing_u32.append(u32_int)
        if missing_u32:
            missing_arr = np.asarray(missing_u32, dtype=np.uint32)
            positions = np.searchsorted(self._unique_docids_u32, missing_arr)
            n_unique = len(self._unique_docids_u32)
            for u32_int, pos in zip(missing_u32, positions.tolist(), strict=True):
                idx = int(pos)
                if idx >= n_unique or int(self._unique_docids_u32[idx]) != u32_int:
                    raise LookupError(f"Official mapping packed u32 ID not found: {u32_int}")
                start = int(self._csr_offsets[idx])
                end = int(self._csr_offsets[idx + 1])
                kws = [self._decode_kid(int(k)) for k in dict.fromkeys(int(x) for x in self._csr_kw_ids[start:end])]
                if not use_initial or u32_int not in overlay_map:
                    cache[u32_int] = kws
                out[u32_int] = kws
        return out

    def lookup_u32_with_kids(
        self,
        packed_u32: np.ndarray,
    ) -> tuple[dict[int, list[str]], dict[int, tuple[int, ...]]]:
        u32_list: list[int] = packed_u32.tolist()
        out_kws: dict[int, list[str]] = {}
        out_kids: dict[int, tuple[int, ...]] = {}
        overlay_map = self._overlay_kw_ids
        cache = self._docid_kw_cache
        missing_u32: list[int] = []
        for u32_int in u32_list:
            ov = overlay_map.get(u32_int)
            if ov is not None:
                dedup_ov = tuple(dict.fromkeys(int(k) for k in ov))
                out_kids[u32_int] = dedup_ov
                cached = cache.get(u32_int)
                if cached is not None and len(cached) == len(dedup_ov):
                    out_kws[u32_int] = cached
                else:
                    kws = [self._decode_kid(k) for k in dedup_ov]
                    cache[u32_int] = kws
                    out_kws[u32_int] = kws
            else:
                missing_u32.append(u32_int)
        if missing_u32:
            missing_arr = np.asarray(missing_u32, dtype=np.uint32)
            positions = np.searchsorted(self._unique_docids_u32, missing_arr)
            n_unique = len(self._unique_docids_u32)
            for u32_int, pos in zip(missing_u32, positions.tolist(), strict=True):
                idx = int(pos)
                if idx >= n_unique or int(self._unique_docids_u32[idx]) != u32_int:
                    raise LookupError(f"Official mapping packed u32 ID not found: {u32_int}")
                start = int(self._csr_offsets[idx])
                end = int(self._csr_offsets[idx + 1])
                raw_kids = tuple(dict.fromkeys(int(k) for k in self._csr_kw_ids[start:end]))
                out_kids[u32_int] = raw_kids
                cached = cache.get(u32_int)
                if cached is not None and len(cached) == len(raw_kids):
                    out_kws[u32_int] = cached
                else:
                    kws = [self._decode_kid(k) for k in raw_kids]
                    cache[u32_int] = kws
                    out_kws[u32_int] = kws
        return out_kws, out_kids

    @property
    def keyword_degrees(self) -> np.ndarray:
        return self._kw_degree

    @property
    def num_keywords(self) -> int:
        return int(len(self._kw_degree))

    def decode_kids(self, kids: Sequence[int]) -> list[str]:
        """Decode a sequence of integer keyword IDs into UTF-8 strings."""
        return [self._decode_kid(int(k)) for k in kids]

    def get_docid_kids(self, u32: int, *, use_initial: bool = False) -> tuple[int, ...]:
        """Return deduplicated keyword IDs for one packed uint32 docID."""
        if not use_initial:
            ov = self._overlay_kw_ids.get(u32)
            if ov is not None:
                return tuple(dict.fromkeys(int(k) for k in ov))
        base = self._base_kw_ids_one(u32)
        if base is None:
            return ()
        return tuple(dict.fromkeys(int(k) for k in base))

    def lookup_u32_kids_only(
        self,
        packed_u32: np.ndarray,
        *,
        use_initial: bool = False,
    ) -> dict[int, tuple[int, ...]]:
        out_kids: dict[int, tuple[int, ...]] = {}
        missing_u32: list[int] = []
        for u32_int in packed_u32.tolist():
            if not use_initial:
                ov = self._overlay_kw_ids.get(u32_int)
                if ov is not None:
                    out_kids[u32_int] = tuple(dict.fromkeys(int(k) for k in ov))
                    continue
            missing_u32.append(u32_int)
        if missing_u32:
            missing_arr = np.asarray(missing_u32, dtype=np.uint32)
            positions = np.searchsorted(self._unique_docids_u32, missing_arr)
            n_unique = len(self._unique_docids_u32)
            for u32_int, pos in zip(missing_u32, positions.tolist(), strict=True):
                idx = int(pos)
                if idx >= n_unique or int(self._unique_docids_u32[idx]) != u32_int:
                    raise LookupError(f"Official mapping packed u32 ID not found: {u32_int}")
                start = int(self._csr_offsets[idx])
                end = int(self._csr_offsets[idx + 1])
                out_kids[u32_int] = tuple(dict.fromkeys(int(k) for k in self._csr_kw_ids[start:end]))
        return out_kids

    @staticmethod
    def _gather_csr_segments(
        values: np.ndarray,
        starts: np.ndarray,
        lens: np.ndarray,
        out_offsets: np.ndarray,
    ) -> np.ndarray:
        total = int(out_offsets[-1])
        if total == 0:
            return np.empty(0, dtype=np.int64)
        non_empty = lens > 0
        ne_starts = starts[non_empty]
        ne_lens = lens[non_empty]
        ne_offs = out_offsets[:-1][non_empty]
        gather_idx = np.ones(total, dtype=np.int64)
        gather_idx[ne_offs[0]] = ne_starts[0]
        if len(ne_offs) > 1:
            gather_idx[ne_offs[1:]] = ne_starts[1:] - (ne_starts[:-1] + ne_lens[:-1] - 1)
        np.cumsum(gather_idx, out=gather_idx)
        return values[gather_idx].astype(np.int64, copy=False)

    def lookup_flat_kids_csr(
        self,
        u32_1d: np.ndarray,
        *,
        use_initial: bool = False,
        group_markets: Sequence[str] | None = None,
        group_size: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized CSR lookup returning ``(lens_i32, edge_row_i64, flat_kids_i64)``."""
        n_rows = int(u32_1d.shape[0])
        if n_rows == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        if group_markets is not None:
            if group_size <= 0 or len(group_markets) * group_size != n_rows:
                raise ValueError(
                    f"group_markets length {len(group_markets)} * group_size {group_size} != {n_rows}"
                )
        uniq_u32, inv = np.unique(u32_1d.astype(np.uint32, copy=False), return_inverse=True)
        n_uniq = int(uniq_u32.shape[0])
        pos = np.searchsorted(self._unique_docids_u32, uniq_u32)
        n_official = len(self._unique_docids_u32)
        if bool(np.any(pos >= n_official)) or not bool(np.array_equal(self._unique_docids_u32[pos], uniq_u32)):
            bad_mask = (pos >= n_official) | (self._unique_docids_u32[np.minimum(pos, n_official - 1)] != uniq_u32)
            bad_idx = int(np.flatnonzero(bad_mask)[0])
            raise LookupError(f"Official mapping packed u32 ID not found: {int(uniq_u32[bad_idx])}")

        starts = self._csr_offsets[pos].astype(np.int64, copy=False)
        u_lens = (self._csr_offsets[pos + 1].astype(np.int64, copy=False) - starts).astype(np.int32)
        u_offs = np.empty(n_uniq + 1, dtype=np.int64)
        u_offs[0] = 0
        np.cumsum(u_lens, out=u_offs[1:])
        u_kids = self._gather_csr_segments(self._csr_kw_ids, starts, u_lens, u_offs)

        if not use_initial and self._overlay_kw_ids:
            ov_hits = [
                (ui, ov_tup)
                for ui, u_val in enumerate(uniq_u32.tolist())
                if (ov_tup := self._overlay_kw_ids.get(int(u_val))) is not None
            ]
            if ov_hits:
                chunks: list[np.ndarray] = []
                new_lens = u_lens.copy()
                prev_ui = 0
                for ui, ov_tup in ov_hits:
                    if ui > prev_ui:
                        chunks.append(u_kids[u_offs[prev_ui] : u_offs[ui]])
                    chunks.append(np.asarray(ov_tup, dtype=np.int64))
                    new_lens[ui] = len(ov_tup)
                    prev_ui = ui + 1
                if prev_ui < n_uniq:
                    chunks.append(u_kids[u_offs[prev_ui] : u_offs[n_uniq]])
                u_kids = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
                u_lens = new_lens
                u_offs[0] = 0
                np.cumsum(u_lens, out=u_offs[1:])

        row_starts = u_offs[inv]
        row_lens = u_lens[inv]
        r_offs = np.empty(n_rows + 1, dtype=np.int64)
        r_offs[0] = 0
        np.cumsum(row_lens, out=r_offs[1:])
        flat_kids = self._gather_csr_segments(u_kids, row_starts, row_lens, r_offs)
        edge_row = np.repeat(np.arange(n_rows, dtype=np.int64), row_lens) if len(flat_kids) > 0 else np.empty(0, dtype=np.int64)

        if group_markets is not None and len(flat_kids) > 0:
            edge_grp = edge_row // group_size
            norm_mkts = [m.strip().upper() for m in group_markets]
            if any(not m for m in norm_mkts):
                raise ValueError("All group_markets entries must be non-empty when market filtering is enabled")
            by_mkt: dict[str, list[int]] = {}
            for g_idx, mkt in enumerate(norm_mkts):
                by_mkt.setdefault(mkt, []).append(g_idx)
            if len(by_mkt) == 1:
                only_mkt = next(iter(by_mkt))
                keep_mask = self.filter_kids_by_market(flat_kids, only_mkt)
            else:
                keep_mask = np.zeros(len(flat_kids), dtype=np.bool_)
                for mkt, g_indices in by_mkt.items():
                    in_grp = np.isin(edge_grp, np.asarray(g_indices, dtype=np.int64))
                    sub_pos = np.flatnonzero(in_grp)
                    if sub_pos.size > 0:
                        keep_mask[sub_pos] = self.filter_kids_by_market(flat_kids[sub_pos], mkt)
            flat_kids = flat_kids[keep_mask]
            edge_row = edge_row[keep_mask]
            row_lens = np.bincount(edge_row, minlength=n_rows).astype(np.int32)

        return row_lens, edge_row, flat_kids

    def resolve_kid_in_docid(self, u32: int, keyword: str) -> int | None:
        kids = self._overlay_kw_ids.get(u32)
        if kids is None:
            kids = self._base_kw_ids_one(u32)
            if not kids:
                return None
        for raw_kid in kids:
            kid = int(raw_kid)
            if self._decode_kid(kid) == keyword:
                return kid
        return None

    def apply_u32_kid_delta(
        self,
        additions: dict[int, list[int]],
        removals: dict[int, set[int]],
        *,
        k_max: int = DOCID_MAX_KEYWORDS,
    ) -> dict[str, int]:
        updated_u32: set[int] = set()
        added_edges = 0
        removed_edges = 0
        has_deg = len(self._kw_degree) > 0
        for u32, rem_kids in list(removals.items()):
            if not rem_kids:
                removals.pop(u32, None)
                continue
            current_kids = self._overlay_kw_ids.get(u32)
            if current_kids is None:
                current_kids = self._base_kw_ids_one(u32)
                if not current_kids:
                    removals.pop(u32, None)
                    continue
            if len(current_kids) <= DOC2K_PRUNE_FLOOR:
                removals.pop(u32, None)
                continue
            max_rem = max(0, len(current_kids) - DOC2K_PRUNE_FLOOR)
            candidates = [
                int(kid)
                for kid in current_kids
                if kid in rem_kids and (not has_deg or int(self._kw_degree[kid]) > 1)
            ]
            if len(candidates) > max_rem:
                seed = (int(u32) ^ (len(current_kids) << 16)) & 0xFFFFFFFF
                order = np.random.default_rng(seed).permutation(len(candidates)).tolist()
                ordered_candidates = [candidates[idx] for idx in order]
            else:
                ordered_candidates = candidates
            chosen_rem: set[int] = set()
            for kid in ordered_candidates:
                if len(chosen_rem) >= max_rem:
                    break
                if not has_deg or int(self._kw_degree[kid]) > 1:
                    chosen_rem.add(kid)
                    if has_deg:
                        self._kw_degree[kid] -= 1
            if chosen_rem:
                removals[u32] = chosen_rem
                filtered_list = [kid for kid in current_kids if kid not in chosen_rem]
                removed_edges += len(current_kids) - len(filtered_list)
                self._overlay_kw_ids[u32] = tuple(filtered_list)
                updated_u32.add(u32)
            else:
                removals.pop(u32, None)
        for u32, add_kids in additions.items():
            if not add_kids:
                continue
            current_kids = self._overlay_kw_ids.get(u32)
            if current_kids is None:
                current_kids = self._base_kw_ids_one(u32)
                if not current_kids:
                    continue
            kid_list = list(current_kids)
            existing_kids = set(kid_list)
            changed = False
            for kid in add_kids:
                if len(kid_list) >= k_max:
                    break
                if kid not in existing_kids:
                    kid_list.append(kid)
                    existing_kids.add(kid)
                    if has_deg:
                        self._kw_degree[kid] += 1
                    added_edges += 1
                    changed = True
            if changed:
                self._overlay_kw_ids[u32] = tuple(kid_list)
                updated_u32.add(u32)
        for u32 in updated_u32:
            self._docid_kw_cache.pop(u32, None)
        return {
            "updated_docids": len(updated_u32),
            "added_edges": added_edges,
            "removed_edges": removed_edges,
            "overlay_docids": len(self._overlay_kw_ids),
        }

    def apply_delta(self, request: DeltaMappingRequest) -> dict[str, int]:
        def ids(entries: list[DocidKeywordTextPair]) -> list[DocidKeywordPair]:
            with self._lock:
                result = []
                for entry in entries:
                    kids = [self._text_to_kid[kw] for kw in entry.keywords if kw in self._text_to_kid]
                    if kids:
                        result.append(DocidKeywordPair(docid=entry.docid, keyword_ids=kids))
                return result

        return self.apply_id_delta(DeltaMappingIdsRequest(
            additions=ids(request.additions), removals=ids(request.removals), k_max=request.k_max,
        ))

    def apply_id_delta(self, request: DeltaMappingIdsRequest) -> dict[str, int]:
        if request.k_max < 1:
            raise ValueError("k_max must be at least 1")
        with self._lock:
            updated_u32: set[int] = set()
            added_edges = 0
            removed_edges = 0
            for item in request.removals:
                u32 = pack_docid_u32(item.docid)
                current_kids = self._overlay_kw_ids.get(u32)
                if current_kids is None:
                    current_kids = self._base_kw_ids_one(u32)
                    if not current_kids:
                        continue
                remove_kids = set(item.keyword_ids)
                if not remove_kids or len(current_kids) <= DOC2K_PRUNE_FLOOR:
                    continue
                filtered_list: list[int] = []
                has_deg = len(self._kw_degree) > 0
                for idx_k, kid in enumerate(current_kids):
                    remaining_slots = len(current_kids) - idx_k
                    can_remove = (len(filtered_list) + remaining_slots) > DOC2K_PRUNE_FLOOR
                    if (
                        can_remove
                        and kid in remove_kids
                        and (not has_deg or int(self._kw_degree[kid]) > 1)
                    ):
                        if has_deg:
                            self._kw_degree[kid] -= 1
                        removed_edges += 1
                    else:
                        filtered_list.append(kid)
                if len(filtered_list) < len(current_kids):
                    self._overlay_kw_ids[u32] = tuple(filtered_list)
                    updated_u32.add(u32)
            for item in request.additions:
                u32 = pack_docid_u32(item.docid)
                current_kids = self._overlay_kw_ids.get(u32)
                if current_kids is None:
                    current_kids = self._base_kw_ids_one(u32)
                    if not current_kids:
                        continue
                kid_list = list(current_kids)
                existing_kids = set(kid_list)
                changed = False
                for kid in item.keyword_ids:
                    if len(kid_list) >= request.k_max:
                        break
                    if kid not in existing_kids:
                        kid_list.append(kid)
                        existing_kids.add(kid)
                        if len(self._kw_degree) > 0:
                            self._kw_degree[kid] += 1
                        added_edges += 1
                        changed = True
                if changed:
                    self._overlay_kw_ids[u32] = tuple(kid_list)
                    updated_u32.add(u32)
            for u32 in updated_u32:
                self._docid_kw_cache.pop(u32, None)
            return {
                "updated_docids": len(updated_u32),
                "added_edges": added_edges,
                "removed_edges": removed_edges,
                "overlay_docids": len(self._overlay_kw_ids),
            }

    def update_docid_mappings(
        self,
        entries: list[DocidKeywordPair],
        *,
        replace_all: bool = False,
    ) -> dict[str, int]:
        with self._lock:
            max_kw_id = len(self._kw_array)
            overlay = {} if replace_all else dict(self._overlay_kw_ids)
            for entry in entries:
                u32 = pack_docid_u32(entry.docid)
                dedup_kids: list[int] = []
                seen: set[int] = set()
                for kid in entry.keyword_ids:
                    if not 0 <= kid < max_kw_id:
                        raise ValueError(f"keyword_id {kid} out of range [0, {max_kw_id})")
                    if kid not in seen:
                        dedup_kids.append(int(kid))
                        seen.add(int(kid))
                overlay[u32] = tuple(dedup_kids)
            self.replace_overlay(overlay)
            return {
                "id_count": int(len(self._unique_docids_u32)),
                "overlay_docids": len(self._overlay_kw_ids),
            }

    def flush_async_saves(self) -> None:
        with self._async_save_lock:
            thread = self._async_save_thread
            self._async_save_thread = None
        if thread is not None and thread.is_alive():
            thread.join()

    def save_docid_mappings(
        self,
        output_dir: str | Path,
        *,
        stage_dir: str | Path | None = None,
        async_transfer: bool = True,
    ) -> dict[str, Any]:
        self.flush_async_saves()
        with self._lock:
            overlay_snapshot = dict(self._overlay_kw_ids)
        target_dir = absolute_path(output_dir)
        raw_base = os.environ.get("GR_ID_MAPPING")
        base_dir = Path(raw_base).resolve() if raw_base and Path(raw_base).is_dir() else self.path
        unique_docids = self._unique_docids_u32
        n_unique = len(unique_docids)
        counts = np.diff(self._csr_offsets).copy()
        if overlay_snapshot:
            sorted_ov = sorted(overlay_snapshot.items())
            ov_u32 = np.asarray([u for u, _ in sorted_ov], dtype=np.uint32)
            ov_pos = np.searchsorted(unique_docids, ov_u32)
            valid_items: list[tuple[int, np.ndarray]] = []
            for (u32, kids), pos in zip(sorted_ov, ov_pos.tolist(), strict=True):
                idx_pos = int(pos)
                if idx_pos < n_unique and int(unique_docids[idx_pos]) == int(u32):
                    dedup_k = np.asarray(list(dict.fromkeys(int(k) for k in kids)), dtype=np.uint32)
                    counts[idx_pos] = len(dedup_k)
                    valid_items.append((idx_pos, dedup_k))
            csr_offsets = np.empty(n_unique + 1, dtype=np.int64)
            csr_offsets[0] = 0
            np.cumsum(counts, out=csr_offsets[1:])
            total_rows = int(csr_offsets[-1])
            csr_kw_ids = np.empty(total_rows, dtype=np.uint32)
            prev_idx = 0
            for idx_pos, dedup_k in valid_items:
                if idx_pos > prev_idx:
                    old_s = int(self._csr_offsets[prev_idx])
                    old_e = int(self._csr_offsets[idx_pos])
                    new_s = int(csr_offsets[prev_idx])
                    csr_kw_ids[new_s : new_s + (old_e - old_s)] = self._csr_kw_ids[old_s:old_e]
                new_s = int(csr_offsets[idx_pos])
                csr_kw_ids[new_s : new_s + len(dedup_k)] = dedup_k
                prev_idx = idx_pos + 1
            if prev_idx < n_unique:
                old_s = int(self._csr_offsets[prev_idx])
                old_e = int(self._csr_offsets[n_unique])
                new_s = int(csr_offsets[prev_idx])
                csr_kw_ids[new_s : new_s + (old_e - old_s)] = self._csr_kw_ids[old_s:old_e]
        else:
            csr_offsets = self._csr_offsets
            csr_kw_ids = self._csr_kw_ids

        overlay_table = pa.table({
            "docid_u32": pa.array(list(overlay_snapshot), type=pa.uint32()),
            "keyword_ids": pa.array(list(overlay_snapshot.values()), type=pa.list_(pa.uint32())),
        }).replace_schema_metadata({b"base_mapping": str(base_dir).encode()})

        def _populate_local_dir(local_d: Path) -> None:
            local_d.mkdir(parents=True, exist_ok=True)
            np.save(local_d / "docid_offsets.i64.npy", csr_offsets)
            np.save(local_d / "docid_kw_ids.u32.npy", csr_kw_ids)
            pq.write_table(overlay_table, local_d / "overlay.parquet", compression="zstd")
            for link_name in ("keywords.parquet", "docid_keywords.parquet", "docid_unique.u32.npy"):
                src_f = base_dir / link_name
                if not src_f.is_file():
                    src_f = self.path / link_name
                dst_f = local_d / link_name
                if not dst_f.exists() and not dst_f.is_symlink() and src_f.is_file():
                    dst_f.symlink_to(src_f)

        if stage_dir is not None:
            _populate_local_dir(Path(stage_dir))
            return {
                "output_dir": str(target_dir),
                "staged_dir": str(stage_dir),
                "id_count": int(n_unique),
                "rows": int(len(csr_kw_ids)),
            }

        tmp_dir = Path(tempfile.mkdtemp(prefix="gr_save_map_"))
        _populate_local_dir(tmp_dir)

        def _sync_worker() -> None:
            t0 = time.perf_counter()
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                for fname in ("docid_offsets.i64.npy", "docid_kw_ids.u32.npy", "overlay.parquet"):
                    atomic_stream_copy_file(tmp_dir / fname, target_dir / fname)
                for link_name in ("keywords.parquet", "docid_keywords.parquet", "docid_unique.u32.npy"):
                    src_link = tmp_dir / link_name
                    dst_link = target_dir / link_name
                    if src_link.is_symlink() and not dst_link.exists() and not dst_link.is_symlink():
                        dst_link.symlink_to(os.readlink(src_link))
                logger.info(
                    "[GR doc2k save] Synced staged mapping to %s in %.2fs",
                    target_dir,
                    time.perf_counter() - t0,
                )
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        if async_transfer:
            with self._async_save_lock:
                t = threading.Thread(
                    target=_sync_worker,
                    name=f"gr-map-sync-{target_dir.name}",
                    daemon=False,
                )
                self._async_save_thread = t
                t.start()
        else:
            _sync_worker()

        return {
            "output_dir": str(target_dir),
            "id_count": int(n_unique),
            "rows": int(len(csr_kw_ids)),
        }


def create_app(mapping: str | Path) -> FastAPI:
    return build_mapping_app(
        mapping,
        mapping_cls=ResidentMapping,
        api_version=_SERVICE_API_VERSION,
    )


def main() -> None:
    run_mapping_cli(create_app, doc=__doc__)


if __name__ == "__main__":
    main()
