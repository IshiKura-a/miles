"""Read-only mmap CSR store and /tmp staging for per-(query, market) online retrieve sets."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
import os
from pathlib import Path
import tempfile

from filelock import FileLock
import numpy as np
import torch

from examples.experimental.generative_retriever.utils.paths import atomic_stream_copy_file

ONLINE_RETRIEVE_FORMAT = "gr-online-retrieve-csr-v1"
ONLINE_RETRIEVE_META_FILENAME = "meta.json"
ONLINE_RETRIEVE_KEY_HI_FILENAME = "key_hi.u64.npy"
ONLINE_RETRIEVE_KEY_LO_FILENAME = "key_lo.u64.npy"
ONLINE_RETRIEVE_OFFSETS_FILENAME = "offsets.i64.npy"
ONLINE_RETRIEVE_KW_IDS_FILENAME = "kw_ids.u32.npy"
ONLINE_RETRIEVE_FILES: tuple[str, ...] = (
    ONLINE_RETRIEVE_META_FILENAME,
    ONLINE_RETRIEVE_KEY_HI_FILENAME,
    ONLINE_RETRIEVE_KEY_LO_FILENAME,
    ONLINE_RETRIEVE_OFFSETS_FILENAME,
    ONLINE_RETRIEVE_KW_IDS_FILENAME,
)
STAGED_ONLINE_RETRIEVE_SENTINEL = ".staged_online_retrieve_v1_ok"


def hash_online_retrieve_key(bkey: str) -> tuple[int, int]:
    """Hash ``baseline_cache_key(query, market)`` into a deterministic 128-bit ``(hi_u64, lo_u64)`` pair."""
    digest = hashlib.sha256(bkey.encode("utf-8")).digest()
    hi = int.from_bytes(digest[:8], byteorder="big", signed=False)
    lo = int.from_bytes(digest[8:16], byteorder="big", signed=False)
    return hi, lo


def is_online_retrieve_index_dir(path: Path) -> bool:
    return path.is_dir() and all((path / name).is_file() for name in ONLINE_RETRIEVE_FILES)


def resolve_online_retrieve_origin_dir(index_path: str | Path) -> Path:
    resolved = Path(os.path.expandvars(str(index_path))).resolve()
    sentinel = resolved / STAGED_ONLINE_RETRIEVE_SENTINEL
    if sentinel.is_file():
        origin_text = sentinel.read_text(encoding="utf-8").strip()
        if origin_text:
            origin_path = Path(origin_text).resolve()
            if origin_path.is_dir():
                return origin_path
    return resolved


def stage_local_online_retrieve_dir(index_path: str | Path) -> Path:
    """Stage an online-retrieve CSR directory onto local ``/tmp`` before ``mmap`` loading."""
    resolved = Path(os.path.expandvars(str(index_path))).resolve()
    origin = resolve_online_retrieve_origin_dir(resolved)
    local_root = Path(tempfile.gettempdir())
    target = (
        resolved
        if resolved.is_relative_to(local_root)
        else local_root / f"gr_online_retrieve_{resolved.name}"
    )
    sentinel = target / STAGED_ONLINE_RETRIEVE_SENTINEL
    if not sentinel.is_file():
        with FileLock(f"{target}.lock"):
            if not sentinel.is_file():
                target.mkdir(parents=True, exist_ok=True)
                for fname in ONLINE_RETRIEVE_FILES:
                    src = origin / fname
                    if not src.is_file():
                        raise FileNotFoundError(f"Online retrieve CSR file missing: {src}")
                    dst = target / fname
                    if dst != src and (not dst.is_file() or dst.stat().st_size != src.stat().st_size):
                        atomic_stream_copy_file(src, dst)
                sentinel.write_text(str(origin), encoding="utf-8")
    return target


def write_online_retrieve_csr(
    output_dir: Path,
    *,
    key_hi_u64: np.ndarray,
    key_lo_u64: np.ndarray,
    offsets_i64: np.ndarray,
    kw_ids_u32: np.ndarray,
    mapping_name: str,
    num_mapping_keywords: int,
    extra_meta: dict[str, object] | None = None,
) -> None:
    """Validate and atomically write a sorted 128-bit-keyed CSR online-retrieve index."""
    num_keys = int(key_hi_u64.shape[0])
    num_edges = int(kw_ids_u32.shape[0])
    if key_hi_u64.dtype != np.uint64 or key_lo_u64.dtype != np.uint64:
        raise ValueError("key_hi_u64 and key_lo_u64 must have dtype uint64")
    if offsets_i64.dtype != np.int64 or kw_ids_u32.dtype != np.uint32:
        raise ValueError("offsets_i64 must be int64 and kw_ids_u32 must be uint32")
    if key_lo_u64.shape != (num_keys,) or offsets_i64.shape != (num_keys + 1,):
        raise ValueError("Mismatched CSR key/offset shapes")
    if int(offsets_i64[0]) != 0 or int(offsets_i64[-1]) != num_edges:
        raise ValueError("CSR offsets must start at 0 and end at len(kw_ids_u32)")
    if num_keys > 1:
        hi_lt = key_hi_u64[1:] > key_hi_u64[:-1]
        hi_eq = key_hi_u64[1:] == key_hi_u64[:-1]
        lo_lt = key_lo_u64[1:] > key_lo_u64[:-1]
        if not bool(np.all(hi_lt | (hi_eq & lo_lt))):
            raise ValueError("Online retrieve keys must be strictly sorted with zero 128-bit collisions")
    if np.any(offsets_i64[1:] < offsets_i64[:-1]):
        raise ValueError("CSR offsets must be non-decreasing")
    if num_edges > 0 and int(np.max(kw_ids_u32)) >= num_mapping_keywords:
        raise ValueError("kw_ids_u32 contains ID >= num_mapping_keywords")

    output_dir.mkdir(parents=True, exist_ok=True)
    arrays: tuple[tuple[str, np.ndarray], ...] = (
        (ONLINE_RETRIEVE_KEY_HI_FILENAME, key_hi_u64),
        (ONLINE_RETRIEVE_KEY_LO_FILENAME, key_lo_u64),
        (ONLINE_RETRIEVE_OFFSETS_FILENAME, offsets_i64),
        (ONLINE_RETRIEVE_KW_IDS_FILENAME, kw_ids_u32),
    )
    for fname, arr in arrays:
        dst = output_dir / fname
        fd, tmp_str = tempfile.mkstemp(prefix=f".{fname}.", dir=output_dir)
        os.close(fd)
        tmp_path = Path(tmp_str)
        try:
            with tmp_path.open("wb") as f_out:
                np.save(f_out, arr)
            tmp_path.replace(dst)
        finally:
            tmp_path.unlink(missing_ok=True)

    meta: dict[str, object] = {
        "format": ONLINE_RETRIEVE_FORMAT,
        "mapping_name": mapping_name,
        "num_mapping_keywords": int(num_mapping_keywords),
        "num_keys": num_keys,
        "num_edges": num_edges,
    }
    if extra_meta:
        meta.update(extra_meta)
    meta_dst = output_dir / ONLINE_RETRIEVE_META_FILENAME
    meta_tmp = output_dir / f".{ONLINE_RETRIEVE_META_FILENAME}.tmp.{os.getpid()}"
    try:
        meta_tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        meta_tmp.replace(meta_dst)
    finally:
        meta_tmp.unlink(missing_ok=True)


class OnlineRetrieveStore:
    """Node-shared read-only ``mmap`` CSR store mapping ``bkey -> sorted SLMGR keyword_ids``."""

    def __init__(
        self,
        directory: str | Path,
        *,
        expected_num_keywords: int | None = None,
    ) -> None:
        self.path = Path(directory).resolve()
        if not is_online_retrieve_index_dir(self.path):
            raise FileNotFoundError(f"Incomplete online retrieve CSR directory: {self.path}")
        meta = json.loads((self.path / ONLINE_RETRIEVE_META_FILENAME).read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("format") != ONLINE_RETRIEVE_FORMAT:
            raise ValueError(f"Unsupported online retrieve CSR format in {self.path}: {meta!r}")
        self.mapping_name = str(meta["mapping_name"])
        self.num_mapping_keywords = int(meta["num_mapping_keywords"])
        self.num_keys = int(meta["num_keys"])
        self.num_edges = int(meta["num_edges"])
        if expected_num_keywords is not None and self.num_mapping_keywords != expected_num_keywords:
            raise ValueError(
                f"Online retrieve mapping keyword count mismatch: "
                f"store has {self.num_mapping_keywords}, active mapping has {expected_num_keywords}"
            )

        self._key_hi = np.load(self.path / ONLINE_RETRIEVE_KEY_HI_FILENAME, mmap_mode="r")
        self._key_lo = np.load(self.path / ONLINE_RETRIEVE_KEY_LO_FILENAME, mmap_mode="r")
        self._offsets = np.load(self.path / ONLINE_RETRIEVE_OFFSETS_FILENAME, mmap_mode="r")
        self._kw_ids = np.load(self.path / ONLINE_RETRIEVE_KW_IDS_FILENAME, mmap_mode="r")

        if self._key_hi.shape != (self.num_keys,) or self._key_lo.shape != (self.num_keys,):
            raise ValueError(f"Key array shape mismatch in {self.path}")
        if self._offsets.shape != (self.num_keys + 1,) or self._kw_ids.shape != (self.num_edges,):
            raise ValueError(f"CSR offset/kw_ids shape mismatch in {self.path}")
        if int(self._offsets[0]) != 0 or int(self._offsets[-1]) != self.num_edges:
            raise ValueError(f"Corrupt CSR offset bounds in {self.path}")

    def _find_row_index(self, hi: int, lo: int) -> int:
        hi_u64 = np.uint64(hi)
        left = int(np.searchsorted(self._key_hi, hi_u64, side="left"))
        if left >= self.num_keys or int(self._key_hi[left]) != hi:
            return -1
        right = int(np.searchsorted(self._key_hi, hi_u64, side="right"))
        for pos in range(left, right):
            if int(self._key_lo[pos]) == lo:
                return pos
        return -1

    def lookup_kids(self, bkey: str) -> np.ndarray | None:
        """Return sorted ``uint32`` keyword IDs if ``bkey`` is covered, else ``None``."""
        hi, lo = hash_online_retrieve_key(bkey)
        row_idx = self._find_row_index(hi, lo)
        if row_idx < 0:
            return None
        st = int(self._offsets[row_idx])
        ed = int(self._offsets[row_idx + 1])
        return self._kw_ids[st:ed]

    def lookup_batch_packed(
        self,
        bkeys: Sequence[str],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Look up a batch of ``bkeys`` and return ``(has_online_gpu, packed_vk_sorted_gpu)``.

        Because ``v_idx`` increases strictly and each CSR slice is pre-sorted ascending,
        concatenating ``(v_idx << 32) | kw_ids`` produces a globally sorted ``int64`` tensor
        with zero runtime sorting overhead.
        """
        n_valid = len(bkeys)
        if n_valid == 0:
            return (
                torch.empty(0, dtype=torch.bool, device=device),
                torch.empty(0, dtype=torch.int64, device=device),
            )
        q_hi = np.empty(n_valid, dtype=np.uint64)
        q_lo = np.empty(n_valid, dtype=np.uint64)
        for idx, bkey in enumerate(bkeys):
            hi, lo = hash_online_retrieve_key(bkey)
            q_hi[idx] = hi
            q_lo[idx] = lo

        lefts = np.searchsorted(self._key_hi, q_hi, side="left")
        rights = np.searchsorted(self._key_hi, q_hi, side="right")
        has_online_np = np.zeros(n_valid, dtype=np.bool_)
        parts: list[np.ndarray] = []
        for v_idx in range(n_valid):
            st_pos = int(lefts[v_idx])
            ed_pos = int(rights[v_idx])
            if st_pos >= ed_pos:
                continue
            target_lo = int(q_lo[v_idx])
            matched_row = -1
            for pos in range(st_pos, ed_pos):
                if int(self._key_lo[pos]) == target_lo:
                    matched_row = pos
                    break
            if matched_row < 0:
                continue
            has_online_np[v_idx] = True
            c_st = int(self._offsets[matched_row])
            c_ed = int(self._offsets[matched_row + 1])
            if c_ed > c_st:
                kids_i64 = self._kw_ids[c_st:c_ed].astype(np.int64)
                parts.append((np.int64(v_idx) << np.int64(32)) | kids_i64)

        has_online_gpu = torch.from_numpy(has_online_np).to(device=device, non_blocking=True)
        if not parts:
            packed_gpu = torch.empty(0, dtype=torch.int64, device=device)
        else:
            merged = np.concatenate(parts)
            packed_gpu = torch.from_numpy(merged).to(device=device, non_blocking=True)
        return has_online_gpu, packed_gpu
