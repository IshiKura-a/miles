"""Read-only mmap dense store and /tmp staging for per-(market, keyword_id) smoothed log-eCPM."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from filelock import FileLock
import numpy as np
import torch

from examples.experimental.generative_retriever.utils.paths import atomic_stream_copy_file

KEYWORD_ECPM_FORMAT = "gr-keyword-ecpm-dense-v1"
KEYWORD_ECPM_META_FILENAME = "meta.json"
KEYWORD_ECPM_VALUES_FILENAME = "v_f16.bin"
KEYWORD_ECPM_FILES: tuple[str, ...] = (
    KEYWORD_ECPM_META_FILENAME,
    KEYWORD_ECPM_VALUES_FILENAME,
)
STAGED_KEYWORD_ECPM_SENTINEL = ".staged_keyword_ecpm_v1_ok"
_COPY_CHUNK_BYTES = 64 * 1024 * 1024


def is_keyword_ecpm_index_dir(path: Path) -> bool:
    return path.is_dir() and all((path / name).is_file() for name in KEYWORD_ECPM_FILES)


def resolve_keyword_ecpm_origin_dir(index_path: str | Path) -> Path:
    resolved = Path(os.path.expandvars(str(index_path))).resolve()
    sentinel = resolved / STAGED_KEYWORD_ECPM_SENTINEL
    if sentinel.is_file():
        origin_text = sentinel.read_text(encoding="utf-8").strip()
        if origin_text:
            origin_path = Path(origin_text).resolve()
            if origin_path.is_dir():
                return origin_path
    return resolved


def stage_local_keyword_ecpm_dir(index_path: str | Path) -> Path:
    """Stage a keyword-eCPM store onto local ``/tmp`` before ``mmap`` loading."""
    resolved = Path(os.path.expandvars(str(index_path))).resolve()
    origin = resolve_keyword_ecpm_origin_dir(resolved)
    local_root = Path(tempfile.gettempdir())
    target = (
        resolved
        if resolved.is_relative_to(local_root)
        else local_root / f"gr_keyword_ecpm_{resolved.name}"
    )
    sentinel = target / STAGED_KEYWORD_ECPM_SENTINEL
    if not sentinel.is_file():
        with FileLock(f"{target}.lock"):
            if not sentinel.is_file():
                target.mkdir(parents=True, exist_ok=True)
                for fname in KEYWORD_ECPM_FILES:
                    src = origin / fname
                    if not src.is_file():
                        raise FileNotFoundError(f"Keyword eCPM file missing: {src}")
                    dst = target / fname
                    if dst != src and (not dst.is_file() or dst.stat().st_size != src.stat().st_size):
                        atomic_stream_copy_file(src, dst)
                sentinel.write_text(str(origin), encoding="utf-8")
    return target


def write_keyword_ecpm_store(
    output_dir: Path,
    *,
    v_f16: np.ndarray,
    markets: Sequence[str],
    market_median_v: Sequence[float],
    mapping_name: str,
    extra_meta: dict[str, object] | None = None,
) -> None:
    """Validate and atomically write a dense ``[num_markets, num_keywords]`` ``float16`` eCPM store."""
    if v_f16.dtype != np.float16 or v_f16.ndim != 2:
        raise ValueError(f"v_f16 must be a 2D float16 array, got dtype={v_f16.dtype} shape={v_f16.shape}")
    num_markets, num_keywords = int(v_f16.shape[0]), int(v_f16.shape[1])
    norm_markets = [m.strip().upper() for m in markets]
    if len(norm_markets) != num_markets or len(set(norm_markets)) != num_markets or any(not m for m in norm_markets):
        raise ValueError(f"markets must contain {num_markets} distinct non-empty market codes")
    med_list = [float(x) for x in market_median_v]
    if len(med_list) != num_markets or any(not math.isfinite(x) or x <= 0.0 for x in med_list):
        raise ValueError(f"market_median_v must contain {num_markets} positive finite floats")

    output_dir.mkdir(parents=True, exist_ok=True)
    val_dst = output_dir / KEYWORD_ECPM_VALUES_FILENAME
    fd, tmp_str = tempfile.mkstemp(prefix=f".{KEYWORD_ECPM_VALUES_FILENAME}.", dir=output_dir)
    os.close(fd)
    tmp_path = Path(tmp_str)
    try:
        contig = np.ascontiguousarray(v_f16, dtype=np.float16)
        with tmp_path.open("wb") as f_out:
            shutil.copyfileobj(memoryview_stream(contig), f_out, length=_COPY_CHUNK_BYTES)
        tmp_path.replace(val_dst)
    finally:
        tmp_path.unlink(missing_ok=True)

    meta: dict[str, object] = {
        "format": KEYWORD_ECPM_FORMAT,
        "mapping_name": mapping_name,
        "num_markets": num_markets,
        "num_mapping_keywords": num_keywords,
        "markets": norm_markets,
        "market_median_v": med_list,
    }
    if extra_meta:
        meta.update(extra_meta)
    meta_dst = output_dir / KEYWORD_ECPM_META_FILENAME
    meta_tmp = output_dir / f".{KEYWORD_ECPM_META_FILENAME}.tmp.{os.getpid()}"
    try:
        meta_tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        meta_tmp.replace(meta_dst)
    finally:
        meta_tmp.unlink(missing_ok=True)


class _MemoryViewReader:
    def __init__(self, arr: np.ndarray) -> None:
        self._buf = memoryview(arr).cast("B")
        self._pos = 0

    def read(self, size: int = -1) -> bytes:
        if self._pos >= len(self._buf):
            return b""
        end = len(self._buf) if size < 0 else min(len(self._buf), self._pos + size)
        chunk = self._buf[self._pos : end].tobytes()
        self._pos = end
        return chunk


def memoryview_stream(arr: np.ndarray) -> _MemoryViewReader:
    return _MemoryViewReader(arr)


def compute_baseline_eta_and_vref(
    u_v: np.ndarray,
    b0_good_mask: np.ndarray,
    *,
    market_median_v: float,
    clip_min: float,
    clip_max: float,
) -> tuple[np.ndarray, float]:
    """Compute per-keyword ``eta`` on unique baseline keywords and the query reference ``v_ref``."""
    monetizable_b0 = b0_good_mask & (u_v > 0.0)
    v_ref = float(np.median(u_v[monetizable_b0])) if bool(np.any(monetizable_b0)) else float(market_median_v)
    v_ref = max(v_ref, 1.0e-6)
    u_eta = np.where(u_v > 0.0, np.clip(u_v / v_ref, clip_min, clip_max), 0.0)
    return u_eta.astype(np.float64, copy=False), v_ref


class KeywordEcpmStore:
    """Node-shared read-only ``mmap`` store mapping ``(market, keyword_id) -> v(k, m)``."""

    def __init__(
        self,
        directory: str | Path,
        *,
        expected_num_keywords: int | None = None,
    ) -> None:
        self.path = Path(directory).resolve()
        if not is_keyword_ecpm_index_dir(self.path):
            raise FileNotFoundError(f"Incomplete keyword eCPM directory: {self.path}")
        meta = json.loads((self.path / KEYWORD_ECPM_META_FILENAME).read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("format") != KEYWORD_ECPM_FORMAT:
            raise ValueError(f"Unsupported keyword eCPM format in {self.path}: {meta!r}")

        self.mapping_name = str(meta["mapping_name"])
        self.num_markets = int(meta["num_markets"])
        self.num_mapping_keywords = int(meta["num_mapping_keywords"])
        raw_markets = meta["markets"]
        raw_medians = meta["market_median_v"]
        if not isinstance(raw_markets, list) or not isinstance(raw_medians, list):
            raise ValueError(f"Corrupt markets/market_median_v metadata in {self.path}")
        self.markets: tuple[str, ...] = tuple(str(m).strip().upper() for m in raw_markets)
        self._market_to_idx: dict[str, int] = {m: idx for idx, m in enumerate(self.markets)}
        self._market_median_v = np.asarray([float(x) for x in raw_medians], dtype=np.float64)
        if len(self.markets) != self.num_markets or self._market_median_v.shape != (self.num_markets,):
            raise ValueError(f"Market count mismatch in {self.path}")
        if expected_num_keywords is not None and self.num_mapping_keywords != expected_num_keywords:
            raise ValueError(
                f"Keyword eCPM count mismatch: store has {self.num_mapping_keywords}, "
                f"active mapping has {expected_num_keywords}"
            )

        bin_path = self.path / KEYWORD_ECPM_VALUES_FILENAME
        expected_bytes = self.num_markets * self.num_mapping_keywords * 2
        if bin_path.stat().st_size != expected_bytes:
            raise ValueError(
                f"Keyword eCPM binary size mismatch in {bin_path}: "
                f"expected {expected_bytes}, got {bin_path.stat().st_size}"
            )
        self._v_mmap = np.memmap(
            bin_path,
            dtype=np.float16,
            mode="r",
            shape=(self.num_markets, self.num_mapping_keywords),
        )

    def market_index(self, market: str | None) -> int:
        if market is None:
            return -1
        return self._market_to_idx.get(market.strip().upper(), -1)

    def market_median_v(self, mkt_idx: int) -> float:
        if not 0 <= mkt_idx < self.num_markets:
            raise IndexError(f"Market index out of bounds: {mkt_idx}")
        return float(self._market_median_v[mkt_idx])

    def lookup_values_cpu(self, mkt_idx: int, kids_np: np.ndarray) -> np.ndarray:
        """Return ``float64`` ``v(k, m)`` values for a 1D array of ``keyword_id``s in covered ``mkt_idx``."""
        if not 0 <= mkt_idx < self.num_markets:
            raise IndexError(f"Market index out of bounds: {mkt_idx}")
        if kids_np.size == 0:
            return np.empty(0, dtype=np.float64)
        return np.asarray(self._v_mmap[mkt_idx, kids_np], dtype=np.float64)

    def compute_policy_edge_eta_gpu(
        self,
        *,
        mkt_rows_np: np.ndarray,
        v_refs_np: np.ndarray,
        pol_edge_v_np: np.ndarray,
        pol_edge_kid_np: np.ndarray,
        clip_min: float,
        clip_max: float,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(eta_f64_gpu, dead_f64_gpu)`` across all policy edges with O(1) mmap gather."""
        e_pol = int(pol_edge_kid_np.shape[0])
        if e_pol == 0:
            empty = torch.empty(0, dtype=torch.float64, device=device)
            return empty, empty

        edge_mkt = mkt_rows_np[pol_edge_v_np]
        if bool(np.all(edge_mkt < 0)):
            return (
                torch.ones(e_pol, dtype=torch.float64, device=device),
                torch.zeros(e_pol, dtype=torch.float64, device=device),
            )

        all_covered = bool(np.all(edge_mkt >= 0))
        safe_mkt = edge_mkt if all_covered else np.maximum(edge_mkt, 0)
        v_f16_cpu = np.ascontiguousarray(self._v_mmap[safe_mkt, pol_edge_kid_np])
        v_gpu = torch.from_numpy(v_f16_cpu).to(device=device, non_blocking=True).to(torch.float64)
        edge_v_gpu = torch.from_numpy(pol_edge_v_np).to(device=device, non_blocking=True)
        v_ref_gpu = torch.as_tensor(v_refs_np, dtype=torch.float64, device=device).clamp_min(1.0e-6)[edge_v_gpu]

        pos_mask = v_gpu > 0.0
        eta_cov = torch.where(
            pos_mask,
            torch.clamp(v_gpu / v_ref_gpu, min=clip_min, max=clip_max),
            0.0,
        )
        dead_cov = (~pos_mask).to(torch.float64)
        if all_covered:
            return eta_cov, dead_cov

        cov_gpu = torch.from_numpy(edge_mkt >= 0).to(device=device, non_blocking=True)
        eta_out = torch.where(cov_gpu, eta_cov, 1.0)
        dead_out = torch.where(cov_gpu, dead_cov, 0.0)
        return eta_out, dead_out
