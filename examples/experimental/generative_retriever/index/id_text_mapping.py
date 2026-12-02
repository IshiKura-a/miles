"""Look up selected positional GR IDs in the official serving mapping TSV."""

from __future__ import annotations

from examples.experimental.generative_retriever.utils.paths import absolute_path

from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import httpx

PositionalID = tuple[int, int, int, int]
COLUMNAR_INDEX_FILES = (
    "keywords.parquet", "docid_keywords.parquet", "docid_unique.u32.npy",
    "docid_offsets.i64.npy", "docid_kw_ids.u32.npy",
)


@dataclass(frozen=True)
class MappingLookup:
    texts: dict[PositionalID, tuple[str, ...]]
    matching_rows: int
    scanned_rows: int
    scanned_bytes: int


def validate_docid(docid: PositionalID) -> None:
    if len(docid) != 4:
        raise ValueError("GR positional ID must have four components")
    for position, code in enumerate(docid):
        if isinstance(code, bool) or not isinstance(code, int):
            raise TypeError("GR positional ID components must be integers")
        if not position * 256 <= code < (position + 1) * 256:
            raise ValueError(f"GR ID component {code} is outside position {position}'s codebook")


_validate_id = validate_docid


def pack_docid_u32(docid: PositionalID) -> int:
    _validate_id(docid)
    return (
        (docid[0] << 24)
        | ((docid[1] - 256) << 16)
        | ((docid[2] - 512) << 8)
        | (docid[3] - 768)
    )


def unpack_docid_u32(value: int) -> PositionalID:
    c0 = (value >> 24) & 0xFF
    c1 = ((value >> 16) & 0xFF) + 256
    c2 = ((value >> 8) & 0xFF) + 512
    c3 = (value & 0xFF) + 768
    return (c0, c1, c2, c3)


def is_columnar_index_dir(path: str | Path) -> bool:
    resolved = absolute_path(path)
    if not resolved.is_dir():
        return False
    if all((resolved / name).is_file() for name in COLUMNAR_INDEX_FILES):
        return True
    ov_path = resolved / "overlay.parquet"
    if ov_path.is_file():
        try:
            import pyarrow.parquet as pq
            meta = pq.read_schema(ov_path).metadata or {}
            base_raw = meta.get(b"base_mapping")
            if base_raw:
                base_dir = Path(base_raw.decode("utf-8"))
                for name in COLUMNAR_INDEX_FILES:
                    dst = resolved / name
                    src = base_dir / name
                    if not dst.is_file() and not dst.is_symlink() and src.is_file():
                        dst.symlink_to(src)
        except Exception:
            pass
    return all((resolved / name).is_file() for name in COLUMNAR_INDEX_FILES)


def lookup_texts(mapping: str | Path, docids: Iterable[PositionalID]) -> MappingLookup:
    """Scan the official TSV once, preserving every distinct matching text per ID."""
    path = absolute_path(mapping)
    requested = set(docids)
    if not requested:
        raise ValueError("At least one GR ID is required")
    for docid in requested:
        _validate_id(docid)
    encoded = {(" ".join(map(str, docid))).encode("ascii"): docid for docid in requested}
    texts: dict[PositionalID, dict[str, None]] = {docid: {} for docid in requested}
    matching_rows = scanned_rows = scanned_bytes = 0
    initial_stat = path.stat()
    with path.open("rb", buffering=8 * 1024 * 1024) as stream:
        for line_number, line in enumerate(stream, 1):
            scanned_rows += 1
            scanned_bytes += len(line)
            raw_id, separator, rest = line.partition(b"\t")
            docid = encoded.get(b" ".join(raw_id.split()))
            if docid is None:
                continue
            if not separator:
                raise ValueError(f"Mapping row {line_number} has no text column")
            raw_text = rest.partition(b"\t")[0].rstrip(b"\r\n")
            try:
                text = raw_text.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(f"Mapping row {line_number} has invalid UTF-8 text") from error
            if not text.strip():
                raise ValueError(f"Mapping row {line_number} has empty keyword text")
            texts[docid][text] = None
            matching_rows += 1
    final_stat = path.stat()
    if (
        scanned_bytes != initial_stat.st_size
        or final_stat.st_size != initial_stat.st_size
        or final_stat.st_mtime_ns != initial_stat.st_mtime_ns
    ):
        raise RuntimeError("Official mapping changed during lookup; results are not a consistent snapshot")
    return MappingLookup(
        texts={docid: tuple(values) for docid, values in texts.items()},
        matching_rows=matching_rows,
        scanned_rows=scanned_rows,
        scanned_bytes=scanned_bytes,
    )


def lookup_service(
    service_url: str, docids: Iterable[PositionalID], *, timeout: float = 30.0,
    expected_mapping_version: str | None = None,
    market: str | None = None,
    use_initial: bool = False,
    client: httpx.Client | None = None,
) -> dict[PositionalID, tuple[str, ...]]:
    requested = list(dict.fromkeys(docids))
    if not requested:
        raise ValueError("Mapping service lookup requires at least one ID")
    for docid in requested:
        _validate_id(docid)
    url = f"{service_url.rstrip('/')}/lookup"
    texts = {}
    with httpx.Client(timeout=timeout) if client is None else nullcontext(client) as session:
        for start in range(0, len(requested), 4096):
            chunk = requested[start:start + 4096]
            req_body: dict[str, object] = {"docids": chunk}
            if market is not None:
                req_body["market"] = market
            if use_initial:
                req_body["use_initial"] = True
            response = session.post(url, json=req_body, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Mapping service response must be a JSON object")
            if expected_mapping_version is not None and (
                payload.get("mapping_version") != expected_mapping_version
            ):
                raise ValueError(f"Mapping service version does not match {expected_mapping_version!r}")
            results = payload.get("results")
            if not isinstance(results, list) or len(results) != len(chunk):
                raise ValueError("Mapping service returned an invalid result count")
            for docid, result in zip(chunk, results, strict=True):
                if not isinstance(result, dict) or result.get("docid") != list(docid):
                    raise ValueError("Mapping service returned results in an unexpected ID order")
                if result.get("status") != "ok":
                    raise LookupError(f"Official mapping ID unavailable: {docid}, status={result.get('status')!r}")
                keywords = result.get("keywords")
                if (
                    not isinstance(keywords, list)
                    or (market is None and not keywords)
                    or any(not isinstance(text, str) or not text.strip() for text in keywords)
                ):
                    raise ValueError(f"Mapping service returned invalid keyword texts for {docid}")
                texts[docid] = tuple(keywords)
    return texts
