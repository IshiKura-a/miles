"""Extend a columnar SLMGRv3Part25 keyword index with same-snapshot SALLTAListing edges.

Preserves base ``keyword_id`` rows ``0 .. N_base - 1`` (exact bytes and ``markets``) so
precompiled Graphene keyword features on the base vocabulary remain valid, appends sorted
new ``SALLTAListing`` keywords as ``N_base .. N_total - 1`` with ``markets="ALL"``, and
merges all ``(docid_u32, keyword_id)`` pairs in local scratch before streaming to output.

Example:
    python -m examples.experimental.generative_retriever.index.build_ta_listing_unified_index \
        --base-index /tmp/gr_mapping_slmgrv3_part25_na_intl_20261028_20261029 \
        --asi-tsv /tmp/ss_probe/asiindex_mapping20261028170500.tsv \
        --output "$cosmos_data_path/local/User/zihao/online_rl/gr_offline_syn/index/slmgrv3_part25_ta_listing_20261028_20261029"
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from examples.experimental.generative_retriever.index.id_text_mapping import COLUMNAR_INDEX_FILES
from examples.experimental.generative_retriever.services.mapping_staging import stage_local_mapping_dir
from examples.experimental.generative_retriever.utils.paths import absolute_path, atomic_stream_copy_file

_CPP_UNIFIED_BUILDER = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <omp.h>
#include <parallel/algorithm>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

static inline uint64_t fnv1a64(const char* s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint8_t>(s[i]);
        h *= 1099511628211ULL;
    }
    return h | 1ULL;
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x | 1ULL;
}

static inline uint64_t hash2(const char* s, size_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < n; ++i) {
        h = mix64(h ^ (static_cast<uint64_t>(static_cast<uint8_t>(s[i])) + 0x517cc1b727220a95ULL + (i << 6)));
    }
    return h | 1ULL;
}

static inline bool parse_docid_u32(const char* s, size_t len, uint32_t& out) {
    int vals[4] = {0, 0, 0, 0};
    int idx = 0;
    int cur = 0;
    bool in_num = false;
    for (size_t i = 0; i < len; ++i) {
        char c = s[i];
        if (c >= '0' && c <= '9') {
            cur = cur * 10 + (c - '0');
            in_num = true;
        } else if (c == ' ') {
            if (!in_num || idx >= 4) return false;
            vals[idx++] = cur;
            cur = 0;
            in_num = false;
        } else {
            return false;
        }
    }
    if (!in_num || idx != 3) return false;
    vals[3] = cur;
    for (int p = 0; p < 4; ++p) {
        if (vals[p] < p * 256 || vals[p] >= (p + 1) * 256) return false;
    }
    out = (static_cast<uint32_t>(vals[0]) << 24) |
          (static_cast<uint32_t>(vals[1] - 256) << 16) |
          (static_cast<uint32_t>(vals[2] - 512) << 8) |
          static_cast<uint32_t>(vals[3] - 768);
    return true;
}

struct BaseVocab {
    uint64_t cap = 0;
    uint64_t mask = 0;
    std::vector<uint64_t> k1;
    std::vector<uint64_t> k2;
    std::vector<uint32_t> kid;

    void init(uint64_t c) {
        cap = c;
        mask = c - 1ULL;
        k1.assign(c, 0ULL);
        k2.assign(c, 0ULL);
        kid.assign(c, 0U);
    }

    void insert_chunk(const int64_t* offs, const uint8_t* data, int64_t n, uint32_t base_id) {
        const char* p = reinterpret_cast<const char*>(data);
        for (int64_t i = 0; i < n; ++i) {
            size_t len = static_cast<size_t>(offs[i + 1] - offs[i]);
            const char* s = p + offs[i];
            uint64_t h1 = fnv1a64(s, len);
            uint64_t h2 = hash2(s, len);
            uint64_t pos = mix64(h1 ^ h2) & mask;
            while (k1[pos] != 0ULL) {
                if (k1[pos] == h1 && k2[pos] == h2) break;
                pos = (pos + 1ULL) & mask;
            }
            if (k1[pos] == 0ULL) {
                k1[pos] = h1;
                k2[pos] = h2;
                kid[pos] = base_id + static_cast<uint32_t>(i);
            }
        }
    }

    int64_t find(const char* s, size_t len) const {
        uint64_t h1 = fnv1a64(s, len);
        uint64_t h2 = hash2(s, len);
        uint64_t pos = mix64(h1 ^ h2) & mask;
        while (k1[pos] != 0ULL) {
            if (k1[pos] == h1 && k2[pos] == h2) return static_cast<int64_t>(kid[pos]);
            pos = (pos + 1ULL) & mask;
        }
        return -1;
    }
};

static BaseVocab g_base;

}  // namespace

extern "C" {

void init_base_vocab(uint64_t cap_pow2) {
    g_base.init(cap_pow2);
}

void insert_base_chunk(const int64_t* offs, const uint8_t* data, int64_t n, uint32_t base_id) {
    g_base.insert_chunk(offs, data, n, base_id);
}

int build_unified_arrays(
    const char* asi_tsv_path,
    uint32_t n_base_kw,
    const uint32_t* base_unique_docids,
    const int64_t* base_offsets,
    const uint32_t* base_kw_ids,
    int64_t n_base_docids,
    const char* out_dir,
    int num_threads,
    uint64_t* out_stats
) {
    int fd = ::open(asi_tsv_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return -2;
    }
    const int64_t fsz = st.st_size;

    std::vector<std::vector<uint64_t>> thr_existing_pairs(num_threads);
    std::vector<std::vector<std::pair<uint32_t, std::string>>> thr_new_edges(num_threads);
    uint64_t ta_rows = 0;
    uint64_t ta_base_hit_rows = 0;

    #pragma omp parallel num_threads(num_threads) reduction(+:ta_rows,ta_base_hit_rows)
    {
        int tid = omp_get_thread_num();
        thr_existing_pairs[tid].reserve(2500000);
        thr_new_edges[tid].reserve(800000);

        int64_t beg = (fsz * tid) / num_threads;
        int64_t end = (fsz * (tid + 1)) / num_threads;
        std::vector<char> buf(8 * 1024 * 1024 + 4096);
        if (beg > 0) {
            ssize_t r = ::pread(fd, buf.data(), 4096, beg);
            int64_t k = 0;
            while (k < r && buf[k] != '\n') ++k;
            beg += k + 1;
        }
        int64_t pos = beg;
        std::string carry;
        while (pos < end) {
            size_t tr = static_cast<size_t>(std::min<int64_t>(8 * 1024 * 1024, fsz - pos));
            if (tr == 0) break;
            ssize_t r = ::pread(fd, buf.data(), tr, pos);
            if (r <= 0) break;
            int64_t lim = r;
            if (pos + r > end) {
                int64_t c = end - pos;
                while (c < r && buf[c] != '\n') ++c;
                if (c < r) lim = c + 1;
            }
            int64_t ls = 0;
            for (int64_t i = 0; i < lim; ++i) {
                if (buf[i] == '\n') {
                    const char* lp;
                    size_t ll;
                    if (!carry.empty()) {
                        carry.append(buf.data() + ls, static_cast<size_t>(i - ls));
                        lp = carry.data();
                        ll = carry.size();
                    } else {
                        lp = buf.data() + ls;
                        ll = static_cast<size_t>(i - ls);
                    }
                    if (ll > 0 && lp[ll - 1] == '\r') --ll;
                    const char* tl = lp + ll;
                    while (tl > lp && *(tl - 1) != '\t') --tl;
                    if (static_cast<size_t>((lp + ll) - tl) == 13 && std::memcmp(tl, "SALLTAListing", 13) == 0) {
                        const char* t0 = static_cast<const char*>(std::memchr(lp, '\t', ll));
                        if (t0) {
                            const char* p1 = t0 + 1;
                            const char* t1 = static_cast<const char*>(std::memchr(p1, '\t', static_cast<size_t>((lp + ll) - p1)));
                            if (t1) {
                                const char* p2 = t1 + 1;
                                const char* t2 = static_cast<const char*>(std::memchr(p2, '\t', static_cast<size_t>((lp + ll) - p2)));
                                uint32_t did = 0;
                                if (t2 && t2 > p2 && parse_docid_u32(p1, static_cast<size_t>(t1 - p1), did)) {
                                    size_t klen = static_cast<size_t>(t2 - p2);
                                    if (klen <= 65535) {
                                        ta_rows++;
                                        int64_t found = g_base.find(p2, klen);
                                        if (found >= 0) {
                                            ta_base_hit_rows++;
                                            thr_existing_pairs[tid].push_back((static_cast<uint64_t>(did) << 32) | static_cast<uint32_t>(found));
                                        } else {
                                            thr_new_edges[tid].emplace_back(did, std::string(p2, klen));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    carry.clear();
                    ls = i + 1;
                }
            }
            if (ls < lim) carry.assign(buf.data() + ls, static_cast<size_t>(lim - ls));
            pos += lim;
            if (pos >= end && carry.empty()) break;
        }
        std::sort(thr_existing_pairs[tid].begin(), thr_existing_pairs[tid].end());
        thr_existing_pairs[tid].erase(
            std::unique(thr_existing_pairs[tid].begin(), thr_existing_pairs[tid].end()),
            thr_existing_pairs[tid].end()
        );
    }
    ::close(fd);
    g_base = BaseVocab();

    // Collect and sort unique new SALLTAListing keyword strings
    size_t total_new_raw = 0;
    for (int t = 0; t < num_threads; ++t) total_new_raw += thr_new_edges[t].size();
    std::vector<std::string> uniq_new_kws;
    uniq_new_kws.reserve(20000000);
    {
        std::unordered_map<std::string, uint32_t> seen;
        seen.reserve(24000000);
        for (int t = 0; t < num_threads; ++t) {
            for (const auto& kv : thr_new_edges[t]) {
                if (seen.emplace(kv.second, 0U).second) {
                    uniq_new_kws.push_back(kv.second);
                }
            }
        }
    }
    __gnu_parallel::sort(uniq_new_kws.begin(), uniq_new_kws.end());
    const uint32_t n_new_kw = static_cast<uint32_t>(uniq_new_kws.size());

    // Map new edges to deterministic sorted IDs [n_base_kw .. n_base_kw + n_new_kw - 1]
    std::vector<std::vector<uint64_t>> thr_new_pairs(num_threads);
    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 1)
    for (int t = 0; t < num_threads; ++t) {
        auto& src = thr_new_edges[t];
        auto& dst = thr_new_pairs[t];
        dst.reserve(src.size());
        for (const auto& kv : src) {
            auto it = std::lower_bound(uniq_new_kws.begin(), uniq_new_kws.end(), kv.second);
            uint32_t kid = n_base_kw + static_cast<uint32_t>(it - uniq_new_kws.begin());
            dst.push_back((static_cast<uint64_t>(kv.first) << 32) | kid);
        }
        std::vector<std::pair<uint32_t, std::string>>().swap(src);
        std::sort(dst.begin(), dst.end());
        dst.erase(std::unique(dst.begin(), dst.end()), dst.end());
    }

    // Write sorted new keywords binary + offsets
    std::string new_kw_bin = std::string(out_dir) + "/delta_kw.bin";
    std::string new_kw_off = std::string(out_dir) + "/delta_kw_off.i64";
    {
        FILE* fb = std::fopen(new_kw_bin.c_str(), "wb");
        FILE* fo = std::fopen(new_kw_off.c_str(), "wb");
        if (!fb || !fo) return -3;
        int64_t off = 0;
        std::fwrite(&off, sizeof(int64_t), 1, fo);
        for (const auto& s : uniq_new_kws) {
            std::fwrite(s.data(), 1, s.size(), fb);
            off += static_cast<int64_t>(s.size());
            std::fwrite(&off, sizeof(int64_t), 1, fo);
        }
        std::fclose(fb);
        std::fclose(fo);
    }
    std::vector<std::string>().swap(uniq_new_kws);

    // Assemble all (docid_u32, kid) pairs: base CSR + existing TA pairs + new TA pairs
    const int64_t n_base_pairs = base_offsets[n_base_docids];
    size_t extra_pairs = 0;
    for (int t = 0; t < num_threads; ++t) {
        extra_pairs += thr_existing_pairs[t].size() + thr_new_pairs[t].size();
    }
    std::vector<uint64_t> all_pairs(static_cast<size_t>(n_base_pairs) + extra_pairs);

    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (int64_t d_idx = 0; d_idx < n_base_docids; ++d_idx) {
        uint64_t d_hi = static_cast<uint64_t>(base_unique_docids[d_idx]) << 32;
        int64_t st_idx = base_offsets[d_idx];
        int64_t ed_idx = base_offsets[d_idx + 1];
        for (int64_t p = st_idx; p < ed_idx; ++p) {
            all_pairs[static_cast<size_t>(p)] = d_hi | static_cast<uint64_t>(base_kw_ids[p]);
        }
    }

    size_t cursor = static_cast<size_t>(n_base_pairs);
    for (int t = 0; t < num_threads; ++t) {
        if (!thr_existing_pairs[t].empty()) {
            std::memcpy(all_pairs.data() + cursor, thr_existing_pairs[t].data(), thr_existing_pairs[t].size() * sizeof(uint64_t));
            cursor += thr_existing_pairs[t].size();
            std::vector<uint64_t>().swap(thr_existing_pairs[t]);
        }
        if (!thr_new_pairs[t].empty()) {
            std::memcpy(all_pairs.data() + cursor, thr_new_pairs[t].data(), thr_new_pairs[t].size() * sizeof(uint64_t));
            cursor += thr_new_pairs[t].size();
            std::vector<uint64_t>().swap(thr_new_pairs[t]);
        }
    }

    __gnu_parallel::sort(all_pairs.begin(), all_pairs.end());
    all_pairs.erase(std::unique(all_pairs.begin(), all_pairs.end()), all_pairs.end());
    const uint64_t n_total_pairs = all_pairs.size();

    // Build CSR arrays: docid_unique, docid_offsets, docid_kw_ids
    std::vector<uint32_t> u_docs;
    std::vector<int64_t> u_offs;
    u_docs.reserve(105000000);
    u_offs.reserve(105000001);

    std::string kw_ids_raw = std::string(out_dir) + "/csr_kw_ids.u32.raw";
    FILE* f_kid = std::fopen(kw_ids_raw.c_str(), "wb");
    if (!f_kid) return -4;

    std::vector<uint32_t> kid_buf;
    kid_buf.reserve(1 << 20);
    uint64_t prev_doc = UINT64_MAX;
    for (size_t i = 0; i < all_pairs.size(); ++i) {
        uint32_t d = static_cast<uint32_t>(all_pairs[i] >> 32);
        uint32_t k = static_cast<uint32_t>(all_pairs[i] & 0xFFFFFFFFULL);
        if (static_cast<uint64_t>(d) != prev_doc) {
            u_docs.push_back(d);
            u_offs.push_back(static_cast<int64_t>(i));
            prev_doc = d;
        }
        kid_buf.push_back(k);
        if (kid_buf.size() == (1 << 20)) {
            std::fwrite(kid_buf.data(), sizeof(uint32_t), kid_buf.size(), f_kid);
            kid_buf.clear();
        }
    }
    if (!kid_buf.empty()) {
        std::fwrite(kid_buf.data(), sizeof(uint32_t), kid_buf.size(), f_kid);
    }
    std::fclose(f_kid);
    u_offs.push_back(static_cast<int64_t>(n_total_pairs));
    std::vector<uint64_t>().swap(all_pairs);

    std::string docs_raw = std::string(out_dir) + "/csr_docids.u32.raw";
    std::string offs_raw = std::string(out_dir) + "/csr_offsets.i64.raw";
    FILE* fd_out = std::fopen(docs_raw.c_str(), "wb");
    FILE* fo_out = std::fopen(offs_raw.c_str(), "wb");
    if (!fd_out || !fo_out) return -5;
    std::fwrite(u_docs.data(), sizeof(uint32_t), u_docs.size(), fd_out);
    std::fwrite(u_offs.data(), sizeof(int64_t), u_offs.size(), fo_out);
    std::fclose(fd_out);
    std::fclose(fo_out);

    out_stats[0] = ta_rows;
    out_stats[1] = ta_base_hit_rows;
    out_stats[2] = n_new_kw;
    out_stats[3] = u_docs.size();
    out_stats[4] = n_total_pairs;
    return 0;
}

}  // extern "C"
"""


def _compile_builder_so(work_dir: Path) -> ctypes.CDLL:
    cpp_path = work_dir / "unified_ta_builder.cpp"
    so_path = work_dir / "libunified_ta_builder.so"
    cpp_path.write_text(_CPP_UNIFIED_BUILDER, encoding="utf-8")
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-fopenmp", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.init_base_vocab.argtypes = [ctypes.c_uint64]
    lib.insert_base_chunk.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int64,
        ctypes.c_uint32,
    ]
    lib.build_unified_arrays.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int64,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.build_unified_arrays.restype = ctypes.c_int
    return lib


def _index_base_vocabulary(lib: ctypes.CDLL, staged_base: Path) -> int:
    arrow_p = staged_base / "keywords_only.arrow"
    kw_col = (
        pa.ipc.open_file(pa.memory_map(str(arrow_p), "r")).read_all().column("keyword")
        if arrow_p.is_file()
        else pq.read_table(staged_base / "keywords.parquet", columns=["keyword"], memory_map=True).column("keyword")
    )
    n_base = len(kw_col)
    cap = 1 << max(20, (n_base * 2 - 1).bit_length())
    lib.init_base_vocab(ctypes.c_uint64(cap))
    base_id = 0
    for chunk in kw_col.chunks:
        offs = np.frombuffer(chunk.buffers()[1], dtype=np.int64, offset=chunk.offset * 8, count=len(chunk) + 1)
        data = np.frombuffer(chunk.buffers()[2], dtype=np.uint8)
        lib.insert_base_chunk(
            offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            data.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int64(len(chunk)),
            ctypes.c_uint32(base_id),
        )
        base_id += len(chunk)
    return n_base


def _write_unified_keywords_parquet(
    staged_base: Path,
    work_dir: Path,
    local_out: Path,
    n_base: int,
    n_new: int,
) -> None:
    schema = pa.schema([
        ("keyword_id", pa.uint32()),
        ("keyword", pa.large_binary()),
        ("in_na", pa.bool_()),
        ("markets", pa.large_string()),
    ])
    dst_pq = local_out / "keywords.parquet"
    pf = pq.ParquetFile(staged_base / "keywords.parquet", memory_map=True)
    with pq.ParquetWriter(dst_pq, schema, compression="zstd") as writer:
        seen = 0
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["keyword_id", "keyword", "in_na", "markets"]).cast(schema)
            writer.write_table(tbl)
            seen += tbl.num_rows
        if seen != n_base:
            raise RuntimeError(f"Base keywords.parquet row mismatch: {seen} != {n_base}")

        if n_new > 0:
            offs = np.fromfile(work_dir / "delta_kw_off.i64", dtype=np.int64)
            raw = (work_dir / "delta_kw.bin").read_bytes()
            kw_arr = pa.LargeBinaryArray.from_buffers(
                pa.large_binary(),
                n_new,
                [None, pa.py_buffer(offs), pa.py_buffer(raw)],
            )
            step = 8_388_608
            for pos in range(0, n_new, step):
                ln = min(step, n_new - pos)
                kids = pa.array(np.arange(n_base + pos, n_base + pos + ln, dtype=np.uint32), type=pa.uint32())
                in_na = pa.array(np.zeros(ln, dtype=np.bool_), type=pa.bool_())
                mkts = pa.repeat(pa.scalar("ALL", type=pa.large_string()), ln)
                batch_tbl = pa.Table.from_arrays([kids, kw_arr.slice(pos, ln), in_na, mkts], schema=schema)
                writer.write_table(batch_tbl)


def _write_csr_and_pairs_parquet(work_dir: Path, local_out: Path, n_docs: int, n_pairs: int) -> None:
    u_docs = np.memmap(work_dir / "csr_docids.u32.raw", dtype=np.uint32, mode="r", shape=(n_docs,))
    u_offs = np.memmap(work_dir / "csr_offsets.i64.raw", dtype=np.int64, mode="r", shape=(n_docs + 1,))
    u_kids = np.memmap(work_dir / "csr_kw_ids.u32.raw", dtype=np.uint32, mode="r", shape=(n_pairs,))

    np.save(local_out / "docid_unique.u32.npy", u_docs)
    np.save(local_out / "docid_offsets.i64.npy", u_offs)
    np.save(local_out / "docid_kw_ids.u32.npy", u_kids)

    pair_schema = pa.schema([("docid_u32", pa.uint32()), ("keyword_id", pa.uint32())])
    with pq.ParquetWriter(local_out / "docid_keywords.parquet", pair_schema, compression="zstd") as writer:
        doc_step = 4_194_304
        for d_start in range(0, n_docs, doc_step):
            d_end = min(n_docs, d_start + doc_step)
            p_start = int(u_offs[d_start])
            p_end = int(u_offs[d_end])
            counts = np.diff(u_offs[d_start : d_end + 1])
            d_expanded = np.repeat(np.asarray(u_docs[d_start:d_end]), counts)
            k_slice = np.asarray(u_kids[p_start:p_end])
            writer.write_table(
                pa.Table.from_arrays(
                    [pa.array(d_expanded, type=pa.uint32()), pa.array(k_slice, type=pa.uint32())],
                    schema=pair_schema,
                )
            )


def build_unified_index(
    *,
    base_index: Path,
    asi_tsv: Path,
    output_dir: Path,
    work_root: Path,
    threads: int,
) -> dict[str, object]:
    started = time.perf_counter()
    staged_base = stage_local_mapping_dir(base_index)
    if not asi_tsv.is_file():
        raise FileNotFoundError(f"Missing staged ASI TSV: {asi_tsv}")

    work_dir = Path(tempfile.mkdtemp(prefix="gr_unified_ta_idx_", dir=str(work_root)))
    local_out = work_dir / "assembled_index"
    local_out.mkdir(parents=True, exist_ok=True)
    try:
        lib = _compile_builder_so(work_dir)
        n_base = _index_base_vocabulary(lib, staged_base)

        base_docs = np.load(staged_base / "docid_unique.u32.npy", mmap_mode="r")
        base_offs = np.load(staged_base / "docid_offsets.i64.npy", mmap_mode="r")
        base_kids = np.load(staged_base / "docid_kw_ids.u32.npy", mmap_mode="r")
        stats = (ctypes.c_uint64 * 5)()
        rc = lib.build_unified_arrays(
            os.fsencode(str(asi_tsv)),
            ctypes.c_uint32(n_base),
            base_docs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            base_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            base_kids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_int64(len(base_docs)),
            os.fsencode(str(work_dir)),
            ctypes.c_int(threads),
            stats,
        )
        if rc != 0:
            raise RuntimeError(f"C++ build_unified_arrays failed with rc={rc}")

        ta_rows, ta_base_hits, n_new_kw, n_total_docs, n_total_pairs = (int(stats[i]) for i in range(5))
        _write_unified_keywords_parquet(staged_base, work_dir, local_out, n_base, n_new_kw)
        _write_csr_and_pairs_parquet(work_dir, local_out, n_total_docs, n_total_pairs)

        manifest: dict[str, object] = {
            "format_version": 1,
            "base_index": str(base_index),
            "asi_ta_listing_source": str(asi_tsv),
            "base_unique_keywords": n_base,
            "delta_ta_listing_keywords": n_new_kw,
            "unique_keywords": n_base + n_new_kw,
            "base_unique_docids": int(len(base_docs)),
            "delta_zero_kw_ta_docids": n_total_docs - int(len(base_docs)),
            "unique_docids": n_total_docs,
            "base_docid_keyword_pairs": int(base_offs[-1]),
            "ta_listing_input_rows": ta_rows,
            "ta_listing_base_vocab_rows": ta_base_hits,
            "unique_docid_keyword_pairs": n_total_pairs,
            "keywords_parquet_bytes": (local_out / "keywords.parquet").stat().st_size,
            "docid_keywords_parquet_bytes": (local_out / "docid_keywords.parquet").stat().st_size,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
        (local_out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        output_dir.mkdir(parents=True, exist_ok=True)
        for fname in COLUMNAR_INDEX_FILES:
            atomic_stream_copy_file(local_out / fname, output_dir / fname)
        return manifest
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-index", type=Path, required=True)
    parser.add_argument("--asi-tsv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--threads", type=int, default=64)
    args = parser.parse_args()
    manifest = build_unified_index(
        base_index=absolute_path(args.base_index),
        asi_tsv=absolute_path(args.asi_tsv),
        output_dir=absolute_path(args.output),
        work_root=absolute_path(args.work_root),
        threads=args.threads,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
