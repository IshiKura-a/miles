"""Build a dense 16-market float16 log-eCPM store aligned with SLMGRv3Part25 keyword IDs.

Compiles a C++17 + OpenMP worker to index the 265.1M SLMGRv3Part25 vocabulary in memory,
scans a multi-hundred-GiB Scope ``keyword_market_kpi_bid.tsv`` export in parallel across
64 threads, applies per-market 20-bin bid-bucket empirical priors, Bayesian smoothing
(alpha=100), 0.85 conservative discount on unexposed active-bid keywords, [p1, p99]
Winsorization, and dimensionless ``log(1 + ecpm_win / med_m)`` scaling, and writes a
``gr-keyword-ecpm-dense-v1`` directory.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import pyarrow as pa

from examples.experimental.generative_retriever.reward.keyword_ecpm_store import (
    KEYWORD_ECPM_FILES,
    write_keyword_ecpm_store,
)
from examples.experimental.generative_retriever.services.mapping_staging import (
    stage_local_mapping_dir,
)
from examples.experimental.generative_retriever.utils.paths import (
    absolute_path,
    atomic_stream_copy_file,
)

DEFAULT_MARKETS: tuple[str, ...] = (
    "en-us",
    "en-ca",
    "fr-ca",
    "en-gb",
    "en-au",
    "en-in",
    "de-de",
    "de-at",
    "de-ch",
    "fr-fr",
    "es-es",
    "nl-nl",
    "it-it",
    "ja-jp",
    "pt-br",
    "es-mx",
)

_CPP_SOURCE = r"""
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <omp.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

static inline bool is_ascii_punct_or_space(uint8_t c) {
    if (c <= 0x20) return true;
    if (c >= 0x21 && c <= 0x2F) return true;
    if (c >= 0x3A && c <= 0x40) return true;
    if (c >= 0x5B && c <= 0x60) return true;
    if (c >= 0x7B && c <= 0x7F) return true;
    return false;
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline bool clean_norm_hash128(
    const char* src,
    size_t len,
    uint64_t& out_h1,
    uint64_t& out_h2
) {
    if (len == 0) return false;
    char stack_buf[8192];
    std::vector<char> heap_buf;
    char* buf = stack_buf;
    if (len > sizeof(stack_buf)) {
        heap_buf.resize(len);
        buf = heap_buf.data();
    }

    size_t m = 0;
    bool prev_space = true;
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = static_cast<uint8_t>(src[i]);
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<uint8_t>(c + ('a' - 'A'));
        }
        if (is_ascii_punct_or_space(c)) {
            if (!prev_space) {
                buf[m++] = ' ';
                prev_space = true;
            }
        } else {
            buf[m++] = static_cast<char>(c);
            prev_space = false;
        }
    }
    if (m > 0 && buf[m - 1] == ' ') {
        --m;
    }
    if (m == 0) return false;

    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    size_t emitted = 0;
    size_t i = 0;
    while (i < m) {
        bool at_word_start = (i == 0) || (buf[i - 1] == ' ');
        if (at_word_start && i + 2 < m && buf[i] == 'n' && buf[i + 1] == 'n' &&
            buf[i + 2] >= '0' && buf[i + 2] <= '9') {
            i += 2;
        }
        uint8_t b = static_cast<uint8_t>(buf[i]);
        h1 ^= b;
        h1 *= 1099511628211ULL;
        h2 = mix64(h2 ^ (static_cast<uint64_t>(b) + 0x517cc1b727220a95ULL + (emitted << 6)));
        ++emitted;
        ++i;
    }
    if (emitted == 0) return false;
    out_h1 = h1 | 1ULL;
    out_h2 = h2;
    return true;
}

struct VocabIndex {
    uint64_t cap = 0;
    uint64_t mask = 0;
    uint32_t num_groups = 0;
    std::vector<uint64_t> h1;
    std::vector<uint64_t> h2;
    std::vector<uint32_t> gid;
};

static VocabIndex* g_vocab = nullptr;

static inline int32_t probe_vocab(const VocabIndex& v, uint64_t k1, uint64_t k2) {
    uint64_t pos = mix64(k1 ^ k2) & v.mask;
    while (true) {
        uint64_t cur = v.h1[pos];
        if (cur == 0ULL) return -1;
        if (cur == k1 && v.h2[pos] == k2) {
            return static_cast<int32_t>(v.gid[pos]);
        }
        pos = (pos + 1ULL) & v.mask;
    }
}

static inline uint64_t parse_u64_field(const char* p, const char* end) {
    while (p < end && *p == ' ') ++p;
    if (p >= end) return 0ULL;
    uint64_t val = 0ULL;
    auto res = std::from_chars(p, end, val);
    if (res.ec == std::errc()) return val;
    double dval = 0.0;
    auto dres = std::from_chars(p, end, dval);
    if (dres.ec == std::errc() && dval > 0.0) return static_cast<uint64_t>(std::llround(dval));
    return 0ULL;
}

static inline double parse_f64_field(const char* p, const char* end) {
    while (p < end && *p == ' ') ++p;
    if (p >= end) return 0.0;
    double val = 0.0;
    auto res = std::from_chars(p, end, val);
    if (res.ec == std::errc() && std::isfinite(val)) return val;
    return 0.0;
}

}  // namespace

extern "C" {

int init_vocab_index(uint64_t capacity_pow2) {
    if ((capacity_pow2 & (capacity_pow2 - 1ULL)) != 0ULL || capacity_pow2 < 1024ULL) {
        return -1;
    }
    delete g_vocab;
    g_vocab = new VocabIndex();
    g_vocab->cap = capacity_pow2;
    g_vocab->mask = capacity_pow2 - 1ULL;
    g_vocab->num_groups = 0;
    g_vocab->h1.assign(capacity_pow2, 0ULL);
    g_vocab->h2.assign(capacity_pow2, 0ULL);
    g_vocab->gid.assign(capacity_pow2, 0U);
    return 0;
}

int insert_arrow_chunk(
    const int64_t* offsets,
    const uint8_t* data,
    int64_t n_rows,
    int32_t* out_kid_to_gid
) {
    if (!g_vocab) return -1;
    VocabIndex& v = *g_vocab;
    const char* chars = reinterpret_cast<const char*>(data);
    for (int64_t i = 0; i < n_rows; ++i) {
        int64_t st = offsets[i];
        int64_t ed = offsets[i + 1];
        uint64_t k1 = 0, k2 = 0;
        if (ed <= st || !clean_norm_hash128(chars + st, static_cast<size_t>(ed - st), k1, k2)) {
            out_kid_to_gid[i] = -1;
            continue;
        }
        uint64_t pos = mix64(k1 ^ k2) & v.mask;
        while (true) {
            uint64_t cur = v.h1[pos];
            if (cur == 0ULL) {
                uint32_t new_id = v.num_groups++;
                v.h1[pos] = k1;
                v.h2[pos] = k2;
                v.gid[pos] = new_id;
                out_kid_to_gid[i] = static_cast<int32_t>(new_id);
                break;
            }
            if (cur == k1 && v.h2[pos] == k2) {
                out_kid_to_gid[i] = static_cast<int32_t>(v.gid[pos]);
                break;
            }
            pos = (pos + 1ULL) & v.mask;
        }
    }
    return static_cast<int>(v.num_groups);
}

void free_vocab_index() {
    delete g_vocab;
    g_vocab = nullptr;
}

int scan_kpi_tsv_parallel(
    const char* tsv_path,
    int num_markets,
    const char** market_codes,
    int col_mkt,
    int col_kw,
    int col_imprs,
    int col_rev,
    int col_act_list,
    int col_act_bid,
    int col_bid_p50,
    int col_cleansed,
    int num_Cols_min,
    uint64_t num_groups,
    uint64_t* acc_imprs,
    uint64_t* acc_rev_micro_usd,
    uint64_t* acc_bid_wsum_milli_cents,
    uint64_t* acc_act_bid_cnt,
    uint64_t* acc_act_list_cnt,
    uint64_t* out_market_total_rows,
    uint64_t* out_market_matched_rows,
    int num_threads
) {
    if (!g_vocab) return -1;
    int fd = ::open(tsv_path, O_RDONLY);
    if (fd < 0) return -2;
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return -3;
    }
    const int64_t file_size = st.st_size;
    char hdr_buf[65536];
    ssize_t hdr_n = ::pread(fd, hdr_buf, sizeof(hdr_buf), 0);
    if (hdr_n <= 0) {
        ::close(fd);
        return -4;
    }
    const char* nl = static_cast<const char*>(std::memchr(hdr_buf, '\n', static_cast<size_t>(hdr_n)));
    if (!nl) {
        ::close(fd);
        return -5;
    }
    const int64_t data_start = (nl - hdr_buf) + 1;
    if (data_start >= file_size) {
        ::close(fd);
        return 0;
    }

    auto find_next_nl = [&](int64_t pos) -> int64_t {
        if (pos <= data_start) return data_start;
        if (pos >= file_size) return file_size;
        char probe[65536];
        int64_t cur = pos;
        while (cur < file_size) {
            size_t to_read = static_cast<size_t>(std::min<int64_t>(sizeof(probe), file_size - cur));
            ssize_t r = ::pread(fd, probe, to_read, cur);
            if (r <= 0) return file_size;
            const char* p = static_cast<const char*>(std::memchr(probe, '\n', static_cast<size_t>(r)));
            if (p) return cur + (p - probe) + 1;
            cur += r;
        }
        return file_size;
    };

    std::vector<int64_t> bounds(num_threads + 1, data_start);
    bounds[num_threads] = file_size;
    int64_t span = file_size - data_start;
    for (int t = 1; t < num_threads; ++t) {
        bounds[t] = find_next_nl(data_start + (span * t) / num_threads);
    }

    std::vector<size_t> mkt_lens(num_markets);
    for (int m = 0; m < num_markets; ++m) {
        mkt_lens[m] = std::strlen(market_codes[m]);
    }

    const VocabIndex& vocab = *g_vocab;
    int err_code = 0;

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = omp_get_thread_num();
        int64_t st_off = bounds[tid];
        int64_t ed_off = bounds[tid + 1];
        std::vector<uint64_t> local_tot(num_markets, 0ULL);
        std::vector<uint64_t> local_hit(num_markets, 0ULL);

        if (st_off < ed_off) {
            const size_t CHUNK = 16ULL * 1024ULL * 1024ULL;
            std::vector<char> buf(CHUNK + 65536ULL);
            size_t carry = 0;
            int64_t pos = st_off;
            const char* f_starts[32];
            const char* f_ends[32];

            while (pos < ed_off || carry > 0) {
                size_t read_n = 0;
                if (pos < ed_off) {
                    size_t want = static_cast<size_t>(std::min<int64_t>(CHUNK, ed_off - pos));
                    ssize_t r = ::pread(fd, buf.data() + carry, want, pos);
                    if (r < 0) {
                        #pragma omp atomic write
                        err_code = -6;
                        break;
                    }
                    read_n = static_cast<size_t>(r);
                    pos += read_n;
                }
                size_t valid = carry + read_n;
                size_t line_st = 0;
                while (line_st < valid) {
                    const char* nl_ptr = static_cast<const char*>(
                        std::memchr(buf.data() + line_st, '\n', valid - line_st)
                    );
                    const char* line_end = nullptr;
                    size_t next_st = 0;
                    if (nl_ptr) {
                        line_end = nl_ptr;
                        next_st = static_cast<size_t>(nl_ptr - buf.data()) + 1;
                    } else if (pos >= ed_off) {
                        line_end = buf.data() + valid;
                        next_st = valid;
                    } else {
                        break;
                    }
                    const char* line_p = buf.data() + line_st;
                    if (line_end > line_p && *(line_end - 1) == '\r') {
                        --line_end;
                    }
                    if (line_end > line_p) {
                        int ncols = 0;
                        const char* cur = line_p;
                        while (ncols < 32) {
                            const char* tab = static_cast<const char*>(
                                std::memchr(cur, '\t', static_cast<size_t>(line_end - cur))
                            );
                            f_starts[ncols] = cur;
                            if (!tab) {
                                f_ends[ncols] = line_end;
                                ++ncols;
                                break;
                            }
                            f_ends[ncols] = tab;
                            ++ncols;
                            cur = tab + 1;
                        }
                        if (ncols >= num_Cols_min) {
                            size_t ml = static_cast<size_t>(f_ends[col_mkt] - f_starts[col_mkt]);
                            int m_idx = -1;
                            for (int m = 0; m < num_markets; ++m) {
                                if (ml == mkt_lens[m] && std::memcmp(f_starts[col_mkt], market_codes[m], ml) == 0) {
                                    m_idx = m;
                                    break;
                                }
                            }
                            if (m_idx >= 0) {
                                local_tot[m_idx]++;
                                int32_t gid = -1;
                                uint64_t k1 = 0, k2 = 0;
                                size_t kw_len = static_cast<size_t>(f_ends[col_kw] - f_starts[col_kw]);
                                if (kw_len > 0 && clean_norm_hash128(f_starts[col_kw], kw_len, k1, k2)) {
                                    gid = probe_vocab(vocab, k1, k2);
                                }
                                if (gid < 0 && col_cleansed >= 0 && col_cleansed < ncols) {
                                    size_t cl_len = static_cast<size_t>(f_ends[col_cleansed] - f_starts[col_cleansed]);
                                    if (cl_len > 0 && clean_norm_hash128(f_starts[col_cleansed], cl_len, k1, k2)) {
                                        gid = probe_vocab(vocab, k1, k2);
                                    }
                                }
                                if (gid >= 0) {
                                    local_hit[m_idx]++;
                                    uint64_t imprs = parse_u64_field(f_starts[col_imprs], f_ends[col_imprs]);
                                    double rev_usd = parse_f64_field(f_starts[col_rev], f_ends[col_rev]);
                                    uint64_t act_list = parse_u64_field(f_starts[col_act_list], f_ends[col_act_list]);
                                    uint64_t act_bid = parse_u64_field(f_starts[col_act_bid], f_ends[col_act_bid]);
                                    double bid_p50 = parse_f64_field(f_starts[col_bid_p50], f_ends[col_bid_p50]);

                                    uint64_t cell = static_cast<uint64_t>(m_idx) * num_groups + static_cast<uint64_t>(gid);
                                    if (imprs > 0ULL) {
                                        __atomic_fetch_add(&acc_imprs[cell], imprs, __ATOMIC_RELAXED);
                                    }
                                    if (rev_usd > 0.0) {
                                        uint64_t rev_micro = static_cast<uint64_t>(std::llround(rev_usd * 1.0e6));
                                        if (rev_micro > 0ULL) {
                                            __atomic_fetch_add(&acc_rev_micro_usd[cell], rev_micro, __ATOMIC_RELAXED);
                                        }
                                    }
                                    if (act_list > 0ULL) {
                                        __atomic_fetch_add(&acc_act_list_cnt[cell], act_list, __ATOMIC_RELAXED);
                                    }
                                    if (act_bid > 0ULL && bid_p50 > 0.0) {
                                        uint64_t wbid = static_cast<uint64_t>(std::llround(bid_p50 * 100.0 * static_cast<double>(act_bid)));
                                        __atomic_fetch_add(&acc_act_bid_cnt[cell], act_bid, __ATOMIC_RELAXED);
                                        if (wbid > 0ULL) {
                                            __atomic_fetch_add(&acc_bid_wsum_milli_cents[cell], wbid, __ATOMIC_RELAXED);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    line_st = next_st;
                }
                carry = valid - line_st;
                if (carry > 0 && line_st > 0) {
                    std::memmove(buf.data(), buf.data() + line_st, carry);
                }
                if (carry > 65536ULL) {
                    carry = 0;
                }
            }
        }

        #pragma omp critical
        {
            for (int m = 0; m < num_markets; ++m) {
                out_market_total_rows[m] += local_tot[m];
                out_market_matched_rows[m] += local_hit[m];
            }
        }
    }

    ::close(fd);
    return err_code;
}

void scatter_groups_to_kids_parallel(
    const uint16_t* group_v_u16,
    const int32_t* kid_to_gid,
    int num_markets,
    uint64_t num_groups,
    uint64_t num_kids,
    uint16_t* out_v_u16,
    int num_threads
) {
    for (int m = 0; m < num_markets; ++m) {
        const uint16_t* src_m = group_v_u16 + static_cast<uint64_t>(m) * num_groups;
        uint16_t* dst_m = out_v_u16 + static_cast<uint64_t>(m) * num_kids;
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (uint64_t k = 0; k < num_kids; ++k) {
            int32_t g = kid_to_gid[k];
            dst_m[k] = (g >= 0) ? src_m[g] : 0U;
        }
    }
}

}  // extern "C"
"""


def _compile_worker_so(work_dir: Path) -> ctypes.CDLL:
    cpp_path = work_dir / "ecpm_builder_worker.cpp"
    so_path = work_dir / "ecpm_builder_worker.so"
    cpp_path.write_text(_CPP_SOURCE, encoding="utf-8")
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-fopenmp",
            "-shared",
            "-fPIC",
            str(cpp_path),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.init_vocab_index.argtypes = [ctypes.c_uint64]
    lib.init_vocab_index.restype = ctypes.c_int
    lib.insert_arrow_chunk.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.insert_arrow_chunk.restype = ctypes.c_int
    lib.free_vocab_index.argtypes = []
    lib.free_vocab_index.restype = None
    lib.scan_kpi_tsv_parallel.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
    ]
    lib.scan_kpi_tsv_parallel.restype = ctypes.c_int
    lib.scatter_groups_to_kids_parallel.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
    ]
    lib.scatter_groups_to_kids_parallel.restype = None
    return lib


def _next_pow2_for_load(num_items: int, max_load_factor: float = 0.55) -> int:
    need = max(1024, int(math.ceil(num_items / max_load_factor)))
    cap = 1024
    while cap < need:
        cap <<= 1
    return cap


def _parse_tsv_header(tsv_path: Path) -> dict[str, int]:
    with tsv_path.open("rb") as f:
        header_line = f.readline().decode("utf-8").rstrip("\r\n")
    cols = header_line.split("\t")
    return {name.strip(): idx for idx, name in enumerate(cols)}


def compute_market_log_values(
    *,
    imprs_u64: np.ndarray,
    rev_micro_u64: np.ndarray,
    bid_wsum_milli_u64: np.ndarray,
    act_bid_cnt_u64: np.ndarray,
    act_list_cnt_u64: np.ndarray,
    alpha: float,
    num_bid_buckets: int,
    unexposed_discount: float,
    winsorize_low: float,
    winsorize_high: float,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Compute smoothed, Winsorized dimensionless ``v = log(1 + ecpm_win / med_m)`` for one market."""
    n_groups = int(imprs_u64.shape[0])
    exposed_mask = imprs_u64 > 0
    unexposed_active_mask = (~exposed_mask) & (act_list_cnt_u64 > 0)
    monetizable_mask = exposed_mask | unexposed_active_mask

    total_imprs = int(np.sum(imprs_u64))
    total_rev_usd = float(np.sum(rev_micro_u64, dtype=np.float64)) * 1.0e-6
    if total_imprs <= 0 or total_rev_usd <= 0.0:
        raise ValueError(f"Market has zero realized impressions ({total_imprs}) or revenue ({total_rev_usd})")
    market_prior_ecpm = 1000.0 * total_rev_usd / float(total_imprs)

    has_bid_mask = (act_bid_cnt_u64 > 0) & (bid_wsum_milli_u64 > 0)
    prior_per_group = np.full(n_groups, market_prior_ecpm, dtype=np.float64)
    n_bid_groups = int(np.sum(has_bid_mask))
    bucket_priors_list: list[float] = []

    if n_bid_groups >= 2000 and num_bid_buckets > 1:
        bid_vals = (
            bid_wsum_milli_u64[has_bid_mask].astype(np.float64)
            / (100.0 * act_bid_cnt_u64[has_bid_mask].astype(np.float64))
        )
        edges = np.unique(np.quantile(bid_vals, np.linspace(0.0, 1.0, num_bid_buckets + 1)))
        if edges.size >= 3:
            inner_edges = edges[1:-1]
            b_idx = np.searchsorted(inner_edges, bid_vals, side="right")
            n_bins = int(inner_edges.size + 1)
            bin_imprs = np.bincount(b_idx, weights=imprs_u64[has_bid_mask].astype(np.float64), minlength=n_bins)
            bin_rev = (
                np.bincount(b_idx, weights=rev_micro_u64[has_bid_mask].astype(np.float64), minlength=n_bins)
                * 1.0e-6
            )
            bin_priors = np.where(
                bin_imprs >= 1000.0,
                1000.0 * bin_rev / np.maximum(bin_imprs, 1.0),
                market_prior_ecpm,
            )
            bin_priors = np.where(bin_priors > 0.0, bin_priors, market_prior_ecpm)
            prior_per_group[has_bid_mask] = bin_priors[b_idx]
            bucket_priors_list = [round(float(x), 4) for x in bin_priors.tolist()]

    ecpm = np.zeros(n_groups, dtype=np.float64)
    if bool(np.any(exposed_mask)):
        exp_imprs = imprs_u64[exposed_mask].astype(np.float64)
        exp_rev = rev_micro_u64[exposed_mask].astype(np.float64) * 1.0e-6
        ecpm[exposed_mask] = (1000.0 * exp_rev + alpha * prior_per_group[exposed_mask]) / (exp_imprs + alpha)
    if bool(np.any(unexposed_active_mask)):
        ecpm[unexposed_active_mask] = unexposed_discount * prior_per_group[unexposed_active_mask]

    mon_ecpm = ecpm[monetizable_mask]
    if mon_ecpm.size == 0:
        raise ValueError("Market has zero monetizable keyword groups")
    lo_val, hi_val = np.quantile(mon_ecpm, [winsorize_low, winsorize_high])
    lo_val = max(float(lo_val), 1.0e-6)
    hi_val = max(float(hi_val), lo_val)
    ecpm_win = np.clip(mon_ecpm, lo_val, hi_val)
    med_ecpm = max(float(np.median(ecpm_win)), 1.0e-6)

    v_mon = np.log1p(ecpm_win / med_ecpm)
    med_v = float(np.median(v_mon))
    v_f16 = np.zeros(n_groups, dtype=np.float16)
    v_f16[monetizable_mask] = np.maximum(v_mon.astype(np.float16), np.float16(1.0e-4))

    stats: dict[str, Any] = {
        "total_imprs": total_imprs,
        "total_rev_usd": round(total_rev_usd, 2),
        "market_prior_ecpm": round(market_prior_ecpm, 4),
        "tier1_exposed_groups": int(np.sum(exposed_mask)),
        "tier2_unexposed_active_groups": int(np.sum(unexposed_active_mask)),
        "tier3_dead_groups": int(n_groups - int(np.sum(monetizable_mask))),
        "ecpm_win_p1": round(lo_val, 4),
        "ecpm_win_p50": round(med_ecpm, 4),
        "ecpm_win_p99": round(hi_val, 4),
        "median_v": round(med_v, 6),
        "num_bid_buckets_effective": len(bucket_priors_list) or 1,
        "bucket_priors": bucket_priors_list,
    }
    return v_f16, med_v, stats


def build_keyword_ecpm_index(
    *,
    kpi_tsv: Path,
    mapping_dir: Path,
    output_dir: Path,
    markets: tuple[str, ...] = DEFAULT_MARKETS,
    alpha: float = 100.0,
    num_bid_buckets: int = 20,
    unexposed_discount: float = 0.85,
    winsorize_low: float = 0.01,
    winsorize_high: float = 0.99,
    num_threads: int = 64,
) -> dict[str, Any]:
    t_start = time.monotonic()
    staged_map = stage_local_mapping_dir(mapping_dir)
    arrow_path = staged_map / "keywords_only.arrow"
    if not arrow_path.is_file():
        raise FileNotFoundError(f"Missing staged keywords_only.arrow: {arrow_path}")

    header_map = _parse_tsv_header(kpi_tsv)
    required_cols = (
        "Market",
        "Keyword",
        "Imprs",
        "RevenueUSD_ClicksXAmount",
        "ActiveListingCnt",
        "ActiveBidListingCnt",
        "ActiveBidCentsP50",
    )
    for cname in required_cols:
        if cname not in header_map:
            raise KeyError(f"Missing required column {cname!r} in {kpi_tsv}: {list(header_map)}")
    col_cleansed = header_map.get("CleansedKeyword", -1)
    min_cols = max(header_map[c] for c in required_cols) + 1

    norm_markets = tuple(m.strip().lower() for m in markets)
    num_markets = len(norm_markets)

    with tempfile.TemporaryDirectory(prefix="gr_ecpm_build_") as tmp_work_str:
        tmp_work = Path(tmp_work_str)
        lib = _compile_worker_so(tmp_work)
        try:
            mmap_arrow = pa.memory_map(str(arrow_path), "r")
            kw_col = pa.ipc.open_file(mmap_arrow).read_all().column("keyword")
            num_kids = len(kw_col)
            cap = _next_pow2_for_load(num_kids)
            print(
                f"[1/4] Indexing {num_kids:,} SLMGR keywords into hash table (cap={cap:,}) ...",
                flush=True,
            )
            if lib.init_vocab_index(ctypes.c_uint64(cap)) != 0:
                raise RuntimeError("Failed to initialize C++ vocabulary hash table")

            kid_to_gid = np.empty(num_kids, dtype=np.int32)
            row_cursor = 0
            num_groups = 0
            for chunk in kw_col.chunks:
                n_c = len(chunk)
                if n_c == 0:
                    continue
                bufs = chunk.buffers()
                offs_arr = np.frombuffer(bufs[1], dtype=np.int64, count=n_c + 1)
                data_buf = bufs[2]
                data_arr = (
                    np.frombuffer(data_buf, dtype=np.uint8)
                    if data_buf is not None and len(data_buf) > 0
                    else np.zeros(1, dtype=np.uint8)
                )
                out_slice = kid_to_gid[row_cursor : row_cursor + n_c]
                res = lib.insert_arrow_chunk(
                    offs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    data_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_int64(n_c),
                    out_slice.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
                if res < 0:
                    raise RuntimeError(f"insert_arrow_chunk failed with code {res}")
                num_groups = res
                row_cursor += n_c
            print(
                f"      Indexed {num_kids:,} keywords -> {num_groups:,} normalized equivalence groups "
                f"in {time.monotonic() - t_start:.1f}s",
                flush=True,
            )

            t_scan = time.monotonic()
            total_cells = num_markets * num_groups
            acc_imprs = np.zeros(total_cells, dtype=np.uint64)
            acc_rev_micro = np.zeros(total_cells, dtype=np.uint64)
            acc_bid_wsum = np.zeros(total_cells, dtype=np.uint64)
            acc_act_bid = np.zeros(total_cells, dtype=np.uint64)
            acc_act_list = np.zeros(total_cells, dtype=np.uint64)
            mkt_tot_rows = np.zeros(num_markets, dtype=np.uint64)
            mkt_hit_rows = np.zeros(num_markets, dtype=np.uint64)

            c_mkts = (ctypes.c_char_p * num_markets)(*(m.encode("utf-8") for m in norm_markets))
            print(
                f"[2/4] Scanning {kpi_tsv} ({kpi_tsv.stat().st_size / (1024**3):.2f} GiB) "
                f"with {num_threads} OpenMP threads ...",
                flush=True,
            )
            rc = lib.scan_kpi_tsv_parallel(
                os.fspath(kpi_tsv).encode("utf-8"),
                ctypes.c_int(num_markets),
                c_mkts,
                ctypes.c_int(header_map["Market"]),
                ctypes.c_int(header_map["Keyword"]),
                ctypes.c_int(header_map["Imprs"]),
                ctypes.c_int(header_map["RevenueUSD_ClicksXAmount"]),
                ctypes.c_int(header_map["ActiveListingCnt"]),
                ctypes.c_int(header_map["ActiveBidListingCnt"]),
                ctypes.c_int(header_map["ActiveBidCentsP50"]),
                ctypes.c_int(col_cleansed),
                ctypes.c_int(min_cols),
                ctypes.c_uint64(num_groups),
                acc_imprs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                acc_rev_micro.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                acc_bid_wsum.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                acc_act_bid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                acc_act_list.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                mkt_tot_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                mkt_hit_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_int(num_threads),
            )
            if rc != 0:
                raise RuntimeError(f"scan_kpi_tsv_parallel failed with code {rc}")
            print(f"      Finished scanning TSV in {time.monotonic() - t_scan:.1f}s", flush=True)
            lib.free_vocab_index()

            print("[3/4] Computing per-market 20-bucket priors, smoothing, and log-eCPM ...", flush=True)
            group_v_f16 = np.zeros((num_markets, num_groups), dtype=np.float16)
            medians_v: list[float] = []
            per_market_meta: dict[str, Any] = {}
            for m_idx, m_code in enumerate(norm_markets):
                sl = slice(m_idx * num_groups, (m_idx + 1) * num_groups)
                v_m, med_v, m_stats = compute_market_log_values(
                    imprs_u64=acc_imprs[sl],
                    rev_micro_u64=acc_rev_micro[sl],
                    bid_wsum_milli_u64=acc_bid_wsum[sl],
                    act_bid_cnt_u64=acc_act_bid[sl],
                    act_list_cnt_u64=acc_act_list[sl],
                    alpha=alpha,
                    num_bid_buckets=num_bid_buckets,
                    unexposed_discount=unexposed_discount,
                    winsorize_low=winsorize_low,
                    winsorize_high=winsorize_high,
                )
                m_stats["tsv_rows"] = int(mkt_tot_rows[m_idx])
                m_stats["tsv_matched_rows"] = int(mkt_hit_rows[m_idx])
                group_v_f16[m_idx] = v_m
                medians_v.append(med_v)
                per_market_meta[m_code.upper()] = m_stats
                print(
                    f"      {m_code.upper():6s}: tsv_rows={m_stats['tsv_rows']:11,d} "
                    f"tier1_exp={m_stats['tier1_exposed_groups']:10,d} "
                    f"tier2_bid={m_stats['tier2_unexposed_active_groups']:10,d} "
                    f"prior=${m_stats['market_prior_ecpm']:7.2f} "
                    f"p50=${m_stats['ecpm_win_p50']:7.2f} p99=${m_stats['ecpm_win_p99']:8.2f}",
                    flush=True,
                )

            del acc_imprs, acc_rev_micro, acc_bid_wsum, acc_act_bid, acc_act_list

            print("[4/4] Scattering group values to 265.1M keyword IDs and writing store ...", flush=True)
            local_stage_out = Path(tempfile.gettempdir()) / f"gr_keyword_ecpm_{output_dir.name}"
            local_stage_out.mkdir(parents=True, exist_ok=True)
            out_v_f16 = np.empty((num_markets, num_kids), dtype=np.float16)
            lib.scatter_groups_to_kids_parallel(
                group_v_f16.view(np.uint16).ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                kid_to_gid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int(num_markets),
                ctypes.c_uint64(num_groups),
                ctypes.c_uint64(num_kids),
                out_v_f16.view(np.uint16).ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.c_int(num_threads),
            )
            extra_meta: dict[str, object] = {
                "source_kpi_tsv": str(kpi_tsv),
                "alpha": alpha,
                "num_bid_buckets": num_bid_buckets,
                "unexposed_discount": unexposed_discount,
                "winsorize_low": winsorize_low,
                "winsorize_high": winsorize_high,
                "num_normalized_groups": num_groups,
                "per_market_stats": per_market_meta,
            }
            write_keyword_ecpm_store(
                local_stage_out,
                v_f16=out_v_f16,
                markets=[m.upper() for m in norm_markets],
                market_median_v=medians_v,
                mapping_name=mapping_dir.name,
                extra_meta=extra_meta,
            )
            if output_dir.resolve() != local_stage_out.resolve():
                output_dir.mkdir(parents=True, exist_ok=True)
                for fname in KEYWORD_ECPM_FILES:
                    atomic_stream_copy_file(local_stage_out / fname, output_dir / fname)
                (local_stage_out / ".staged_keyword_ecpm_v1_ok").write_text(
                    str(output_dir.resolve()),
                    encoding="utf-8",
                )
            print(
                f"Done! Built keyword eCPM store -> {output_dir} (local cache: {local_stage_out}) "
                f"in {time.monotonic() - t_start:.1f}s",
                flush=True,
            )
            return extra_meta
        finally:
            lib.free_vocab_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kpi-tsv", required=True, help="Local staged keyword_market_kpi_bid.tsv path")
    parser.add_argument("--mapping-dir", required=True, help="SLMGRv3Part25 columnar index directory")
    parser.add_argument("--output", required=True, help="Output directory for gr-keyword-ecpm-dense-v1")
    parser.add_argument("--markets", default=",".join(DEFAULT_MARKETS))
    parser.add_argument("--alpha", type=float, default=100.0)
    parser.add_argument("--num-bid-buckets", type=int, default=20)
    parser.add_argument("--unexposed-discount", type=float, default=0.85)
    parser.add_argument("--winsorize-low", type=float, default=0.01)
    parser.add_argument("--winsorize-high", type=float, default=0.99)
    parser.add_argument("--num-threads", type=int, default=64)
    args = parser.parse_args()

    kpi_path = absolute_path(os.path.expandvars(args.kpi_tsv))
    map_path = absolute_path(os.path.expandvars(args.mapping_dir))
    out_path = absolute_path(os.path.expandvars(args.output))
    mkts = tuple(m.strip().lower() for m in args.markets.split(",") if m.strip())
    build_keyword_ecpm_index(
        kpi_tsv=kpi_path,
        mapping_dir=map_path,
        output_dir=out_path,
        markets=mkts,
        alpha=args.alpha,
        num_bid_buckets=args.num_bid_buckets,
        unexposed_discount=args.unexposed_discount,
        winsorize_low=args.winsorize_low,
        winsorize_high=args.winsorize_high,
        num_threads=args.num_threads,
    )


if __name__ == "__main__":
    main()
