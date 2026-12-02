"""Run resumable baseline or policy good-count evaluation through two HTTP services."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np

from examples.experimental.generative_retriever.reward.relevance_reward import (
    DEFAULT_EVAL_BATCH_SIZE,
    DEFAULT_EVAL_GROUP_SIZE,
    MAX_DOCIDS_PER_QUERY,
    MAX_EVAL_BATCH_SIZE,
    PM_THRESHOLD,
    SM_THRESHOLD,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _index_rows(rows: list[dict[str, Any]], *, source: Path) -> dict[str, dict[str, Any]]:
    indexed = {}
    for row in rows:
        query = row.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Invalid query in {source}")
        if query in indexed:
            raise ValueError(f"Duplicate query {query!r} in {source}")
        indexed[query] = row
    return indexed


def _generate(client: httpx.Client, url: str, queries: list[str]) -> list[dict[str, Any]]:
    response = client.post(url, json={"queries": queries})
    response.raise_for_status()
    results = response.json().get("results")
    if not isinstance(results, list) or len(results) != len(queries):
        raise ValueError("Policy generation service returned an invalid result count")
    return results


def _score(
    client: httpx.Client,
    url: str,
    queries: list[str],
    generated: list[dict[str, Any]],
    *,
    markets: list[str] | None = None,
    docids_per_query: int = DEFAULT_EVAL_GROUP_SIZE,
) -> list[dict[str, Any]]:
    if markets is not None and len(markets) != len(queries):
        raise ValueError("markets count must match queries count")
    samples = []
    for idx, (query, result) in enumerate(zip(queries, generated, strict=True)):
        if result.get("query") != query:
            raise ValueError("Policy generation service changed query ordering")
        rows = result.get("docids")
        if not isinstance(rows, list) or len(rows) != docids_per_query:
            raise ValueError(f"Policy generation service must return {docids_per_query} doc IDs")
        sample_payload: dict[str, Any] = {
            "query": query,
            "docids": [row["positional_docid"] for row in rows],
        }
        if markets is not None:
            sample_payload["market"] = markets[idx]
        samples.append(sample_payload)
    response = client.post(url, json={"samples": samples})
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Good-count service must return a JSON object")
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != len(samples):
        raise ValueError("Good-count service returned an invalid result count")
    version, model = payload.get("mapping_version"), payload.get("relevance_model")
    if not isinstance(version, str) or not version or not isinstance(model, str) or not model:
        raise ValueError("Good-count service returned invalid scoring provenance")
    allow_empty_scores = markets is not None
    for query, result in zip(queries, results, strict=True):
        if not isinstance(result, dict) or result.get("query") != query:
            raise ValueError("Good-count service changed query ordering")
        scores = result.get("keyword_scores")
        if (
            not isinstance(scores, list)
            or (not allow_empty_scores and not scores)
            or result.get("keyword_count") != len(scores)
        ):
            raise ValueError("Good-count service returned invalid keyword scores")
        by_keyword = {}
        for row in scores:
            if not isinstance(row, dict):
                raise ValueError("Good-count service returned an invalid keyword score")
            keyword = row.get("keyword")
            pm, sm = row.get("pm_score"), row.get("sm_score")
            if (
                not isinstance(keyword, str) or not keyword.strip() or keyword in by_keyword
                or any(
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0 <= value <= 1
                    for value in (pm, sm)
                )
            ):
                raise ValueError("Good-count service returned duplicate or invalid keyword scores")
            by_keyword[keyword] = (pm, sm)
        for head, column, threshold in (("pm", 0, PM_THRESHOLD), ("sm", 1, SM_THRESHOLD)):
            keywords = result.get(f"{head}_keywords")
            expected = {
                keyword for keyword, scores in by_keyword.items() if scores[column] >= threshold
            }
            if (
                not isinstance(keywords, list)
                or any(not isinstance(keyword, str) for keyword in keywords)
                or len(keywords) != len(expected)
                or set(keywords) != expected
            ):
                raise ValueError(f"Good-count service returned invalid {head.upper()} keywords")
    return [
        {**result, "mapping_version": version, "relevance_model": model}
        for result in results
    ]


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _head_metrics(
    rows: list[dict[str, Any]],
    baseline_by_query: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    def _passes(item: dict[str, Any], mode: str) -> bool:
        if mode == "pm":
            return float(item["pm_score"]) >= PM_THRESHOLD
        if mode == "sm":
            return float(item["sm_score"]) >= SM_THRESHOLD
        return float(item["pm_score"]) >= PM_THRESHOLD or float(item["sm_score"]) >= SM_THRESHOLD

    overall: dict[str, Any] = {}
    unique: dict[str, Any] = {}
    u_kw_counts: list[int] = []
    u_kw_rates: list[float] = []
    if baseline_by_query is not None:
        for row in rows:
            p_all = {k["keyword"] for k in row["keyword_scores"]}
            b_all = {k["keyword"] for k in baseline_by_query[row["query"]]["keyword_scores"]}
            p_n = len(p_all)
            u_n = len(p_all - b_all)
            u_kw_counts.append(u_n)
            u_kw_rates.append((u_n / p_n) if p_n > 0 else 0.0)
    for mode in ("pm", "sm", "pm_or_sm"):
        p_counts, p_qgood, p_kwgood = [], [], []
        b_counts, b_qgood, b_kwgood = [], [], []
        u_counts, u_qgood, u_kwgood, u_only_kwgood = [], [], [], []
        for row in rows:
            p_scores = row["keyword_scores"]
            p_all = {k["keyword"] for k in p_scores}
            p_set = {k["keyword"] for k in p_scores if _passes(k, mode)}
            p_n = len(p_scores)
            p_c = len(p_set)
            p_counts.append(p_c)
            p_qgood.append(1.0 if p_c > 0 else 0.0)
            p_kwgood.append((p_c / p_n) if p_n > 0 else 0.0)
            if baseline_by_query is not None:
                b_row = baseline_by_query[row["query"]]
                b_scores = b_row["keyword_scores"]
                b_all = {k["keyword"] for k in b_scores}
                b_set = {k["keyword"] for k in b_scores if _passes(k, mode)}
                b_n = len(b_scores)
                b_c = len(b_set)
                b_counts.append(b_c)
                b_qgood.append(1.0 if b_c > 0 else 0.0)
                b_kwgood.append((b_c / b_n) if b_n > 0 else 0.0)
                u_c = len(p_set - b_set)
                u_all_n = len(p_all - b_all)
                u_counts.append(u_c)
                u_qgood.append(1.0 if u_c > 0 else 0.0)
                u_kwgood.append((u_c / p_n) if p_n > 0 else 0.0)
                u_only_kwgood.append((len(p_set - b_all) / u_all_n) if u_all_n > 0 else 0.0)
        entry: dict[str, Any] = {
            "policy_good_density": float(np.mean(p_counts)),
            "policy_query_good_rate": float(np.mean(p_qgood)),
            "policy_keyword_good_rate": float(np.mean(p_kwgood)),
        }
        if baseline_by_query is not None:
            entry = {
                "baseline_good_density": float(np.mean(b_counts)),
                "baseline_query_good_rate": float(np.mean(b_qgood)),
                "baseline_keyword_good_rate": float(np.mean(b_kwgood)),
                **entry,
            }
            unique[mode] = {
                "unique_good_density": float(np.mean(u_counts)),
                "unique_query_good_rate": float(np.mean(u_qgood)),
                "unique_keyword_good_rate": float(np.mean(u_kwgood)),
                "unique_only_keyword_good_rate": float(np.mean(u_only_kwgood)),
            }
        overall[mode] = entry
    return {
        "policy_keywords_per_query": float(np.mean([len(r["keyword_scores"]) for r in rows])),
        **(
            {
                "baseline_keywords_per_query": float(
                    np.mean([len(baseline_by_query[r["query"]]["keyword_scores"]) for r in rows])
                ),
                "unique_keywords_per_query": float(np.mean(u_kw_counts)),
                "unique_keyword_rate": float(np.mean(u_kw_rates)),
            }
            if baseline_by_query is not None
            else {}
        ),
        "overall_quality": overall,
        **({"unique_gain": unique} if baseline_by_query is not None else {}),
    }


def _summary(
    path: Path,
    baseline_by_query: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    rows = _read_jsonl(path)
    if not rows:
        raise ValueError("Cannot summarize an empty good-count evaluation")
    counts = np.asarray([row["good_count"] for row in rows], dtype=np.float64)
    median, p10, p90, p95, p99 = np.quantile(counts, [0.50, 0.10, 0.90, 0.95, 0.99])
    summary = {
        "queries": len(rows),
        "empty_keyword_queries": sum(1 for row in rows if not row["keyword_scores"]),
        "good_count_total": int(np.sum(counts)),
        "zero_fraction": float(np.mean(counts == 0)),
        "mean": float(np.mean(counts)),
        "median": float(median),
        "p10": float(p10),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "max": int(np.max(counts)),
    }
    for head in ("pm", "sm"):
        values = np.asarray([row[f"{head}_good_count"] for row in rows], dtype=np.float64)
        summary[f"{head}_good_density"] = float(np.mean(values))
        summary[f"{head}_good_rate"] = float(np.mean(values > 0))
    summary.update(_head_metrics(rows, baseline_by_query))
    return summary


def format_summary_table(summary: dict[str, Any]) -> str:
    lines = [
        (
            f"Queries: {summary['queries']} | "
            f"Baseline #KW/Q: {summary.get('baseline_keywords_per_query', 0.0):.2f} | "
            f"Policy #KW/Q: {summary.get('policy_keywords_per_query', 0.0):.2f} | "
            f"Unique #KW/Q: {summary.get('unique_keywords_per_query', 0.0):.2f} "
            f"({summary.get('unique_keyword_rate', 0.0) * 100.0:.2f}%)"
        ),
        "",
        "=== (a) Overall Generation Quality (Baseline -> Policy) ===",
    ]
    overall = summary.get("overall_quality", {})
    for label, mode in (
        ("PM >= 0.58", "pm"),
        ("SM >= 0.82", "sm"),
        ("PM >= 0.58 or SM >= 0.82", "pm_or_sm"),
    ):
        entry = overall.get(mode, {})
        bgd = float(entry.get("baseline_good_density", 0.0))
        pgd = float(entry.get("policy_good_density", 0.0))
        bqg = float(entry.get("baseline_query_good_rate", 0.0)) * 100.0
        pqg = float(entry.get("policy_query_good_rate", 0.0)) * 100.0
        bkg = float(entry.get("baseline_keyword_good_rate", 0.0)) * 100.0
        pkg = float(entry.get("policy_keyword_good_rate", 0.0)) * 100.0
        lines.append(
            f"{label:26s} | "
            f"Good Density: {bgd:.2f} -> {pgd:.2f} ({pgd - bgd:+.2f}) | "
            f"Query Good Rate: {bqg:.2f}% -> {pqg:.2f}% ({pqg - bqg:+.2f}%) | "
            f"Keyword Good Rate: {bkg:.2f}% -> {pkg:.2f}% ({pkg - bkg:+.2f}%)"
        )
    lines.extend(["", "=== (b) Policy Unique Gain (Good & Not in Baseline Set) ==="])
    unique = summary.get("unique_gain", {})
    for label, mode in (
        ("PM >= 0.58", "pm"),
        ("SM >= 0.82", "sm"),
        ("PM >= 0.58 or SM >= 0.82", "pm_or_sm"),
    ):
        entry = unique.get(mode, {})
        ugd = float(entry.get("unique_good_density", 0.0))
        uqg = float(entry.get("unique_query_good_rate", 0.0)) * 100.0
        ukg = float(entry.get("unique_keyword_good_rate", 0.0)) * 100.0
        uokg = float(entry.get("unique_only_keyword_good_rate", 0.0)) * 100.0
        lines.append(
            f"{label:26s} | "
            f"Unique Good Density: {ugd:.2f} | "
            f"Unique Query Good Rate: {uqg:.2f}% | "
            f"Unique Keyword Good Rate: {ukg:.2f}% (of Unique KW: {uokg:.2f}%)"
        )
    return "\n".join(lines)


def _extract_manifest_market(row: dict[str, Any], *, source: Path) -> str:
    market = row.get("market")
    if not isinstance(market, str) or not market.strip():
        raise ValueError(f"market_filter=True requires non-empty string 'market' in {source}: {row.get('query')!r}")
    return market.strip()


def run(
    *,
    mode: str,
    manifest: Path,
    output: Path,
    generate_url: str,
    score_url: str,
    baseline_results: Path | None,
    batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    docids_per_query: int = DEFAULT_EVAL_GROUP_SIZE,
    score_head: Literal["sm", "pm"] = "sm",
    market_filter: bool = False,
    summary_output: Path | None = None,
) -> dict[str, Any] | None:
    if mode not in ("baseline", "policy"):
        raise ValueError(f"Unknown evaluation mode: {mode!r}")
    if not 1 <= batch_size <= MAX_EVAL_BATCH_SIZE:
        raise ValueError(f"batch_size must be between 1 and {MAX_EVAL_BATCH_SIZE}")
    if not 1 <= docids_per_query <= MAX_DOCIDS_PER_QUERY:
        raise ValueError(f"docids_per_query must be between 1 and {MAX_DOCIDS_PER_QUERY}")
    if score_head not in ("sm", "pm"):
        raise ValueError(f"Unknown score head: {score_head!r}")
    if mode == "policy" and baseline_results is None:
        raise ValueError("baseline_results is required in policy mode")
    manifest_rows = _read_jsonl(manifest)
    manifest_by_query = _index_rows(manifest_rows, source=manifest)
    if not manifest_rows:
        raise ValueError("Evaluation manifest must not be empty")
    if market_filter:
        for row in manifest_rows:
            _extract_manifest_market(row, source=manifest)
    baseline_by_query = (
        _index_rows(_read_jsonl(baseline_results), source=baseline_results)
        if baseline_results is not None
        else {}
    )
    if mode == "policy":
        if any(
            any(field not in row for field in (
                "baseline_pm_keywords", "baseline_sm_keywords",
                "keyword_scores", "mapping_version", "relevance_model",
            ))
            for row in baseline_by_query.values()
        ):
            raise ValueError("Baseline results lack PM/SM scores; rerun baseline evaluation")
        if any(
            isinstance(row.get("docids"), list) and len(row["docids"]) != docids_per_query
            for row in baseline_by_query.values()
        ):
            raise ValueError(
                f"Baseline results group size does not match policy docids_per_query={docids_per_query}"
            )
        missing = manifest_by_query.keys() - baseline_by_query.keys()
        if missing:
            raise ValueError(f"Baseline results missing for {len(missing)} manifest queries")
    processed = _index_rows(_read_jsonl(output), source=output) if output.exists() else {}
    if processed.keys() - manifest_by_query.keys():
        raise ValueError("Existing output contains queries outside the manifest")
    required_fields = (
        ("baseline_pm_keywords", "baseline_sm_keywords", "keyword_scores",
         "mapping_version", "relevance_model")
        if mode == "baseline" else
        ("policy_pm_keywords", "policy_sm_keywords", "pm_good_keywords", "sm_good_keywords",
         "pm_good_count", "sm_good_count", "keyword_scores", "good_keywords",
         "good_count", "mapping_version", "relevance_model")
    )
    if any(any(field not in row for field in required_fields) for row in processed.values()):
        raise ValueError("Existing output does not match the evaluation mode")
    pending = [row for row in manifest_rows if row["query"] not in processed]
    with httpx.Client(timeout=900.0, trust_env=False) as client, ThreadPoolExecutor(max_workers=1) as executor:
        if pending:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("a", encoding="utf-8") as out_stream:
                generation_future = executor.submit(
                    _generate, client, generate_url,
                    [row["query"] for row in pending[:batch_size]],
                )
                for start in range(0, len(pending), batch_size):
                    batch = pending[start:start + batch_size]
                    queries = [row["query"] for row in batch]
                    batch_markets = (
                        [_extract_manifest_market(row, source=manifest) for row in batch]
                        if market_filter
                        else None
                    )
                    generated = generation_future.result()
                    next_batch = pending[start + batch_size:start + 2 * batch_size]
                    if next_batch:
                        generation_future = executor.submit(
                            _generate, client, generate_url, [row["query"] for row in next_batch],
                        )
                    scored = _score(
                        client, score_url, queries, generated,
                        markets=batch_markets,
                        docids_per_query=docids_per_query,
                    )
                    output_rows = []
                    for manifest_row, generation, score in zip(batch, generated, scored, strict=True):
                        query = manifest_row["query"]
                        row = {
                            **manifest_row,
                            "docids": [item["positional_docid"] for item in generation["docids"]],
                            "keyword_scores": score["keyword_scores"],
                            "mapping_version": score["mapping_version"],
                            "relevance_model": score["relevance_model"],
                        }
                        if mode == "baseline":
                            for head in ("pm", "sm"):
                                row[f"baseline_{head}_keywords"] = sorted(score[f"{head}_keywords"])
                        else:
                            baseline = baseline_by_query[query]
                            for head in ("pm", "sm"):
                                qualified = frozenset(score[f"{head}_keywords"])
                                good = sorted(qualified - frozenset(baseline[f"baseline_{head}_keywords"]))
                                row[f"policy_{head}_keywords"] = sorted(qualified)
                                row[f"{head}_good_keywords"] = good
                                row[f"{head}_good_count"] = len(good)
                            row["good_keywords"] = row[f"{score_head}_good_keywords"]
                            row["good_count"] = row[f"{score_head}_good_count"]
                        output_rows.append(row)
                    for row in output_rows:
                        out_stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_stream.flush()
                    print(
                        json.dumps({"completed": len(processed) + start + len(output_rows), "total": len(manifest_rows)}),
                        flush=True,
                    )
    if mode == "policy":
        summary = _summary(output, baseline_by_query)
        if summary_output is not None:
            summary_output.parent.mkdir(parents=True, exist_ok=True)
            summary_output.write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(summary, indent=2))
        print(format_summary_table(summary))
        return summary
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "policy"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generate-url", required=True)
    parser.add_argument("--score-url", required=True)
    parser.add_argument("--baseline-results", type=Path)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    parser.add_argument("--docids-per-query", type=int, default=DEFAULT_EVAL_GROUP_SIZE)
    parser.add_argument("--score-head", choices=("sm", "pm"), default="sm")
    parser.add_argument("--market-filter", action="store_true")
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()
    run(
        mode=args.mode,
        manifest=args.manifest,
        output=args.output,
        generate_url=args.generate_url,
        score_url=args.score_url,
        baseline_results=args.baseline_results,
        batch_size=args.batch_size,
        docids_per_query=args.docids_per_query,
        score_head=args.score_head,
        market_filter=args.market_filter,
        summary_output=args.summary_output,
    )


if __name__ == "__main__":
    main()
