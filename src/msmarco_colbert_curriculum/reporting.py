from __future__ import annotations

from typing import Any, Dict


def build_report_markdown(results: Dict[str, Any]) -> str:
    lines = []
    lines.append(f"# {results['project']['title']}")
    lines.append("")
    lines.append("## Research Question")
    lines.append(results["research_question"])
    lines.append("")

    lines.append("## Method")
    lines.append(results["method"]["description"])
    lines.append("")

    lines.append("## Baseline")
    lines.append(results["baseline"]["description"])
    lines.append("")

    lines.append("## Results")
    lines.append("| Experiment | MRR@10 | nDCG@10 | Recall@100 | Recall@1000 |")
    lines.append("|---|---:|---:|---:|---:|")
    for exp_id, exp in results["experiments"].items():
        m = exp["metrics"]
        lines.append(
            "| {name} | {mrr:.4f} | {ndcg:.4f} | {r100:.4f} | {r1000:.4f} |".format(
                name=exp_id,
                mrr=m["mrr@10"],
                ndcg=m["ndcg@10"],
                r100=m["recall@100"],
                r1000=m["recall@1000"],
            )
        )
    lines.append("")

    lines.append("## Ablations")
    for ab in results["ablations"]:
        lines.append(f"- {ab}")
    lines.append("")

    lines.append("## Production Metrics")
    lines.append("| Experiment | p50 latency (ms) | p95 latency (ms) | QPS | Index size (MB) | GPU memory (MB) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for exp_id, exp in results["experiments"].items():
        p = exp["production"]
        lines.append(
            "| {name} | {p50:.2f} | {p95:.2f} | {qps:.2f} | {idx:.2f} | {gpu:.2f} |".format(
                name=exp_id,
                p50=p["latency_ms_p50"],
                p95=p["latency_ms_p95"],
                qps=p["qps"],
                idx=p["index_size_mb"],
                gpu=p["gpu_memory_mb"],
            )
        )
    lines.append("")

    if results.get("significance_tests"):
        lines.append("## Significance Tests")
        for name, stat in results["significance_tests"].items():
            lines.append(
                f"- {name}: p-value={stat['p_value']:.6f}, observed_abs_mrr_diff={stat['observed_abs_mrr_diff']:.6f}, trials={stat['trials']}"
            )
        lines.append("")

    lines.append("## Reproducibility")
    lines.append(f"- Seed: {results['reproducibility']['seed']}")
    lines.append(f"- Deterministic: {results['reproducibility']['deterministic']}")
    lines.append(f"- Device used: {results['reproducibility']['device']}")

    return "\n".join(lines) + "\n"
