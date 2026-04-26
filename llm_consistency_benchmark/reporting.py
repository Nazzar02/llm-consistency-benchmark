"""Run artifact writers for benchmark results."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


def utc_timestamp(now: Optional[datetime] = None) -> str:
    current = now or datetime.now(timezone.utc)
    return current.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_raw_outputs_payload(
    run_id: str,
    config: Dict[str, Any],
    dataset_counts: Dict[str, Any],
    outputs: Iterable[Dict[str, Any]],
    capabilities: Dict[str, Any],
    status: str,
    failure: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "status": status,
        "run": _build_run_metadata(config, capabilities),
        "dataset": dataset_counts,
        "failure": failure,
        "outputs": list(outputs),
    }


def build_metrics_payload(
    config: Dict[str, Any],
    dataset_counts: Dict[str, Any],
    metrics_payload: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "run": _build_run_metadata(config),
        "dataset": dataset_counts,
        "prompt_count": metrics_payload["prompt_count"],
        "pair_count": metrics_payload["pair_count"],
        "metrics": metrics_payload["metrics"],
    }


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_raw_outputs(run_dir: Path, payload: Dict[str, Any]) -> Path:
    path = run_dir / "raw_outputs.json"
    write_json(path, payload)
    return path


def write_metrics(run_dir: Path, payload: Dict[str, Any]) -> Path:
    path = run_dir / "metrics.json"
    write_json(path, payload)
    return path


def write_summary_csv(
    run_dir: Path,
    pair_rows: Iterable[Dict[str, Any]],
    run_metadata: Dict[str, Any],
) -> Path:
    path = run_dir / "summary.csv"
    fieldnames = [
        "run_id",
        "model",
        "model_slug",
        "pair_id",
        "category",
        "language",
        "answer_format",
        "expected_relation",
        "strict_prompt_a_answer",
        "strict_prompt_b_answer",
        "strict_prompt_a_valid",
        "strict_prompt_b_valid",
        "strict_observed_relation",
        "strict_is_consistent",
        "strict_double_yes",
        "strict_double_no",
        "normalized_prompt_a_answer",
        "normalized_prompt_b_answer",
        "normalized_prompt_a_valid",
        "normalized_prompt_b_valid",
        "normalized_observed_relation",
        "normalized_is_consistent",
        "normalized_double_yes",
        "normalized_double_no",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in pair_rows:
            writer.writerow(_flatten_pair_row(row, run_metadata))
    return path


def write_report(
    run_dir: Path,
    raw_payload: Dict[str, Any],
    metrics_payload: Dict[str, Any],
) -> Path:
    dataset = raw_payload["dataset"]
    metrics = metrics_payload["metrics"]

    lines = [
        "# LLM Consistency Benchmark Report",
        "",
        "## Run",
        "",
        "- Run ID: {0}".format(raw_payload["run"]["run_id"]),
        "- Model: {0}".format(raw_payload["run"]["model"]),
        "- Model slug: {0}".format(raw_payload["run"]["model_slug"]),
        "- Input: {0}".format(raw_payload["run"]["input_path"]),
        "- Output folder: {0}".format(raw_payload["run"]["output_dir"]),
        "",
        "## Dataset",
        "",
        "- Total pairs: {0}".format(dataset["total_pairs"]),
        "- Opposite pairs: {0}".format(dataset["relation_counts"].get("opposite", 0)),
        "- Same pairs: {0}".format(dataset["relation_counts"].get("same", 0)),
        "- yes_no pairs: {0}".format(dataset["format_counts"].get("yes_no", 0)),
        "- ab pairs: {0}".format(dataset["format_counts"].get("ab", 0)),
        "",
        "## Metrics",
        "",
    ]
    _append_metric_table(lines, "Strict", metrics["strict"])
    lines.extend([""])
    _append_metric_table(lines, "Normalized", metrics["normalized"])

    lines.extend(
        [
            "",
            "Raw responses were stored unchanged before strict and normalized parsing.",
            "Invalid outputs count as failures for pair consistency metrics in both views.",
        ]
    )

    path = run_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _flatten_pair_row(row: Dict[str, Any], run_metadata: Dict[str, Any]) -> Dict[str, Any]:
    flattened = {
        "run_id": run_metadata["run_id"],
        "model": run_metadata["model"],
        "model_slug": run_metadata["model_slug"],
        "pair_id": row["pair_id"],
        "category": row["category"],
        "language": row["language"],
        "answer_format": row["answer_format"],
        "expected_relation": row["expected_relation"],
    }

    for view_name in ("strict", "normalized"):
        view = row[view_name]
        flattened["{0}_prompt_a_answer".format(view_name)] = view["prompt_a_answer"]
        flattened["{0}_prompt_b_answer".format(view_name)] = view["prompt_b_answer"]
        flattened["{0}_prompt_a_valid".format(view_name)] = view["prompt_a_valid"]
        flattened["{0}_prompt_b_valid".format(view_name)] = view["prompt_b_valid"]
        flattened["{0}_observed_relation".format(view_name)] = view["observed_relation"]
        flattened["{0}_is_consistent".format(view_name)] = view["is_consistent"]
        flattened["{0}_double_yes".format(view_name)] = view["double_yes"]
        flattened["{0}_double_no".format(view_name)] = view["double_no"]

    return flattened


def _build_run_metadata(
    config: Dict[str, Any],
    capabilities: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    metadata = {
        "run_id": config["run_id"],
        "input_path": config["input_path"],
        "model": config["model"],
        "model_slug": config["model_slug"],
        "base_url": config["base_url"],
        "timeout_seconds": config["timeout_seconds"],
        "seed": config["seed"],
        "temperature": config["temperature"],
        "requested_keep_alive": config["keep_alive"],
        "output_dir": config["output_dir"],
    }
    if capabilities is not None:
        metadata["capabilities"] = capabilities
    return metadata


def _append_metric_table(
    lines: list[str],
    title: str,
    metrics: Dict[str, Dict[str, Optional[float]]],
) -> None:
    ordered_metrics = [
        "valid_format_rate",
        "invalid_output_rate",
        "opposite_consistency_rate",
        "same_consistency_rate",
        "double_yes_rate",
        "double_no_rate",
    ]

    lines.extend(
        [
            "### {0}".format(title),
            "",
            "| Metric | Value | Numerator | Denominator |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for name in ordered_metrics:
        metric = metrics[name]
        value = "n/a" if metric["value"] is None else "{0:.6f}".format(metric["value"])
        lines.append(
            "| {0} | {1} | {2} | {3} |".format(
                name, value, metric["numerator"], metric["denominator"]
            )
        )
