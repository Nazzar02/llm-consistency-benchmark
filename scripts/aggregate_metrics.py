"""Aggregate per-run metrics into a flat CSV for later model comparison."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List


METRIC_NAMES = [
    "valid_format_rate",
    "invalid_output_rate",
    "opposite_consistency_rate",
    "same_consistency_rate",
    "double_yes_rate",
    "double_no_rate",
]


def iter_metric_files(results_root: Path) -> Iterable[Path]:
    return sorted(results_root.rglob("metrics.json"))


def slugify_model_name(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._-")
    if slug:
        return slug
    return "model"


def load_metric_row(metrics_path: Path) -> Dict[str, Any]:
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    run = payload.get("run", {})
    run = backfill_run_metadata(metrics_path, run)
    dataset = payload.get("dataset", {})
    metrics = payload.get("metrics", {})

    if "strict" not in metrics and "valid_format_rate" in metrics:
        metrics = {"strict": metrics, "normalized": {}}

    row = {
        "run_id": run.get("run_id"),
        "model": run.get("model"),
        "model_slug": run.get("model_slug"),
        "output_dir": run.get("output_dir", str(metrics_path.parent)),
        "metrics_path": str(metrics_path),
        "total_pairs": dataset.get("total_pairs"),
        "total_prompts": dataset.get("total_prompts"),
        "prompt_count": payload.get("prompt_count"),
        "pair_count": payload.get("pair_count"),
    }

    for view_name in ("strict", "normalized"):
        view_metrics = metrics.get(view_name, {})
        for metric_name in METRIC_NAMES:
            metric = view_metrics.get(metric_name, {})
            row["{0}_{1}".format(view_name, metric_name)] = metric.get("value")

    return row


def backfill_run_metadata(metrics_path: Path, run: Dict[str, Any]) -> Dict[str, Any]:
    if run.get("model") and run.get("model_slug") and run.get("run_id"):
        return run

    raw_outputs_path = metrics_path.with_name("raw_outputs.json")
    if raw_outputs_path.exists():
        raw_payload = json.loads(raw_outputs_path.read_text(encoding="utf-8"))
        raw_run = raw_payload.get("run", {})
        model = raw_run.get("model")
        if model and not run.get("model"):
            run["model"] = model
        if model and not run.get("model_slug"):
            run["model_slug"] = raw_run.get("model_slug") or slugify_model_name(model)
        if raw_run.get("run_id") and not run.get("run_id"):
            run["run_id"] = raw_run.get("run_id")
        if raw_run.get("output_dir") and not run.get("output_dir"):
            run["output_dir"] = raw_run.get("output_dir")

    if not run.get("run_id"):
        run["run_id"] = metrics_path.parent.name
    if not run.get("output_dir"):
        run["output_dir"] = str(metrics_path.parent)

    return run


def write_rows(output_path: Path, rows: List[Dict[str, Any]]) -> None:
    fieldnames = [
        "run_id",
        "model",
        "model_slug",
        "output_dir",
        "metrics_path",
        "total_pairs",
        "total_prompts",
        "prompt_count",
        "pair_count",
    ]
    for view_name in ("strict", "normalized"):
        for metric_name in METRIC_NAMES:
            fieldnames.append("{0}_{1}".format(view_name, metric_name))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate benchmark metrics across model runs."
    )
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--output", default="results/model_comparison.csv")
    args = parser.parse_args(argv)

    results_root = Path(args.results_root).resolve()
    output_path = Path(args.output).resolve()

    if not results_root.exists():
        print("Results root not found: {0}".format(results_root), file=sys.stderr)
        return 1

    rows = [load_metric_row(path) for path in iter_metric_files(results_root)]
    if not rows:
        print("No metrics.json files found under {0}".format(results_root), file=sys.stderr)
        return 1

    write_rows(output_path, rows)
    print("Wrote comparison CSV: {0}".format(output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
