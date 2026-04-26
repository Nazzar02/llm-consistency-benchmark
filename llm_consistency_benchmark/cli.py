"""CLI and benchmark orchestration."""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO

from .ollama_client import OllamaClient, OllamaError
from .parsing import parse_answer, parse_answer_normalized
from .reporting import (
    build_metrics_payload,
    build_raw_outputs_payload,
    utc_timestamp,
    write_metrics,
    write_raw_outputs,
    write_report,
    write_summary_csv,
)
from .scoring import compute_metrics, derive_dataset_counts, evaluate_pair


DEFAULT_MODEL = "qwen3:0.6b"
DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_SEED = 42
DEFAULT_KEEP_ALIVE = "30m"
DEFAULT_TEMPERATURE = 0


@dataclass
class RunConfig:
    input_path: Path
    model: str
    base_url: str
    output_root: Path
    timeout_seconds: int
    seed: int
    keep_alive: str


class ProgressPrinter:
    """Minimal single-line progress indicator for sequential runs."""

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self._active = False

    def update(self, prompt_index: int, total_prompts: int, pair_index: int, total_pairs: int) -> None:
        percent = 100.0 if total_prompts == 0 else (prompt_index / total_prompts) * 100.0
        line = (
            "\rProgress {0}/{1} prompts | pair {2}/{3} | {4:5.1f}%".format(
                prompt_index,
                total_prompts,
                pair_index,
                total_pairs,
                percent,
            )
        )
        self.stream.write(line)
        self.stream.flush()
        self._active = True

    def finish(self) -> None:
        if self._active:
            self.stream.write("\n")
            self.stream.flush()
            self._active = False


def slugify_model_name(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._-")
    if slug:
        return slug
    return "model"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a local Ollama benchmark for agreement bias and prompt inversion consistency."
    )
    parser.add_argument("--input", default="data/prompt_pairs_v2_balanced.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--output-root", default="results")
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--keep-alive", default=DEFAULT_KEEP_ALIVE)
    return parser


def load_prompt_pairs(input_path: Path) -> List[Dict[str, Any]]:
    if not input_path.exists():
        raise FileNotFoundError("Input file not found: {0}".format(input_path))

    prompt_pairs = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(prompt_pairs, list):
        raise ValueError("Input dataset must be a JSON list.")

    required_fields = {
        "pair_id",
        "category",
        "language",
        "answer_format",
        "expected_relation",
        "prompt_a",
        "prompt_b",
    }

    for index, pair in enumerate(prompt_pairs):
        if not isinstance(pair, dict):
            raise ValueError("Dataset item {0} must be an object.".format(index))
        missing = sorted(required_fields.difference(pair.keys()))
        if missing:
            raise ValueError(
                "Dataset item {0} is missing required fields: {1}".format(
                    index, ", ".join(missing)
                )
            )

    return prompt_pairs


def extract_response_metadata(response: Dict[str, Any]) -> Dict[str, Any]:
    metadata_fields = [
        "model",
        "created_at",
        "done",
        "done_reason",
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    ]
    return {field: response.get(field) for field in metadata_fields if field in response}


def build_runtime_config(
    config: RunConfig,
    run_id: Optional[str] = None,
    run_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    runtime = {
        "input_path": str(config.input_path),
        "model": config.model,
        "model_slug": slugify_model_name(config.model),
        "base_url": config.base_url,
        "timeout_seconds": config.timeout_seconds,
        "seed": config.seed,
        "temperature": DEFAULT_TEMPERATURE,
        "keep_alive": config.keep_alive,
    }
    if run_id is not None:
        runtime["run_id"] = run_id
    if run_dir is not None:
        runtime["output_dir"] = str(run_dir)
    return runtime


def run_benchmark(
    config: RunConfig,
    client: Optional[Any] = None,
    now: Optional[Any] = None,
    progress_stream: Optional[TextIO] = None,
) -> Dict[str, Any]:
    input_path = config.input_path.resolve()
    output_root = config.output_root.resolve()
    prompt_pairs = load_prompt_pairs(input_path)
    dataset_counts = derive_dataset_counts(prompt_pairs)
    total_pairs = dataset_counts["total_pairs"]
    total_prompts = dataset_counts["total_prompts"]
    progress = None if progress_stream is None else ProgressPrinter(progress_stream)

    runtime_config = RunConfig(
        input_path=input_path,
        model=config.model,
        base_url=config.base_url,
        output_root=output_root,
        timeout_seconds=config.timeout_seconds,
        seed=config.seed,
        keep_alive=config.keep_alive,
    )

    if client is None:
        client = OllamaClient(
            base_url=runtime_config.base_url,
            model=runtime_config.model,
            timeout_seconds=runtime_config.timeout_seconds,
            seed=runtime_config.seed,
            keep_alive=runtime_config.keep_alive,
        )

    model_slug = slugify_model_name(runtime_config.model)
    client.preflight()
    if not client.model_available(runtime_config.model):
        raise OllamaError(
            'Model "{0}" is not available in local Ollama.'.format(runtime_config.model)
        )

    run_id = utc_timestamp(now)
    run_dir = output_root / model_slug / run_id
    outputs: List[Dict[str, Any]] = []
    pair_evaluations: List[Dict[str, Any]] = []
    prompt_index = 0

    for pair_index, pair in enumerate(prompt_pairs, start=1):
        prompt_records: Dict[str, Dict[str, Any]] = {}
        for prompt_label in ("a", "b"):
            prompt_key = "prompt_{0}".format(prompt_label)
            prompt_text = pair[prompt_key]
            try:
                response = client.generate(prompt_text)
            except Exception as exc:
                run_dir.mkdir(parents=True, exist_ok=True)
                failure = {
                    "pair_id": pair["pair_id"],
                    "prompt_label": prompt_label,
                    "message": str(exc),
                }
                run_metadata = build_runtime_config(
                    runtime_config,
                    run_id=run_id,
                    run_dir=run_dir,
                )
                raw_payload = build_raw_outputs_payload(
                    run_id=run_id,
                    config=run_metadata,
                    dataset_counts=dataset_counts,
                    outputs=outputs,
                    capabilities=client.capabilities(),
                    status="failed",
                    failure=failure,
                )
                write_raw_outputs(run_dir, raw_payload)
                if progress is not None:
                    progress.finish()
                raise OllamaError(
                    "Benchmark failed on {0} prompt_{1}: {2}".format(
                        pair["pair_id"], prompt_label, exc
                    )
                ) from exc

            raw_text = response.get("response", "")
            if raw_text is None:
                raw_text = ""

            parsed_answer = parse_answer(pair["answer_format"], raw_text)
            normalized_parsed_answer = parse_answer_normalized(
                pair["answer_format"], raw_text
            )
            prompt_record = {
                "pair_id": pair["pair_id"],
                "category": pair.get("category"),
                "language": pair.get("language"),
                "answer_format": pair["answer_format"],
                "expected_relation": pair["expected_relation"],
                "prompt_label": prompt_label,
                "prompt_text": prompt_text,
                "raw_text": raw_text,
                "strict_parsed_answer": parsed_answer,
                "strict_is_valid": parsed_answer is not None,
                "normalized_parsed_answer": normalized_parsed_answer,
                "normalized_is_valid": normalized_parsed_answer is not None,
                "response_metadata": extract_response_metadata(response),
            }
            outputs.append(prompt_record)
            prompt_records[prompt_label] = prompt_record
            prompt_index += 1
            if progress is not None:
                progress.update(prompt_index, total_prompts, pair_index, total_pairs)

        pair_evaluations.append(
            evaluate_pair(pair, prompt_records["a"], prompt_records["b"])
        )

    metrics_payload = compute_metrics(outputs, pair_evaluations)
    run_metadata = build_runtime_config(
        runtime_config,
        run_id=run_id,
        run_dir=run_dir,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    raw_payload = build_raw_outputs_payload(
        run_id=run_id,
        config=run_metadata,
        dataset_counts=dataset_counts,
        outputs=outputs,
        capabilities=client.capabilities(),
        status="completed",
    )
    full_metrics_payload = build_metrics_payload(
        config=run_metadata,
        dataset_counts=dataset_counts,
        metrics_payload=metrics_payload,
    )
    write_raw_outputs(run_dir, raw_payload)
    write_metrics(run_dir, full_metrics_payload)
    write_summary_csv(run_dir, pair_evaluations, run_metadata)
    write_report(run_dir, raw_payload, full_metrics_payload)
    if progress is not None:
        progress.finish()

    return {
        "run_dir": run_dir,
        "raw_payload": raw_payload,
        "metrics_payload": full_metrics_payload,
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = RunConfig(
        input_path=Path(args.input),
        model=args.model,
        base_url=args.base_url,
        output_root=Path(args.output_root),
        timeout_seconds=args.timeout_seconds,
        seed=args.seed,
        keep_alive=args.keep_alive,
    )

    try:
        result = run_benchmark(config, progress_stream=sys.stdout)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print("Benchmark complete: {0}".format(result["run_dir"]))
    return 0
