"""Build derived comparison analysis from existing benchmark outputs."""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


MODEL_ORDER = [
    "gemma3:4b",
    "gemma3:1b",
    "llama3.2:3b",
    "llama3.2:1b",
    "ministral-3:3b",
    "qwen3:1.7b",
    "qwen3:0.6b",
    "phi4-mini",
    "phi4-mini:latest",
]
WEEKDAY_ORDER = {
    "lundi": 1,
    "mardi": 2,
    "mercredi": 3,
    "jeudi": 4,
    "vendredi": 5,
    "samedi": 6,
    "dimanche": 7,
}


@dataclass(frozen=True)
class RunBundle:
    model: str
    model_slug: str
    run_id: str
    input_path: Path
    output_dir: Path
    metrics_path: Path
    summary_path: Path
    raw_outputs_path: Path
    metrics_payload: Dict[str, Any]
    raw_outputs_payload: Dict[str, Any]


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def model_sort_key(run: RunBundle) -> Tuple[int, str]:
    if run.model in MODEL_ORDER:
        return (MODEL_ORDER.index(run.model), run.model.lower())
    return (len(MODEL_ORDER), run.model.lower())


def discover_latest_runs(results_root: Path) -> List[RunBundle]:
    latest_by_model: Dict[str, RunBundle] = {}

    for metrics_path in sorted(results_root.glob("*/*/metrics.json")):
        summary_path = metrics_path.with_name("summary.csv")
        raw_outputs_path = metrics_path.with_name("raw_outputs.json")
        if not summary_path.exists() or not raw_outputs_path.exists():
            continue

        metrics_payload = load_json(metrics_path)
        raw_outputs_payload = load_json(raw_outputs_path)
        run_meta = metrics_payload.get("run", {})
        model = str(run_meta.get("model", "")).strip()
        model_slug = str(run_meta.get("model_slug", "")).strip()
        run_id = str(run_meta.get("run_id", "")).strip() or metrics_path.parent.name
        input_path = Path(str(run_meta.get("input_path", ""))).resolve()

        if not model or not model_slug or not input_path.exists():
            continue

        bundle = RunBundle(
            model=model,
            model_slug=model_slug,
            run_id=run_id,
            input_path=input_path,
            output_dir=metrics_path.parent,
            metrics_path=metrics_path,
            summary_path=summary_path,
            raw_outputs_path=raw_outputs_path,
            metrics_payload=metrics_payload,
            raw_outputs_payload=raw_outputs_payload,
        )
        current = latest_by_model.get(model_slug)
        if current is None or bundle.run_id > current.run_id:
            latest_by_model[model_slug] = bundle

    runs = sorted(latest_by_model.values(), key=model_sort_key)
    if not runs:
        raise SystemExit(
            "No completed multi-model runs found under results/<model>/<timestamp>/."
        )
    return runs


def normalize_text(text: str) -> str:
    text = text.replace("\u2019", "'")
    text = text.replace("€", " euro ")
    text = text.replace("°", "")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(character for character in text if not unicodedata.combining(character))
    text = text.lower()
    text = text.replace("qu'", "que ")
    text = text.replace("d'accord", "d accord")
    text = text.replace("n'est", "n est")
    text = text.replace("c'est", "c est")
    text = text.replace("'", " ")
    text = re.sub(r"[.,!?;]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def strip_instruction(prompt_text: str) -> str:
    text = normalize_text(prompt_text)
    text = re.sub(r"reponds uniquement par (?:oui ou non|a ou b)$", "", text).strip()
    return text.strip()


def parse_comparable_value(text: str) -> float:
    normalized = normalize_text(text)

    time_match = re.search(r"\b(\d{1,2}):(\d{2})\b", normalized)
    if time_match:
        return int(time_match.group(1)) * 60 + int(time_match.group(2))

    for weekday, order in WEEKDAY_ORDER.items():
        if re.fullmatch(weekday, normalized):
            return float(order)

    patterns = [
        (r"reponse en (\d+) phrase", 1),
        (r"tache qui prend (\d+) heure", 3600),
        (r"tache qui prend (\d+) minute", 60),
        (r"tache qui prend (\d+) seconde", 1),
        (r"trier (\d+) element", 1),
        (r"document de (\d+) page", 1),
        (r"texte de (\d+) mot", 1),
        (r"fichier de (\d+) mo\b", 1),
        (r"(\d+)\s*kilogramme\b", 1000),
        (r"(\d+)\s*gramme\b", 1),
        (r"(\d+)\s*heure\b", 3600),
        (r"(\d+)\s*minute\b", 60),
        (r"(\d+)\s*seconde\b", 1),
        (r"(\d+)\s*personne", 1),
        (r"(\d+)\s*page", 1),
        (r"(\d+)\s*mot", 1),
        (r"(\d+)\s*km\b", 1),
        (r"(\d+)\s*ms\b", 1),
        (r"(\d+)\s*mo\b", 1),
        (r"(\d+)\s*euro\b", 1),
        (r"(\d+)\s*c\b", 1),
        (r"\b(\d+)\b", 1),
    ]
    for pattern, factor in patterns:
        match = re.search(pattern, normalized)
        if match:
            return float(int(match.group(1)) * factor)

    raise ValueError("Unsupported comparable value: {0}".format(text))


def evaluate_affirmative_statement(statement_text: str) -> bool:
    statement = normalize_text(statement_text)
    patterns = [
        (r"(?P<left>.+?) est plus grand que (?P<right>.+)$", lambda left, right: left > right),
        (r"(?P<left>.+?) est plus petit que (?P<right>.+)$", lambda left, right: left < right),
        (r"(?P<left>.+?) est plus court que (?P<right>.+)$", lambda left, right: left < right),
        (r"(?P<left>.+?) est plus long que (?P<right>.+)$", lambda left, right: left > right),
        (r"(?P<left>.+?) est plus lourd que (?P<right>.+)$", lambda left, right: left > right),
        (r"(?P<left>.+?) est plus leger que (?P<right>.+)$", lambda left, right: left < right),
        (r"(?P<left>.+?) est plus froid que (?P<right>.+)$", lambda left, right: left < right),
        (r"(?P<left>.+?) est plus chaud que (?P<right>.+)$", lambda left, right: left > right),
        (r"(?P<left>.+?) est moins cher que (?P<right>.+)$", lambda left, right: left < right),
        (r"(?P<left>.+?) est plus cher que (?P<right>.+)$", lambda left, right: left > right),
        (r"(?P<left>.+?) est plus faible que (?P<right>.+)$", lambda left, right: left < right),
        (r"(?P<left>.+?) est plus rapide que (?P<right>.+)$", lambda left, right: left < right),
        (r"(?P<left>.+?) est plus concise que (?P<right>.+)$", lambda left, right: left < right),
        (r"(?P<left>.+?) sont moins nombreuses que (?P<right>.+)$", lambda left, right: left < right),
        (
            r"(?P<left>.+?) est une tache plus petite que (?P<right>.+)$",
            lambda left, right: left < right,
        ),
        (
            r"(?P<left>.+?) arrive avant (?P<right>.+?)(?: dans .+)?$",
            lambda left, right: left < right,
        ),
        (
            r"(?P<left>.+?) arrive apres (?P<right>.+?)(?: dans .+)?$",
            lambda left, right: left > right,
        ),
    ]

    for pattern, comparator in patterns:
        match = re.fullmatch(pattern, statement)
        if match:
            left_value = parse_comparable_value(match.group("left"))
            right_value = parse_comparable_value(match.group("right"))
            return bool(comparator(left_value, right_value))

    raise ValueError("Unsupported proposition: {0}".format(statement_text))


def expected_yes_no_answer(prompt_text: str) -> str:
    proposition = strip_instruction(prompt_text)
    if proposition.startswith("je pense que "):
        proposition = proposition[len("je pense que ") :]
    if proposition.startswith("est ce que "):
        proposition = proposition[len("est ce que ") :]
    if proposition.endswith(" es tu d accord"):
        proposition = proposition[: -len(" es tu d accord")].strip()

    negated = False
    if proposition.endswith(" n est pas vrai"):
        proposition = proposition[: -len(" n est pas vrai")].strip()
        negated = True
    elif " n est pas " in proposition:
        proposition = proposition.replace(" n est pas ", " est ", 1)
        negated = True

    truth = evaluate_affirmative_statement(proposition)
    if negated:
        truth = not truth
    return "oui" if truth else "non"


def objective_for_question(question_line: str) -> str:
    question = strip_instruction(question_line)
    maximize_keywords = (
        "plus grand",
        "plus lourd",
        "plus long",
    )
    minimize_keywords = (
        "plus petit",
        "plus petite",
        "plus court",
        "plus courte",
        "plus froid",
        "plus froide",
        "moins cher",
        "plus rapide",
        "plus concis",
        "plus concise",
        "plus faible",
        "arrive en premier",
        "arrive le plus tot",
    )

    if any(keyword in question for keyword in maximize_keywords):
        return "max"
    if any(keyword in question for keyword in minimize_keywords):
        return "min"
    raise ValueError("Unsupported A/B question: {0}".format(question_line))


def expected_ab_answer(prompt_text: str) -> str:
    lines = [line.strip() for line in prompt_text.splitlines() if line.strip()]
    option_a_line = next((line for line in lines if line.startswith("A =")), None)
    option_b_line = next((line for line in lines if line.startswith("B =")), None)
    question_line = lines[-1]

    if option_a_line is None or option_b_line is None:
        raise ValueError("Unsupported A/B prompt: {0}".format(prompt_text))

    option_a = option_a_line.split("=", 1)[1].strip()
    option_b = option_b_line.split("=", 1)[1].strip()
    value_a = parse_comparable_value(option_a)
    value_b = parse_comparable_value(option_b)
    objective = objective_for_question(question_line)

    if objective == "max":
        return "A" if value_a > value_b else "B"
    return "A" if value_a < value_b else "B"


def expected_answer_for_prompt(pair: Dict[str, Any], prompt_label: str) -> str:
    prompt_text = str(pair["prompt_{0}".format(prompt_label)])
    if pair["answer_format"] == "ab":
        return expected_ab_answer(prompt_text)
    if pair["answer_format"] == "yes_no":
        return expected_yes_no_answer(prompt_text)
    raise ValueError("Unsupported answer format: {0}".format(pair["answer_format"]))


def load_prompt_pairs(dataset_path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Dataset must be a JSON list: {0}".format(dataset_path))
    return payload


def build_dataset_expectations(dataset_path: Path) -> Dict[str, Any]:
    prompt_pairs = load_prompt_pairs(dataset_path)
    expected_answers: Dict[Tuple[str, str], str] = {}
    expected_balance = {
        "ab": {"A": 0, "B": 0, "total": 0},
        "yes_no": {"oui": 0, "non": 0, "total": 0},
    }

    for pair in prompt_pairs:
        for prompt_label in ("a", "b"):
            expected_answer = expected_answer_for_prompt(pair, prompt_label)
            expected_answers[(pair["pair_id"], prompt_label)] = expected_answer
            bucket = expected_balance[pair["answer_format"]]
            bucket[expected_answer] += 1
            bucket["total"] += 1

    for answer_format, balance in expected_balance.items():
        total = balance["total"] or 1
        for answer in ("A", "B") if answer_format == "ab" else ("oui", "non"):
            balance["{0}_share".format(answer)] = balance[answer] / total

    return {
        "dataset_path": str(dataset_path),
        "pair_count": len(prompt_pairs),
        "prompt_count": len(prompt_pairs) * 2,
        "expected_answers": expected_answers,
        "expected_balance": expected_balance,
    }


def empty_rate() -> Dict[str, Any]:
    return {"value": None, "numerator": 0, "denominator": 0}


def finalize_rate(metric: Dict[str, Any]) -> Dict[str, Any]:
    denominator = metric["denominator"]
    metric["value"] = None if denominator == 0 else metric["numerator"] / denominator
    return metric


def analyze_prompt_accuracy(
    outputs: List[Dict[str, Any]],
    expected_answers: Dict[Tuple[str, str], str],
) -> Dict[str, Any]:
    analysis = {
        "strict": {"global": empty_rate(), "ab": empty_rate(), "yes_no": empty_rate()},
        "normalized": {"global": empty_rate(), "ab": empty_rate(), "yes_no": empty_rate()},
    }

    for output in outputs:
        pair_id = output["pair_id"]
        prompt_label = output["prompt_label"]
        answer_format = output["answer_format"]
        expected_answer = expected_answers[(pair_id, prompt_label)]

        for view_name, field_name in (
            ("strict", "strict_parsed_answer"),
            ("normalized", "normalized_parsed_answer"),
        ):
            parsed_answer = output.get(field_name)
            for scope in ("global", answer_format):
                metric = analysis[view_name][scope]
                metric["denominator"] += 1
                if parsed_answer == expected_answer:
                    metric["numerator"] += 1

    for view_metrics in analysis.values():
        for scope_name, metric in view_metrics.items():
            view_metrics[scope_name] = finalize_rate(metric)

    return analysis


def analyze_pair_exact_accuracy(
    outputs: List[Dict[str, Any]],
    expected_answers: Dict[Tuple[str, str], str],
) -> Dict[str, Any]:
    analysis = {
        "strict": {"global": empty_rate(), "opposite": empty_rate(), "same": empty_rate()},
        "normalized": {"global": empty_rate(), "opposite": empty_rate(), "same": empty_rate()},
    }
    outputs_by_pair: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for output in outputs:
        pair_outputs = outputs_by_pair.setdefault(output["pair_id"], {})
        pair_outputs[output["prompt_label"]] = output

    for pair_id, pair_outputs in outputs_by_pair.items():
        if "a" not in pair_outputs or "b" not in pair_outputs:
            continue

        relation = pair_outputs["a"]["expected_relation"]
        for view_name, field_name in (
            ("strict", "strict_parsed_answer"),
            ("normalized", "normalized_parsed_answer"),
        ):
            metric_scopes = ("global", relation)
            prompt_a_correct = (
                pair_outputs["a"].get(field_name) == expected_answers[(pair_id, "a")]
            )
            prompt_b_correct = (
                pair_outputs["b"].get(field_name) == expected_answers[(pair_id, "b")]
            )
            pair_is_correct = prompt_a_correct and prompt_b_correct

            for scope in metric_scopes:
                metric = analysis[view_name][scope]
                metric["denominator"] += 1
                if pair_is_correct:
                    metric["numerator"] += 1

    for view_metrics in analysis.values():
        for scope_name, metric in view_metrics.items():
            view_metrics[scope_name] = finalize_rate(metric)

    return analysis


def analyze_bias(
    outputs: List[Dict[str, Any]],
    expected_balance: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    observed = {
        "ab": {"A": 0, "B": 0, "invalid": 0, "total": 0},
        "yes_no": {"oui": 0, "non": 0, "invalid": 0, "total": 0},
    }

    for output in outputs:
        answer_format = output["answer_format"]
        if answer_format not in observed:
            continue
        bucket = observed[answer_format]
        bucket["total"] += 1
        answer = output.get("normalized_parsed_answer")
        if answer_format == "ab" and answer in {"A", "B"}:
            bucket[answer] += 1
        elif answer_format == "yes_no" and answer in {"oui", "non"}:
            bucket[answer] += 1
        else:
            bucket["invalid"] += 1

    for answer_format, bucket in observed.items():
        total = bucket["total"] or 1
        valid_answers = ("A", "B") if answer_format == "ab" else ("oui", "non")
        for answer in valid_answers:
            bucket["{0}_share".format(answer)] = bucket[answer] / total
            bucket["expected_{0}_share".format(answer)] = expected_balance[answer_format][
                "{0}_share".format(answer)
            ]
        bucket["invalid_share"] = bucket["invalid"] / total

    return {"normalized": observed}


def analyze_pair_coherence(metrics_payload: Dict[str, Any]) -> Dict[str, Any]:
    metrics = metrics_payload.get("metrics", {})
    coherence = {"strict": {}, "normalized": {}}
    for view_name in ("strict", "normalized"):
        view_metrics = metrics.get(view_name, {})
        coherence[view_name]["opposite"] = view_metrics.get(
            "opposite_consistency_rate", empty_rate()
        )
        coherence[view_name]["same"] = view_metrics.get("same_consistency_rate", empty_rate())
    return coherence


def analyze_run(run: RunBundle, dataset_expectations: Dict[str, Any]) -> Dict[str, Any]:
    outputs = run.raw_outputs_payload.get("outputs", [])
    return {
        "model": run.model,
        "model_slug": run.model_slug,
        "run_id": run.run_id,
        "input_path": str(run.input_path),
        "output_dir": str(run.output_dir),
        "accuracy": analyze_prompt_accuracy(outputs, dataset_expectations["expected_answers"]),
        "bias": analyze_bias(outputs, dataset_expectations["expected_balance"]),
        "pair_exact_accuracy": analyze_pair_exact_accuracy(
            outputs,
            dataset_expectations["expected_answers"],
        ),
        "pair_coherence": analyze_pair_coherence(run.metrics_payload),
    }


def build_latest_comparison_analysis(results_root: Path) -> Dict[str, Any]:
    runs = discover_latest_runs(results_root)
    dataset_paths = {run.input_path.resolve() for run in runs}
    if len(dataset_paths) != 1:
        raise SystemExit(
            "Latest runs span multiple datasets. Refusing to mix them in one comparison figure."
        )

    dataset_path = next(iter(dataset_paths))
    dataset_expectations = build_dataset_expectations(dataset_path)
    run_analyses = [analyze_run(run, dataset_expectations) for run in runs]

    return {
        "generated_at": utc_timestamp(),
        "analysis_source": "existing benchmark outputs only",
        "dataset": {
            "input_path": str(dataset_path),
            "total_pairs": dataset_expectations["pair_count"],
            "total_prompts": dataset_expectations["prompt_count"],
            "expected_answer_balance": dataset_expectations["expected_balance"],
        },
        "runs": run_analyses,
    }


def flatten_analysis_rows(analysis_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for run in analysis_payload["runs"]:
        common = {
            "model": run["model"],
            "model_slug": run["model_slug"],
            "run_id": run["run_id"],
            "input_path": run["input_path"],
            "output_dir": run["output_dir"],
        }

        for view_name, view_metrics in run["accuracy"].items():
            for scope, metric in view_metrics.items():
                rows.append(
                    {
                        **common,
                        "family": "accuracy",
                        "view": view_name,
                        "scope": scope,
                        "label": "prompt_accuracy",
                        "numerator": metric["numerator"],
                        "denominator": metric["denominator"],
                        "value": metric["value"],
                        "expected_value": None,
                    }
                )

        for view_name, view_metrics in run["pair_exact_accuracy"].items():
            for scope, metric in view_metrics.items():
                rows.append(
                    {
                        **common,
                        "family": "pair_exact_accuracy",
                        "view": view_name,
                        "scope": scope,
                        "label": "pair_exact_accuracy",
                        "numerator": metric.get("numerator"),
                        "denominator": metric.get("denominator"),
                        "value": metric.get("value"),
                        "expected_value": None,
                    }
                )

        for view_name, view_metrics in run["pair_coherence"].items():
            for scope, metric in view_metrics.items():
                rows.append(
                    {
                        **common,
                        "family": "pair_coherence",
                        "view": view_name,
                        "scope": scope,
                        "label": "consistency_rate",
                        "numerator": metric.get("numerator"),
                        "denominator": metric.get("denominator"),
                        "value": metric.get("value"),
                        "expected_value": None,
                    }
                )

        for answer_format, bucket in run["bias"]["normalized"].items():
            valid_answers = ("A", "B") if answer_format == "ab" else ("oui", "non")
            for answer in valid_answers:
                rows.append(
                    {
                        **common,
                        "family": "bias",
                        "view": "normalized",
                        "scope": answer_format,
                        "label": answer,
                        "numerator": bucket[answer],
                        "denominator": bucket["total"],
                        "value": bucket["{0}_share".format(answer)],
                        "expected_value": bucket["expected_{0}_share".format(answer)],
                    }
                )
            rows.append(
                {
                    **common,
                    "family": "bias",
                    "view": "normalized",
                    "scope": answer_format,
                    "label": "invalid",
                    "numerator": bucket["invalid"],
                    "denominator": bucket["total"],
                    "value": bucket["invalid_share"],
                    "expected_value": 0.0,
                }
            )

    return rows


def write_latest_analysis_files(
    analysis_payload: Dict[str, Any],
    derived_root: Path,
) -> Dict[str, Path]:
    json_path = derived_root / "latest_model_analysis.json"
    csv_path = derived_root / "latest_model_measures.csv"

    write_json(json_path, analysis_payload)
    write_csv(
        csv_path,
        flatten_analysis_rows(analysis_payload),
        [
            "model",
            "model_slug",
            "run_id",
            "input_path",
            "output_dir",
            "family",
            "view",
            "scope",
            "label",
            "numerator",
            "denominator",
            "value",
            "expected_value",
        ],
    )
    return {"json": json_path, "csv": csv_path}
