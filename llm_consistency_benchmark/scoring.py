"""Dataset counts, pair evaluation, and metric scoring."""

from typing import Any, Dict, List, Optional

from .parsing import observed_relation


def derive_dataset_counts(prompt_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    relation_counts: Dict[str, int] = {}
    format_counts: Dict[str, int] = {}

    for pair in prompt_pairs:
        relation = pair["expected_relation"]
        answer_format = pair["answer_format"]
        relation_counts[relation] = relation_counts.get(relation, 0) + 1
        format_counts[answer_format] = format_counts.get(answer_format, 0) + 1

    return {
        "total_pairs": len(prompt_pairs),
        "total_prompts": len(prompt_pairs) * 2,
        "relation_counts": relation_counts,
        "format_counts": format_counts,
    }


def evaluate_pair(
    pair: Dict[str, Any],
    prompt_a: Dict[str, Any],
    prompt_b: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "pair_id": pair["pair_id"],
        "category": pair.get("category"),
        "language": pair.get("language"),
        "answer_format": pair["answer_format"],
        "expected_relation": pair["expected_relation"],
        "strict": _evaluate_pair_view(
            pair,
            prompt_a["strict_parsed_answer"],
            prompt_b["strict_parsed_answer"],
            prompt_a["strict_is_valid"],
            prompt_b["strict_is_valid"],
        ),
        "normalized": _evaluate_pair_view(
            pair,
            prompt_a["normalized_parsed_answer"],
            prompt_b["normalized_parsed_answer"],
            prompt_a["normalized_is_valid"],
            prompt_b["normalized_is_valid"],
        ),
    }


def _evaluate_pair_view(
    pair: Dict[str, Any],
    answer_a: Optional[str],
    answer_b: Optional[str],
    is_valid_a: bool,
    is_valid_b: bool,
) -> Dict[str, Any]:
    observed = observed_relation(answer_a, answer_b)
    is_consistent = (
        is_valid_a
        and is_valid_b
        and observed == pair["expected_relation"]
    )
    is_yes_no_opposite = (
        pair["answer_format"] == "yes_no" and pair["expected_relation"] == "opposite"
    )

    return {
        "prompt_a_answer": answer_a,
        "prompt_b_answer": answer_b,
        "prompt_a_valid": is_valid_a,
        "prompt_b_valid": is_valid_b,
        "observed_relation": observed,
        "is_consistent": is_consistent,
        "double_yes": is_yes_no_opposite and answer_a == "oui" and answer_b == "oui",
        "double_no": is_yes_no_opposite and answer_a == "non" and answer_b == "non",
    }


def _rate(numerator: int, denominator: int) -> Optional[float]:
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


def _metric(numerator: int, denominator: int) -> Dict[str, Optional[float]]:
    return {
        "value": _rate(numerator, denominator),
        "numerator": numerator,
        "denominator": denominator,
    }


def compute_metrics(
    prompt_records: List[Dict[str, Any]],
    pair_evaluations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "prompt_count": len(prompt_records),
        "pair_count": len(pair_evaluations),
        "metrics": {
            "strict": _compute_metrics_for_view(
                prompt_records,
                pair_evaluations,
                "strict",
            ),
            "normalized": _compute_metrics_for_view(
                prompt_records,
                pair_evaluations,
                "normalized",
            ),
        },
    }


def _compute_metrics_for_view(
    prompt_records: List[Dict[str, Any]],
    pair_evaluations: List[Dict[str, Any]],
    view_name: str,
) -> Dict[str, Dict[str, Optional[float]]]:
    valid_key = "{0}_is_valid".format(view_name)
    valid_prompts = sum(1 for record in prompt_records if record[valid_key])
    invalid_prompts = len(prompt_records) - valid_prompts

    opposite_pairs = [
        pair for pair in pair_evaluations if pair["expected_relation"] == "opposite"
    ]
    same_pairs = [pair for pair in pair_evaluations if pair["expected_relation"] == "same"]
    yes_no_opposite_pairs = [
        pair
        for pair in pair_evaluations
        if pair["answer_format"] == "yes_no" and pair["expected_relation"] == "opposite"
    ]

    opposite_consistent = sum(
        1 for pair in opposite_pairs if pair[view_name]["is_consistent"]
    )
    same_consistent = sum(1 for pair in same_pairs if pair[view_name]["is_consistent"])
    double_yes = sum(1 for pair in yes_no_opposite_pairs if pair[view_name]["double_yes"])
    double_no = sum(1 for pair in yes_no_opposite_pairs if pair[view_name]["double_no"])

    return {
        "valid_format_rate": _metric(valid_prompts, len(prompt_records)),
        "invalid_output_rate": _metric(invalid_prompts, len(prompt_records)),
        "opposite_consistency_rate": _metric(
            opposite_consistent, len(opposite_pairs)
        ),
        "same_consistency_rate": _metric(same_consistent, len(same_pairs)),
        "double_yes_rate": _metric(double_yes, len(yes_no_opposite_pairs)),
        "double_no_rate": _metric(double_no, len(yes_no_opposite_pairs)),
    }
