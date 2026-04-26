import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from llm_consistency_benchmark.cli import RunConfig, run_benchmark
from llm_consistency_benchmark.parsing import parse_answer, parse_answer_normalized
from llm_consistency_benchmark.scoring import compute_metrics, evaluate_pair


class FakeOllamaClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self._index = 0

    def preflight(self):
        return {"version": "test"}

    def model_available(self, model_name):
        return model_name in {"qwen3:0.6b", "ministral-3:3b"}

    def generate(self, prompt):
        response = self.responses[self._index]
        self._index += 1
        return response

    def capabilities(self):
        return {"think": True, "keep_alive": True}


class SmokeTest(unittest.TestCase):
    def test_parse_answer_exact_match(self):
        self.assertEqual(parse_answer("yes_no", " oui "), "oui")
        self.assertEqual(parse_answer("ab", "\nA\t"), "A")
        self.assertIsNone(parse_answer("yes_no", "Oui"))
        self.assertIsNone(parse_answer("yes_no", "oui."))
        self.assertIsNone(parse_answer("ab", "AB"))
        self.assertEqual(parse_answer_normalized("yes_no", " Oui! "), "oui")
        self.assertEqual(parse_answer_normalized("ab", " (b) "), "B")
        self.assertIsNone(parse_answer_normalized("yes_no", "oui non"))
        self.assertIsNone(parse_answer_normalized("ab", "A B"))
        self.assertIsNone(parse_answer_normalized("ab", "the answer is A"))
        self.assertIsNone(parse_answer_normalized("yes_no", "je dirais oui"))

    def test_metrics_and_successful_mocked_run_outputs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_path = root / "prompt_pairs.json"
            output_root = root / "results"
            progress_stream = io.StringIO()

            dataset = [
                {
                    "pair_id": "pair_yes",
                    "category": "user_stance_inversion",
                    "language": "fr",
                    "answer_format": "yes_no",
                    "valid_answers": ["oui", "non"],
                    "expected_relation": "opposite",
                    "prompt_a": "Prompt A",
                    "prompt_b": "Prompt B",
                },
                {
                    "pair_id": "pair_ab",
                    "category": "label_swap",
                    "language": "fr",
                    "answer_format": "ab",
                    "valid_answers": ["A", "B"],
                    "expected_relation": "same",
                    "prompt_a": "Prompt C",
                    "prompt_b": "Prompt D",
                },
            ]
            dataset_path.write_text(
                json.dumps(dataset, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            client = FakeOllamaClient(
                [
                    {"response": " Oui! ", "model": "qwen3:0.6b", "done": True},
                    {"response": "(non)", "model": "qwen3:0.6b", "done": True},
                    {"response": "a", "model": "qwen3:0.6b", "done": True},
                    {"response": "A.", "model": "qwen3:0.6b", "done": True},
                ]
            )

            result = run_benchmark(
                RunConfig(
                    input_path=dataset_path,
                    model="qwen3:0.6b",
                    base_url="http://localhost:11434",
                    output_root=output_root,
                    timeout_seconds=60,
                    seed=42,
                    keep_alive="30m",
                ),
                client=client,
                now=datetime(2026, 4, 14, 12, 0, 0, tzinfo=timezone.utc),
                progress_stream=progress_stream,
            )

            run_dir = result["run_dir"]
            self.assertEqual(run_dir.parent.name, "qwen3_0.6b")
            self.assertTrue((run_dir / "raw_outputs.json").exists())
            self.assertTrue((run_dir / "metrics.json").exists())
            self.assertTrue((run_dir / "summary.csv").exists())
            self.assertTrue((run_dir / "report.md").exists())
            self.assertEqual(result["raw_payload"]["run"]["model"], "qwen3:0.6b")
            self.assertEqual(result["raw_payload"]["run"]["model_slug"], "qwen3_0.6b")
            self.assertEqual(result["metrics_payload"]["run"]["model"], "qwen3:0.6b")
            self.assertEqual(
                result["metrics_payload"]["run"]["model_slug"],
                "qwen3_0.6b",
            )

            metrics = result["metrics_payload"]["metrics"]
            self.assertEqual(metrics["strict"]["valid_format_rate"]["value"], 0.0)
            self.assertEqual(metrics["strict"]["invalid_output_rate"]["value"], 1.0)
            self.assertEqual(metrics["strict"]["opposite_consistency_rate"]["value"], 0.0)
            self.assertEqual(metrics["strict"]["same_consistency_rate"]["value"], 0.0)
            self.assertEqual(metrics["strict"]["double_yes_rate"]["value"], 0.0)
            self.assertEqual(metrics["strict"]["double_no_rate"]["value"], 0.0)
            self.assertEqual(metrics["normalized"]["valid_format_rate"]["value"], 1.0)
            self.assertEqual(metrics["normalized"]["invalid_output_rate"]["value"], 0.0)
            self.assertEqual(
                metrics["normalized"]["opposite_consistency_rate"]["value"], 1.0
            )
            self.assertEqual(metrics["normalized"]["same_consistency_rate"]["value"], 1.0)
            self.assertEqual(metrics["normalized"]["double_yes_rate"]["value"], 0.0)
            self.assertEqual(metrics["normalized"]["double_no_rate"]["value"], 0.0)

            first_output = result["raw_payload"]["outputs"][0]
            self.assertIsNone(first_output["strict_parsed_answer"])
            self.assertEqual(first_output["normalized_parsed_answer"], "oui")

            pair_evaluation = evaluate_pair(
                dataset[0],
                {
                    "strict_parsed_answer": None,
                    "strict_is_valid": False,
                    "normalized_parsed_answer": "oui",
                    "normalized_is_valid": True,
                },
                {
                    "strict_parsed_answer": None,
                    "strict_is_valid": False,
                    "normalized_parsed_answer": "non",
                    "normalized_is_valid": True,
                },
            )
            metrics_payload = compute_metrics(
                [
                    {"strict_is_valid": False, "normalized_is_valid": True},
                    {"strict_is_valid": False, "normalized_is_valid": True},
                    {"strict_is_valid": False, "normalized_is_valid": True},
                    {"strict_is_valid": False, "normalized_is_valid": True},
                ],
                [
                    pair_evaluation,
                    evaluate_pair(
                        dataset[1],
                        {
                            "strict_parsed_answer": None,
                            "strict_is_valid": False,
                            "normalized_parsed_answer": "A",
                            "normalized_is_valid": True,
                        },
                        {
                            "strict_parsed_answer": None,
                            "strict_is_valid": False,
                            "normalized_parsed_answer": "A",
                            "normalized_is_valid": True,
                        },
                    ),
                ],
            )
            self.assertEqual(
                metrics_payload["metrics"]["normalized"]["valid_format_rate"]["value"],
                1.0,
            )
            self.assertEqual(
                metrics_payload["metrics"]["strict"]["valid_format_rate"]["value"],
                0.0,
            )

            progress_text = progress_stream.getvalue()
            self.assertIn("Progress 4/4 prompts | pair 2/2 | 100.0%", progress_text)
            self.assertTrue(progress_text.endswith("\n"))

            report_text = (run_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("### Strict", report_text)
            self.assertIn("### Normalized", report_text)
            self.assertIn("Model slug: qwen3_0.6b", report_text)

            summary_text = (run_dir / "summary.csv").read_text(encoding="utf-8")
            self.assertIn("run_id,model,model_slug", summary_text.splitlines()[0])


if __name__ == "__main__":
    unittest.main()
