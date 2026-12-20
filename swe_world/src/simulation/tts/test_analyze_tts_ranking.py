import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from analyze_tts_ranking import analyze_records, include_unscored, read_jsonl


class AnalyzeTtsRankingTests(unittest.TestCase):
    def test_reports_selection_random_oracle_and_pairwise_metrics(self):
        rows = [
            {"instance_id": "solved", "simulated_reward_avg": 0.9, "real_reward": 1},
            {"instance_id": "solved", "simulated_reward_avg": 0.1, "real_reward": 0},
            {"instance_id": "missed", "simulated_reward_avg": 0.1, "real_reward": 1},
            {"instance_id": "missed", "simulated_reward_avg": 0.9, "real_reward": 0},
        ]

        result = analyze_records(rows, bootstrap_samples=100, seed=7)

        self.assertEqual(result["scored_instances"], 2)
        self.assertEqual(result["top_score_expected_success_rate"], 0.5)
        self.assertEqual(result["random_expected_success_rate"], 0.5)
        self.assertEqual(result["candidate_pool_oracle_success_rate"], 1.0)
        self.assertEqual(result["mean_oracle_regret"], 0.5)
        self.assertEqual(result["pairwise_ranking_accuracy_micro"], 0.5)
        self.assertEqual(result["pairwise_comparable_pairs"], 2)

    def test_top_score_ties_are_expected_reward_not_randomly_sampled(self):
        rows = [
            {"instance_id": "tie", "simulated_reward_avg": 0.5, "real_reward": 1},
            {"instance_id": "tie", "simulated_reward_avg": 0.5, "real_reward": 0},
        ]

        result = analyze_records(rows, bootstrap_samples=20)

        self.assertEqual(result["top_score_expected_success_rate"], 0.5)
        self.assertEqual(result["top_score_tie_instance_rate"], 1.0)
        self.assertEqual(result["pairwise_ranking_accuracy_micro"], 0.5)

    def test_unscored_candidates_and_instances_are_reported_separately(self):
        rows = [
            {"instance_id": "scored", "simulated_reward_avg": 0.4, "real_reward": 0},
            {"instance_id": "unscored"},
        ]

        result = analyze_records(rows, bootstrap_samples=20)

        self.assertEqual(result["total_instances"], 2)
        self.assertEqual(result["scored_instances"], 1)
        self.assertEqual(result["unscored_instances"], 1)
        self.assertEqual(result["unscored_candidates"], 1)
        self.assertIsNone(result["pairwise_ranking_accuracy_micro"])

    def test_invalid_or_missing_real_reward_is_not_counted_as_failure(self):
        invalid_rows = [
            {"instance_id": "x", "simulated_reward_avg": 0.1, "real_reward": None}
        ]

        with self.assertRaisesRegex(ValueError, "missing real_reward or eval_reward"):
            analyze_records(invalid_rows, bootstrap_samples=10)

    def test_non_finite_scores_are_rejected(self):
        rows = [
            {"instance_id": "x", "simulated_reward_avg": float("nan"), "real_reward": 1}
        ]

        with self.assertRaisesRegex(ValueError, "finite number"):
            analyze_records(rows, bootstrap_samples=10)

    def test_bootstrap_is_reproducible(self):
        rows = [
            {"instance_id": "a", "simulated_reward_avg": 0.8, "real_reward": 1},
            {"instance_id": "a", "simulated_reward_avg": 0.2, "real_reward": 0},
            {"instance_id": "b", "simulated_reward_avg": 0.1, "real_reward": 0},
            {"instance_id": "b", "simulated_reward_avg": 0.9, "real_reward": 1},
        ]

        first = analyze_records(rows, bootstrap_samples=50, seed=17)
        second = analyze_records(rows, bootstrap_samples=50, seed=17)

        self.assertEqual(
            first["top_score_minus_random_bootstrap_95_ci"],
            second["top_score_minus_random_bootstrap_95_ci"],
        )

    def test_reads_multiple_jsonl_files(self):
        rows = [
            {"instance_id": "x", "simulated_reward_avg": 0.8, "real_reward": 1},
            {"instance_id": "x", "simulated_reward_avg": 0.2, "eval_reward": 0},
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = [Path(temp_dir) / "first.jsonl", Path(temp_dir) / "second.jsonl"]
            for path, row in zip(paths, rows):
                path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            result = analyze_records(read_jsonl(paths), bootstrap_samples=20)

        self.assertEqual(result["scored_instances"], 1)
        self.assertEqual(result["top_score_expected_success_rate"], 1.0)
        self.assertEqual(result["pairwise_ranking_accuracy_micro"], 1.0)

    def test_cli_writes_summary_json(self):
        row = {
            "instance_id": "x",
            "simulated_reward_avg": 0.8,
            "real_reward": 1,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "candidate.jsonl"
            output_path = Path(temp_dir) / "summary.json"
            input_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            completed = subprocess.run(
                [
                    sys.executable,
                    "analyze_tts_ranking.py",
                    str(input_path),
                    "--output-json",
                    str(output_path),
                    "--bootstrap-samples",
                    "20",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertEqual(
                json.loads(completed.stdout)["top_score_expected_success_rate"], 1.0
            )
            self.assertEqual(
                json.loads(output_path.read_text(encoding="utf-8"))[
                    "scored_instances"
                ],
                1,
            )

    def test_original_inputs_restore_candidates_and_tasks_missing_from_results(self):
        scored = {"instance_id": "scored", "simulated_reward_avg": 0.8, "real_reward": 1}
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_input, second_input = root / "first.json", root / "second.jsonl"
            first_output, second_output = root / "first_scored.jsonl", root / "second_scored.jsonl"
            first_input.write_text(
                '[{"instance_id":"scored"},{"ds":{"instance_id":"missing"}}]',
                encoding="utf-8",
            )
            second_input.write_text('{"instance_id":"scored"}\n', encoding="utf-8")
            first_output.write_text(json.dumps(scored), encoding="utf-8")
            second_output.touch()

            result = analyze_records(
                include_unscored([first_output, second_output], [first_input, second_input]),
                bootstrap_samples=20,
            )
            self.assertEqual(result["candidate_score_coverage"], 1 / 3)
            self.assertEqual(result["instance_score_coverage"], 0.5)
            self.assertEqual(result["top_score_expected_success_rate"], 1.0)
            self.assertEqual(result["top_score_expected_success_rate_all_instances"], 0.5)

            first_output.write_text("", encoding="utf-8")
            result = analyze_records(
                include_unscored([first_output, second_output], [first_input, second_input]),
                bootstrap_samples=20,
            )
            self.assertEqual(result["unscored_candidates"], 3)
            self.assertEqual(result["top_score_expected_success_rate_all_instances"], 0.0)
            self.assertIsNone(result["top_score_expected_success_rate"])
            self.assertIsNone(result["top_score_minus_random_bootstrap_95_ci"])

    def test_mismatched_or_duplicate_result_records_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path, output_path = root / "contexts.jsonl", root / "scored.jsonl"
            input_path.write_text('{"instance_id":"expected"}\n', encoding="utf-8")

            for contents in (
                '{"instance_id":"unexpected"}\n',
                '{"instance_id":"expected"}\n{"instance_id":"expected"}\n',
            ):
                with self.subTest(contents=contents):
                    output_path.write_text(contents, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "unexpected or duplicate instance_id"):
                        list(include_unscored([output_path], [input_path]))


if __name__ == "__main__":
    unittest.main()
