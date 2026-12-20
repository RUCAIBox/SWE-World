#!/usr/bin/env python3
"""Audit how well simulated rewards rank candidates by real test outcomes."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


def _get_instance_id(item: dict[str, Any]) -> str:
    if item.get("instance_id") is not None:
        return str(item["instance_id"])
    for key in ("ds", "metadata"):
        nested = item.get(key)
        if isinstance(nested, dict) and nested.get("instance_id") is not None:
            return str(nested["instance_id"])
    raise ValueError("missing instance_id")


def _get_real_reward(item: dict[str, Any]) -> int:
    for key in ("real_reward", "eval_reward"):
        value = item.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            raise ValueError(f"{key} must be the binary value 0 or 1")
        try:
            reward = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be the binary value 0 or 1") from exc
        if reward not in (0.0, 1.0):
            raise ValueError(f"{key} must be the binary value 0 or 1")
        return int(reward)
    raise ValueError("missing real_reward or eval_reward")


def _get_predicted_score(item: dict[str, Any]) -> float | None:
    value = item.get("simulated_reward_avg")
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("simulated_reward_avg must be a finite number")
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("simulated_reward_avg must be a finite number") from exc
    if not math.isfinite(score):
        raise ValueError("simulated_reward_avg must be a finite number")
    return score


def _quantile(sorted_values: list[float], probability: float) -> float:
    index = probability * (len(sorted_values) - 1)
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return sorted_values[lower]
    fraction = index - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def _bootstrap_mean_interval(
    values: list[float], samples: int, seed: int
) -> list[float]:
    rng = random.Random(seed)
    estimates = [
        mean(rng.choices(values, k=len(values)))
        for _ in range(samples)
    ]
    estimates.sort()
    return [_quantile(estimates, 0.025), _quantile(estimates, 0.975)]


def analyze_records(
    records: Iterable[dict[str, Any]],
    bootstrap_samples: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Calculate task-paired ranking metrics from candidate result records."""
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")

    buckets: dict[str, list[tuple[float, int]]] = defaultdict(list)
    unscored_candidates = 0
    total_records = 0

    for item in records:
        total_records += 1
        if not isinstance(item, dict):
            raise ValueError("each JSONL record must be an object")
        instance_id = _get_instance_id(item)
        score = _get_predicted_score(item)
        if score is None:
            unscored_candidates += 1
            buckets.setdefault(instance_id, [])
            continue
        reward = _get_real_reward(item)
        buckets[instance_id].append((score, reward))

    if total_records == 0:
        raise ValueError("no candidate records found")

    per_instance: list[dict[str, Any]] = []
    pairwise_correct = 0.0
    pairwise_pairs = 0
    pairwise_task_accuracies: list[float] = []

    for instance_id in sorted(buckets):
        candidates = buckets[instance_id]
        if not candidates:
            continue

        top_score = max(score for score, _ in candidates)
        top_rewards = [
            reward for score, reward in candidates if score == top_score
        ]
        top_expected_reward = mean(top_rewards)
        random_expected_reward = mean(reward for _, reward in candidates)
        oracle_reward = max(reward for _, reward in candidates)

        task_pairwise_correct = 0.0
        task_pairwise_pairs = 0
        for index, (left_score, left_reward) in enumerate(candidates):
            for right_score, right_reward in candidates[index + 1 :]:
                if left_reward == right_reward:
                    continue
                task_pairwise_pairs += 1
                if left_score == right_score:
                    task_pairwise_correct += 0.5
                elif (left_score > right_score) == (left_reward > right_reward):
                    task_pairwise_correct += 1.0

        pairwise_correct += task_pairwise_correct
        pairwise_pairs += task_pairwise_pairs
        if task_pairwise_pairs:
            pairwise_task_accuracies.append(
                task_pairwise_correct / task_pairwise_pairs
            )

        per_instance.append(
            {
                "instance_id": instance_id,
                "candidate_count": len(candidates),
                "top_score_tie_count": len(top_rewards),
                "top_score_expected_reward": top_expected_reward,
                "random_expected_reward": random_expected_reward,
                "oracle_reward": oracle_reward,
                "regret": oracle_reward - top_expected_reward,
                "pairwise_accuracy": (
                    task_pairwise_correct / task_pairwise_pairs
                    if task_pairwise_pairs
                    else None
                ),
                "pairwise_comparable_pairs": task_pairwise_pairs,
            }
        )

    differences = [
        row["top_score_expected_reward"] - row["random_expected_reward"]
        for row in per_instance
    ]
    scored_candidates = sum(row["candidate_count"] for row in per_instance)
    scored_instances = len(per_instance)
    total_instances = len(buckets)
    top_successes = sum(row["top_score_expected_reward"] for row in per_instance)

    def scored_mean(key: str) -> float | None:
        return mean(row[key] for row in per_instance) if per_instance else None

    return {
        "total_records": total_records,
        "total_instances": total_instances,
        "scored_instances": scored_instances,
        "unscored_instances": total_instances - scored_instances,
        "scored_candidates": scored_candidates,
        "unscored_candidates": unscored_candidates,
        "instance_score_coverage": scored_instances / total_instances,
        "candidate_score_coverage": scored_candidates / total_records,
        "mean_scored_candidates_per_instance": scored_mean("candidate_count"),
        "top_score_expected_success_rate": scored_mean("top_score_expected_reward"),
        "top_score_expected_success_rate_all_instances": top_successes / total_instances,
        "random_expected_success_rate": scored_mean("random_expected_reward"),
        "candidate_pool_oracle_success_rate": scored_mean("oracle_reward"),
        "mean_oracle_regret": scored_mean("regret"),
        "top_score_minus_random_success_rate": mean(differences) if differences else None,
        "top_score_minus_random_bootstrap_95_ci": (
            _bootstrap_mean_interval(differences, bootstrap_samples, seed)
            if differences
            else None
        ),
        "top_score_tie_instance_rate": (
            mean(row["top_score_tie_count"] > 1 for row in per_instance)
            if per_instance
            else None
        ),
        "pairwise_ranking_accuracy_micro": (
            pairwise_correct / pairwise_pairs if pairwise_pairs else None
        ),
        "pairwise_ranking_accuracy_macro": (
            mean(pairwise_task_accuracies) if pairwise_task_accuracies else None
        ),
        "pairwise_comparable_pairs": pairwise_pairs,
        "pairwise_comparable_instance_count": len(pairwise_task_accuracies),
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
        "per_instance": per_instance,
    }


def read_jsonl(paths: list[Path]) -> Iterable[dict[str, Any]]:
    for path in paths:
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}:{line_number}: invalid JSON: {exc.msg}"
                    ) from exc
                if not isinstance(item, dict):
                    raise ValueError(f"{path}:{line_number}: record must be an object")
                try:
                    _get_instance_id(item)
                    score = _get_predicted_score(item)
                    if score is not None:
                        _get_real_reward(item)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
                yield item


def read_input_ids(path: Path) -> set[str]:
    """Read IDs from the corresponding scorer input, whether JSON or JSONL."""
    with path.open("r", encoding="utf-8") as file:
        first = next((line.lstrip() for line in file if line.strip()), "")
        if first.startswith("["):
            file.seek(0)
            records = json.load(file)
        else:
            records = read_jsonl([path])
        ids = set()
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f"{path}: record must be an object")
            instance_id = _get_instance_id(record)
            if instance_id in ids:
                raise ValueError(f"{path}: duplicate input instance_id {instance_id!r}")
            ids.add(instance_id)
    return ids


def include_unscored(
    scored_paths: list[Path], candidate_paths: list[Path]
) -> Iterable[dict[str, Any]]:
    for scored_path, candidate_path in zip(scored_paths, candidate_paths, strict=True):
        pending = read_input_ids(candidate_path)
        for item in read_jsonl([scored_path]):
            instance_id = _get_instance_id(item)
            if instance_id not in pending:
                raise ValueError(
                    f"{scored_path}: unexpected or duplicate instance_id {instance_id!r}"
                    f" for candidate input {candidate_path}"
                )
            pending.remove(instance_id)
            yield item
        for instance_id in sorted(pending):
            yield {"instance_id": instance_id}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit simulated-reward ranking against real candidate outcomes."
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Candidate result JSONL files")
    parser.add_argument(
        "--candidate-input", action="append", type=Path,
        help="Original scorer input; repeat once per result file, in the same order",
    )
    parser.add_argument("--output-json", type=Path, help="Optional summary output path")
    parser.add_argument(
        "--bootstrap-samples", type=int, default=2000, help="Task bootstrap replicates"
    )
    parser.add_argument("--seed", type=int, default=2026, help="Bootstrap random seed")
    args = parser.parse_args()

    if args.candidate_input is not None:
        if len(args.candidate_input) != len(args.inputs):
            parser.error("pass one --candidate-input per result file")
        records = include_unscored(args.inputs, args.candidate_input)
    else:
        records = read_jsonl(args.inputs)
    summary = analyze_records(
        records,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    rendered = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
