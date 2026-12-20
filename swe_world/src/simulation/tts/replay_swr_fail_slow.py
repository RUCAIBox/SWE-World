"""Replay fixed candidate pools under transport and candidate deadlines."""

import json
import math
from dataclasses import dataclass
from statistics import mean
from unittest.mock import patch

from swr_vote_budget import collect_votes


@dataclass
class Clock:
    now: float = 0.0

    def monotonic(self) -> float:
        return self.now


def candidate(rewards, durations=(0.25, 0.25, 0.25)):
    return tuple(zip(durations, rewards))


def scenarios(delay):
    wrong = candidate((0, 0, 0))
    right = candidate((1, 1, 1))
    slow_last = (0.25, 0.25, delay)
    slow_first = (delay, 0.25, 0.25)
    slow_twice = (0.25, delay, delay)
    # The first candidate is always the only one that passes real tests.
    return {
        "clean": (right, wrong, wrong, wrong),
        "redundant_late_vote": (candidate((1, 1, 1), slow_last), wrong, wrong, wrong),
        "decisive_late_vote": (candidate((0, 0, 1), slow_last), wrong, wrong, wrong),
        "misleading_late_vote": (
            candidate((1, 0, 0)), candidate((0, 0, 1), slow_last), wrong, wrong
        ),
        "all_first_votes_slow": (
            candidate((1, 1, 1), slow_first),
            *((candidate((0, 0, 0), slow_first),) * 3),
        ),
        "two_slow_votes": (
            candidate((1, 1, 1), slow_twice), wrong, wrong, wrong
        ),
        "moderate_decisive_vote": (
            candidate((0, 1, 0), (0.125, 0.75, 0.125)), wrong, wrong, wrong
        ),
    }


def replay(votes, request_timeout, candidate_budget):
    clock = Clock()
    remaining = iter(votes)

    def request(timeout):
        duration, reward = next(remaining)
        limit = 1200.0 if timeout is None else min(1200.0, timeout)
        clock.now += min(duration, limit)
        if duration >= limit:
            return "", 0, "Combined test-report & reward LLM failed"
        return "simulated test report", reward, "{}"

    with patch("swr_vote_budget.time", clock):
        batch = collect_votes(
            request, len(votes), budget_seconds=candidate_budget,
            vote_timeout_seconds=request_timeout,
        )
    score = mean(vote["simulated_reward"] for vote in batch.votes) if batch.votes else None
    return score, batch.elapsed, len(batch.votes)


def experiment():
    delays = [4.0 + index / 4 for index in range(32)]
    policies = {
        "default": (None, None),
        "request_timeout_0.5s": (0.5, None),
        "candidate_budget_1s": (None, 1.0),
        "candidate_budget_4s": (None, 4.0),
        "combined_0.5s_1s": (0.5, 1.0),
    }
    rows = {}
    for policy, (request_timeout, candidate_budget) in policies.items():
        groups = {}
        for delay in delays:
            for name, pool in scenarios(delay).items():
                groups.setdefault(name, []).append([
                    replay(votes, request_timeout, candidate_budget) for votes in pool
                ])

        metrics = {}
        for name, tasks in (*groups.items(), ("overall", sum(groups.values(), []))):
            elapsed = sorted(seconds for task in tasks for _, seconds, _ in task)
            success = []
            abstentions = 0
            for task in tasks:
                valid = [
                    (index, score) for index, (score, _, _) in enumerate(task)
                    if score is not None
                ]
                if not valid:
                    abstentions += 1
                    success.append(0.0)
                    continue
                best = max(score for _, score in valid)
                top = [index for index, score in valid if score == best]
                success.append(1 / len(top) if 0 in top else 0.0)

            metrics[name] = {
                "tasks": len(tasks),
                "p95_candidate_seconds": elapsed[math.ceil(0.95 * len(elapsed)) - 1],
                "worker_seconds": sum(elapsed),
                "valid_votes": sum(n for task in tasks for _, _, n in task),
                "unscored_candidates": sum(score is None for task in tasks for score, _, _ in task),
                "abstained_tasks": abstentions,
                "tie_averaged_success": mean(success),
            }
        rows[policy] = metrics
    return rows


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
