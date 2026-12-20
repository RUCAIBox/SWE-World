"""Collect valid SWR votes with an optional per-candidate time budget."""

import time
from dataclasses import dataclass
from typing import Callable, TypedDict


class Vote(TypedDict):
    simulated_reward: float
    sim_test_report: str
    sim_response_content: str


@dataclass
class VoteBatch:
    votes: list[Vote]
    attempted: int
    bad: int
    elapsed: float
    budget_exhausted: bool


def collect_votes(
    request_vote: Callable[[float | None], tuple[str, int, str]],
    count: int,
    *,
    budget_seconds: float | None = None,
    vote_timeout_seconds: float | None = None,
    pause_seconds: float = 0.0,
) -> VoteBatch:
    started = time.monotonic()
    deadline = None if budget_seconds is None else started + budget_seconds
    votes: list[Vote] = []
    attempted = bad = 0
    exhausted = False

    for index in range(count):
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            exhausted = True
            break

        timeout = vote_timeout_seconds
        if remaining is not None:
            timeout = remaining if timeout is None else min(remaining, timeout)
        attempted += 1
        report, reward, response = request_vote(timeout)
        if deadline is not None and time.monotonic() >= deadline:
            bad += 1
            exhausted = True
            break
        if (
            type(reward) is not int
            or reward not in (0, 1)
            or not response
            or "ERROR11111111" in response
            or "Combined test-report & reward LLM failed" in response
        ):
            bad += 1
            continue

        votes.append(
            {
                "simulated_reward": float(reward),
                "sim_test_report": report,
                "sim_response_content": response,
            }
        )
        if pause_seconds > 0 and index + 1 < count:
            pause = pause_seconds
            if deadline is not None:
                pause = min(pause, max(0.0, deadline - time.monotonic()))
            time.sleep(pause)

    return VoteBatch(votes, attempted, bad, time.monotonic() - started, exhausted)
