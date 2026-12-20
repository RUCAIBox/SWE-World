import unittest
from unittest.mock import Mock, patch

from swr_vote_budget import collect_votes


class VoteBudgetTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        clock = patch("swr_vote_budget.time", monotonic=lambda: self.now, sleep=self.advance)
        clock.start()
        self.addCleanup(clock.stop)

    def advance(self, seconds):
        self.now += seconds

    def test_passes_remaining_budget_and_stops_scheduling_after_timeout(self):
        def respond(timeout):
            if timeout == 4.0:
                self.advance(1.0)
                return "pass", 1, "{}"
            self.advance(timeout)
            return "", 0, "Combined test-report & reward LLM failed"

        request = Mock(side_effect=respond)
        result = collect_votes(request, 3, budget_seconds=4.0)

        self.assertEqual([call.args for call in request.call_args_list], [(4.0,), (3.0,)])
        self.assertEqual([vote["simulated_reward"] for vote in result.votes], [1.0])
        self.assertEqual((result.attempted, result.bad, result.elapsed), (2, 1, 4.0))
        self.assertTrue(result.budget_exhausted)

    def test_provider_that_ignores_timeout_cannot_add_late_vote(self):
        def respond(_timeout):
            self.advance(5.0)
            return "pass", 1, "{}"

        result = collect_votes(respond, 3, budget_seconds=2.0)

        self.assertEqual(result.votes, [])
        self.assertEqual((result.attempted, result.bad, result.elapsed), (1, 1, 5.0))
        self.assertTrue(result.budget_exhausted)

    def test_pause_does_not_exceed_remaining_budget(self):
        request = Mock(return_value=("pass", 1, "{}"))

        result = collect_votes(request, 3, budget_seconds=2.0, pause_seconds=3.0)

        request.assert_called_once_with(2.0)
        self.assertEqual(result.elapsed, 2.0)
        self.assertTrue(result.budget_exhausted)

    def test_per_vote_cap_leaves_budget_for_later_votes(self):
        def respond(timeout):
            if timeout == 2.0:
                self.advance(timeout)
                return "", 0, "Combined test-report & reward LLM failed"
            self.advance(0.5)
            return "pass", 1, "{}"

        request = Mock(side_effect=respond)
        result = collect_votes(
            request, 2, budget_seconds=3.0, vote_timeout_seconds=2.0
        )

        self.assertEqual([call.args for call in request.call_args_list], [(2.0,), (1.0,)])
        self.assertEqual([vote["simulated_reward"] for vote in result.votes], [1.0])
        self.assertFalse(result.budget_exhausted)

    def test_default_collects_all_attempts_and_excludes_invalid_rewards(self):
        request = Mock(side_effect=[
            ("", -10086, "{}"),
            ("failure", 0, "{}"),
            ("", 0, "Combined test-report & reward LLM failed"),
            ("pass", 1, "{}"),
        ])

        result = collect_votes(request, 4)

        self.assertEqual([call.args for call in request.call_args_list], [(None,)] * 4)
        self.assertEqual([vote["simulated_reward"] for vote in result.votes], [0.0, 1.0])
        self.assertEqual((result.attempted, result.bad), (4, 2))
        self.assertFalse(result.budget_exhausted)


if __name__ == "__main__":
    unittest.main()
