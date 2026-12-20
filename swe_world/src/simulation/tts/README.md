
# Test-Time Scaling (TTS) with SWR

This directory provides a Docker-free Test-Time Scaling (TTS) pipeline using the SWE-World Reward Model (SWR).

TTS workflow:

1. Sample K trajectories (collect mode)
2. Extract reward contexts
3. Compute simulated rewards
4. Select best candidate and compute Pass@K

---

## 1️⃣ Sample K Trajectories

Run the SWE agent in `collect` mode and sample K times per instance:

```bash
bash ../../../scripts/run_mode_collect.sh
````

Make sure `execution_mode=collect`.

---

## 2️⃣ Collect Reward Context

Extract reward contexts from trajectories:

```bash
python 0_collect_reward_context.py
```

---

## 3️⃣ Compute Simulated Reward

Multi-score version (recommended):

```bash
python 1_get_swr_multi_reward.py \
  --input_path reward_contexts.jsonl \
  --config_path /path/to/simulator.yaml \
  --tokenizer_path /path/to/tokenizer \
  --output_path results/scored.jsonl
```

Single-score version:

```bash
python 1_get_swr_single_reward.py
```

Multi-score mode:

* Runs SWR multiple times
* Filters invalid simulations
* Computes `simulated_reward_avg`

### Optional limits for slow votes

Add `--vote-timeout-seconds 30` to shorten individual requests and
`--candidate-budget-seconds 60` to share an elapsed-time budget across all
votes for a candidate. The numbers are examples, not recommended defaults.
Without either flag, each candidate still requests its configured vote count
with the existing per-request timeout.

The candidate budget starts at vote collection, after worker initialization
and queueing. It includes inter-vote pauses. Each request receives the
shorter of the remaining candidate budget and its per-vote timeout.
In-flight cancellation depends on the provider: a late result is discarded
and no more votes are scheduled, but the flag cannot interrupt a stuck
provider or enforce a hard wall-clock limit.

Each scored row adds `sim_attempted_runs`, `sim_elapsed_seconds`, and
`sim_budget_exhausted`. Candidates with no usable vote remain absent from
the score file; the runner logs them and counts deadline exhaustion even
for these candidates. When comparing policies, use a distinct output file
for each policy and count unscored candidates against the original input
pool. Comparing only emitted rows can hide a loss of coverage.

Run the dependency-free synthetic replay and focused tests:

```bash
python replay_swr_fail_slow.py
python -m unittest test_swr_vote_budget
```

The replay holds 224 four-candidate pools and their votes fixed across
policies. It uses a virtual clock and a transport that honors timeouts.
It reports tail worker time, retained votes, coverage, and tie-averaged
selection success. It is a stress test, not a model or provider benchmark:
cutting redundant late votes saves time, but cutting decisive late votes
can turn a correct ranking into a tie. A short per-vote timeout can also
leave room for later votes when the first request stalls.

---

## 4️⃣ Compute Final TTS Result (Pass@K)

Select the candidate with the highest `simulated_reward_avg` per `instance_id`:

```bash
python 2_get_tts_score.py
```

Outputs:

* Final Pass@K (reward=1 ratio)
* Average effective K
* Selected best candidates (JSONL)

---

Conceptually:

Issue → {Trajectory₁ ... Trajectoryₖ}
→ SWR scoring
→ Select max avg score
→ Final reward
