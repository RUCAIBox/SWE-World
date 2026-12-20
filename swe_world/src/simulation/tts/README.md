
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
python 1_get_swr_multi_reward.py
```

Single-score version:

```bash
python 1_get_swr_single_reward.py
```

Multi-score mode:

* Runs SWR multiple times
* Filters invalid simulations
* Computes `simulated_reward_avg`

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

## 5. Audit Candidate Ranking

To measure whether simulated rewards rank candidates with better real test
outcomes, analyze the scored candidate files before or alongside TTS selection:

```bash
python analyze_tts_ranking.py run1_sim_reward_multi_score.jsonl \
  run2_sim_reward_multi_score.jsonl \
  --output-json tts_ranking_summary.json
```

Each scored candidate must include an `instance_id` and a binary
`real_reward` or `eval_reward` from real evaluation. Candidates without a
`simulated_reward_avg` are counted as unscored and excluded from ranking.
Missing or non-binary real labels are errors, not failures.

The report includes the tie-averaged top-score success rate, the expected
random-candidate baseline, the candidate-pool oracle ceiling, regret, and
within-instance pairwise ranking accuracy. The oracle is computed over scored
candidates only; exact top-score ties contribute their mean real reward. A
task-level paired bootstrap interval is reported for the top-score minus
random success-rate difference. This tests ranking quality and candidate
coverage; it does not establish that the simulated score is calibrated as a
probability.

Run the dependency-free tests from this directory:

```bash
python -m unittest test_analyze_tts_ranking.py
```

---

Conceptually:

Issue → {Trajectory₁ ... Trajectoryₖ}
→ SWR scoring
→ Select max avg score
→ Final reward
