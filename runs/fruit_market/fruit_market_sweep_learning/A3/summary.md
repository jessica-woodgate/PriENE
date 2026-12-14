# fruit_market learning-parameter sweep learning, step A3

6 runs: 6 trained, 0 stopped early, 6 validated (100 episodes at validation seed 3000).

Score: the mean of env_reward, not_hungry, each relative to c01's mean over its seeds; a configuration's score is the mean over its seeds (docs/learning_sweep.md §1).

Confirmation: A2's best configurations trained again (c01 = A2:c08, c02 = A2:c06); episodes is training's length, until converged or the cap (all_converged says which).

**Best: c01.**

## Ranking

| label | learning_rate | gamma | exploration_episodes | target_update_interval | max_experiences | hidden_units | batch_size | seeds | validated | score | sd | env_reward | not_hungry | all_converged | episodes | changes | excluded | tied_with_best | rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c01 | 0.000125 | 0.99 | 150 | 50 | 300000 | 128 | 128 | 3 | 3 | 1 | 0.06647 | 160.6 | 0.6025 | True | 660 | 5 |  | True | 1 |
| c02 | 0.000125 | 0.99 | 150 | 50 | 300000 | 256 | 64 | 3 | 3 | 1.066 | 0.1685 | 180.6 | 0.6075 | True | 740 | 5 |  | True | 2 |
