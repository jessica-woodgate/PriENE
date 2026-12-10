# harvest learning-parameter sweep learning, step A2

30 runs: 30 trained, 0 stopped early, 30 validated (500 episodes at validation seed 3000).

Score: the mean of M4_total, M5_robustness, each relative to A1:c00's mean over its seeds; a configuration's score is the mean over its seeds (docs/learning_sweep.md §1).

**Best: A1:c04.**

## Ranking

| label | learning_rate | gamma | exploration_episodes | target_update_interval | max_experiences | hidden_units | batch_size | seeds | validated | score | sd | M4_total | M5_robustness | all_converged | episodes | changes | excluded | tied_with_best | rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1:c04 | 0.000677 | 0.95 | 2000 | 100 | 25000 | 128 | 64 | 3 | 3 | 1.009 | 0.0005667 | 157.7 | 177 | True | 3500 | 4 |  | True | 1 |
| c07 | 0.000677 | 0.95 | 2000 | 100 | 25000 | 128 | 32 | 3 | 3 | 1.009 | 0.001317 | 157.6 | 176.9 | True | 3833 | 5 |  | True | 2 |
| c06 | 0.000677 | 0.95 | 2000 | 100 | 25000 | 256 | 64 | 3 | 3 | 1.008 | 0.002089 | 157.4 | 176.8 | True | 3933 | 5 |  | False | 3 |
| c02 | 0.00135 | 0.95 | 2000 | 100 | 25000 | 128 | 64 | 3 | 3 | 1.007 | 0.0027 | 157.2 | 176.6 | True | 3667 | 4 |  | False | 4 |
| c08 | 0.000677 | 0.95 | 2000 | 100 | 25000 | 128 | 128 | 3 | 3 | 1.006 | 0.001448 | 157.1 | 176.7 | True | 3733 | 5 |  | False | 5 |
| c01 | 0.000338 | 0.95 | 2000 | 100 | 25000 | 128 | 64 | 3 | 3 | 1.006 | 0.006422 | 157.1 | 176.4 | True | 3900 | 4 |  | False | 6 |
| c05 | 0.000677 | 0.95 | 2000 | 100 | 25000 | 64 | 64 | 3 | 3 | 1.003 | 0.01054 | 156.8 | 175.7 | True | 3500 | 5 |  | False | 7 |
| c04 | 0.000677 | 0.97 | 2000 | 100 | 25000 | 128 | 64 | 3 | 3 | 1.001 | 0.007988 | 156.5 | 175.4 | True | 3633 | 5 |  | False | 8 |
| A1:c00 | 0.0001 | 0.95 | 4606 | 50 | 100000 | 128 | 64 | 3 | 3 | 1 | 0.005697 | 156.1 | 175.5 | True | 6600 | 0 |  | False | 9 |
| c03 | 0.000677 | 0.9 | 2000 | 100 | 25000 | 128 | 64 | 3 | 3 | 0.9998 | 0.01117 | 156.2 | 175.3 | True | 3500 | 5 |  | False | 10 |
