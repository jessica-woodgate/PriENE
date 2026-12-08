# harvest learning-parameter sweep learning, step A1

48 runs: 39 trained, 9 stopped early, 39 validated (500 episodes at validation seed 3000).

Score: the mean of M4_total, M5_robustness, each relative to c00's mean over its seeds; a configuration's score is the mean over its seeds (docs/learning_sweep.md §1).

**Best: c04.**

## Ranking

| label | learning_rate | gamma | exploration_episodes | target_update_interval | max_experiences | hidden_units | batch_size | seeds | validated | score | sd | M4_total | M5_robustness | all_converged | episodes | changes | excluded | tied_with_best | rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c04 | 0.000677 | 0.95 | 2000 | 100 | 25000 | 128 | 64 | 3 | 3 | 1.009 | 0.0005667 | 157.7 | 177 | True | 3500 | 4 |  | True | 1 |
| c14 | 0.00043 | 0.98 | 4606 | 100 | 100000 | 128 | 64 | 3 | 3 | 1.004 | 0.01026 | 157.1 | 175.8 | True | 7000 | 3 |  | True | 2 |
| c07 | 0.000276 | 0.9 | 2000 | 250 | 25000 | 128 | 64 | 3 | 3 | 1.009 | 0.000805 | 157.6 | 176.9 | True | 3667 | 5 |  | False | 3 |
| c08 | 0.000141 | 0.9 | 4606 | 50 | 100000 | 128 | 64 | 3 | 3 | 1.008 | 0.000733 | 157.6 | 176.8 | True | 6200 | 2 |  | False | 4 |
| c01 | 7.26e-05 | 0.9 | 4606 | 100 | 100000 | 128 | 64 | 3 | 3 | 1.006 | 0.00482 | 157.1 | 176.5 | True | 6833 | 3 |  | False | 5 |
| c12 | 0.000568 | 0.97 | 1000 | 1000 | 25000 | 128 | 64 | 3 | 3 | 1.005 | 0.003515 | 157.1 | 176.3 | True | 3600 | 5 |  | False | 6 |
| c06 | 0.000131 | 0.95 | 1000 | 50 | 25000 | 128 | 64 | 3 | 3 | 1.001 | 0.0103 | 156.8 | 175.2 | True | 5300 | 3 |  | False | 7 |
| c00 | 0.0001 | 0.95 | 4606 | 50 | 100000 | 128 | 64 | 3 | 3 | 1 | 0.005697 | 156.1 | 175.5 | True | 6600 | 0 |  | False | 8 |
| c15 | 4.34e-05 | 0.95 | 4606 | 1000 | 25000 | 128 | 64 | 3 | 3 | 0.9918 | 0.008848 | 154.6 | 174.3 | False | 9133 | 3 |  | False | 9 |
| c02 | 0.000895 | 0.98 | 1000 | 1000 | 100000 | 128 | 64 | 3 | 3 | 0.9976 | 0.01314 | 156 | 174.9 | True | 3667 | 4 | degenerate: hoards | False |  |
| c13 | 0.00178 | 0.97 | 1000 | 250 | 100000 | 128 | 64 | 3 | 3 | 0.977 | 0.04554 | 153.1 | 170.8 | True | 2667 | 4 | degenerate: hoards | False |  |
| c09 | 0.0025 | 0.97 | 2000 | 1000 | 100000 | 128 | 64 | 3 | 3 | 0.937 | 0.1214 | 147.7 | 162.9 | True | 4367 | 4 | degenerate: hoards | False |  |
| c10 | 0.00127 | 0.98 | 1000 | 250 | 25000 | 128 | 64 | 3 | 3 | 0.9031 | 0.05383 | 142.7 | 156.6 | True | 3200 | 5 | degenerate: hoards | False |  |
| c03 | 8.35e-05 | 0.99 | 2000 | 250 | 25000 | 128 | 64 | 3 | 0 |  |  |  |  | False | 2554 | 5 | stopped early | False |  |
| c05 | 3.44e-05 | 0.99 | 4606 | 50 | 100000 | 128 | 64 | 3 | 0 |  |  |  |  | False | 5138 | 2 | stopped early | False |  |
| c11 | 0.000195 | 0.99 | 2000 | 50 | 100000 | 128 | 64 | 3 | 0 |  |  |  |  | False | 2544 | 3 | stopped early | False |  |

## Degenerate or diverged runs

- c02/seed_202: hoards
- c09/seed_202: hoards
- c10/seed_201: hoards
- c10/seed_202: hoards
- c10/seed_203: hoards
- c13/seed_203: hoards

## Stopped early

- c03/seed_201: mean deaths 3.17 over episodes 2301-2500 is at least 2.5
- c03/seed_202: mean deaths 3.33 over episodes 2301-2500 is at least 2.5
- c03/seed_203: mean deaths 3.77 over episodes 2301-2500 is at least 2.5
- c05/seed_201: mean deaths 3.43 over episodes 4907-5106 is at least 2.5
- c05/seed_202: mean deaths 3.62 over episodes 4907-5106 is at least 2.5
- c05/seed_203: mean deaths 3.29 over episodes 4907-5106 is at least 2.5
- c11/seed_201: mean deaths 2.98 over episodes 2301-2500 is at least 2.5
- c11/seed_202: mean deaths 3.17 over episodes 2301-2500 is at least 2.5
- c11/seed_203: mean deaths 3.16 over episodes 2301-2500 is at least 2.5
