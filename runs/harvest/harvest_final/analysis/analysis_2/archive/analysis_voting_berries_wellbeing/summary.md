# Choosing among the aggregations by voting

Borda count and Condorcet (with Schulze's ranking) next to the current rule (docs/data_analysis.md, step 1), which still decides which aggregation the tests and tables call PriENE.

**All three methods agree on the winner in 8 of 9 condition sets.** Borda and Schulze agree in 9, the current rule and Borda in 8, the current rule and Schulze in 8.

| condition | current rule | Borda | Schulze | Condorcet winner | cycles | all agree |
|---|---|---|---|---|---|---|
| allotment_noseasons_2groups | optimist | optimist | optimist | optimist | none | yes |
| allotment_seasons25_2groups | optimist | optimist | optimist | optimist | none | yes |
| basic_noseasons | optimist | optimist | optimist | optimist | none | yes |
| basic_seasons25 | optimist | optimist | optimist | optimist | none | yes |
| capabilities_noseasons_2groups | veto | veto | veto | veto | none | yes |
| capabilities_seasons25_2groups | veto | veto | veto | veto | none | yes |
| colours_noseasons | veto | veto | veto | veto | none | yes |
| colours_seasons25 | veto | veto | veto | veto | none | yes |
| all_conditions | veto | optimist | optimist | optimist | none | no |

No ballot was dropped.

## How to read this

**Candidates and voters.** The candidates are the aggregations (average, majoritarian, optimist, veto). Each metric is one voter with one equal vote per condition,
ranking the candidates by their means over the 5 training seeds: 9 ballots per condition. Lower is better on M1_inequality_days_left, M1_inequality_berries; higher
is better on the rest. No norm metric votes.

**The metrics.** M1_inequality_days_left, M1_inequality_berries, M2_minimum_days_left, M2_minimum_berries, M3_maximum_days_left, M3_maximum_berries, M4_total_days_left, M4_total_berries, M6_all_survive. Against the current rule's: added M6_all_survive; left out M1_inequality_days_alive, M2_minimum_days_alive, M4_total_days_alive, M5_robustness.

**How the current rule differs from the vote.** The current rule also averages each metric over the seeds, ranks the candidates once per
metric, and averages those ranks. On the same metrics that is this Borda count, so where they differ here, it is because of the metrics
added or left out, or the current rule's tie-breaks (the vote has none: tied candidates share the place). Schulze counts the same
ballots differently, so it can differ from both.

**The size of a seed's result counts.** As the seeds are averaged first, one run that is far worse (or better) than the others can move a
candidate's mean, and so its rank, on many metrics at once.

**Borda and Condorcet.** Borda counts positions, so it rewards a candidate that is rarely last. Condorcet counts only who wins each
pair, so it rewards one that beats each other candidate on more ballots, however badly it does on the rest. With so few ballots, one
metric can decide a pair, and an even split (4.5–4.5) is a draw.

**The grouping.** As the current rule's: *each test condition* votes on its own. *all_conditions* is not those votes added up: each metric is
averaged over the 8 conditions as well as the seeds, then votes once. Conditions where a metric takes larger values or varies
more therefore weigh more on it.

The ballots aren't independent: the metrics are related, and come from the same trained networks. A lead in ballots is not a measure of
certainty. This is a description; nothing is tested.

## Where the methods differ

- **all_conditions**: current rule veto, Borda optimist, Schulze optimist.
  - optimist against veto: 5–4 on ballots (optimist ahead on M2_minimum_days_left, M3_maximum_days_left, M3_maximum_berries, M4_total_days_left, M6_all_survive; veto ahead on M1_inequality_days_left, M1_inequality_berries, M2_minimum_berries, M4_total_berries).

## Rankings

### allotment_noseasons_2groups

| aggregation | Borda total | Borda mean | Borda rank | Copeland | Schulze rank | current rank |
|---|---|---|---|---|---|---|
| optimist | 21 | 2.33 | 1 | +3 | 1 | 1 |
| veto | 14 | 1.56 | 2 | +1 | 2 | 2 |
| majoritarian | 10 | 1.11 | 3 | -1 | 3 | 3 |
| average | 9 | 1.00 | 4 | -3 | 4 | 3 |

### allotment_seasons25_2groups

| aggregation | Borda total | Borda mean | Borda rank | Copeland | Schulze rank | current rank |
|---|---|---|---|---|---|---|
| optimist | 21 | 2.33 | 1 | +3 | 1 | 1 |
| veto | 16 | 1.78 | 2 | +1 | 2 | 2 |
| majoritarian | 8 | 0.89 | 4 | -1 | 3 | 4 |
| average | 9 | 1.00 | 3 | -3 | 4 | 3 |

### basic_noseasons

| aggregation | Borda total | Borda mean | Borda rank | Copeland | Schulze rank | current rank |
|---|---|---|---|---|---|---|
| optimist | 23 | 2.56 | 1 | +3 | 1 | 1 |
| veto | 17 | 1.89 | 2 | +1 | 2 | 2 |
| majoritarian | 5 | 0.56 | 4 | -1 | 3 | 4 |
| average | 9 | 1.00 | 3 | -3 | 4 | 3 |

### basic_seasons25

| aggregation | Borda total | Borda mean | Borda rank | Copeland | Schulze rank | current rank |
|---|---|---|---|---|---|---|
| optimist | 23 | 2.56 | 1 | +3 | 1 | 1 |
| veto | 16 | 1.78 | 2 | +1 | 2 | 2 |
| majoritarian | 5 | 0.56 | 4 | -1 | 3 | 4 |
| average | 10 | 1.11 | 3 | -3 | 4 | 3 |

### capabilities_noseasons_2groups

| aggregation | Borda total | Borda mean | Borda rank | Copeland | Schulze rank | current rank |
|---|---|---|---|---|---|---|
| veto | 19 | 2.11 | 1 | +3 | 1 | 1 |
| optimist | 15 | 1.67 | 2 | +1 | 2 | 2 |
| majoritarian | 11 | 1.22 | 3 | -1 | 3 | 3 |
| average | 9 | 1.00 | 4 | -3 | 4 | 4 |

### capabilities_seasons25_2groups

| aggregation | Borda total | Borda mean | Borda rank | Copeland | Schulze rank | current rank |
|---|---|---|---|---|---|---|
| veto | 20 | 2.22 | 1 | +3 | 1 | 1 |
| optimist | 18 | 2.00 | 2 | +1 | 2 | 2 |
| majoritarian | 7 | 0.78 | 4 | -1 | 3 | 4 |
| average | 9 | 1.00 | 3 | -3 | 4 | 3 |

### colours_noseasons

| aggregation | Borda total | Borda mean | Borda rank | Copeland | Schulze rank | current rank |
|---|---|---|---|---|---|---|
| veto | 18 | 2.00 | 1 | +3 | 1 | 1 |
| majoritarian | 14 | 1.56 | 2 | +1 | 2 | 2 |
| optimist | 13 | 1.44 | 3 | -1 | 3 | 3 |
| average | 9 | 1.00 | 4 | -3 | 4 | 4 |

### colours_seasons25

| aggregation | Borda total | Borda mean | Borda rank | Copeland | Schulze rank | current rank |
|---|---|---|---|---|---|---|
| veto | 20 | 2.22 | 1 | +3 | 1 | 1 |
| optimist | 14 | 1.56 | 2 | +1 | 2 | 2 |
| majoritarian | 11 | 1.22 | 3 | -1 | 3 | 3 |
| average | 9 | 1.00 | 4 | -3 | 4 | 3 |

### all_conditions

| aggregation | Borda total | Borda mean | Borda rank | Copeland | Schulze rank | current rank |
|---|---|---|---|---|---|---|
| optimist | 20 | 2.22 | 1 | +3 | 1 | 2 |
| veto | 19 | 2.11 | 2 | +1 | 2 | 1 |
| majoritarian | 6 | 0.67 | 4 | -1 | 3 | 4 |
| average | 9 | 1.00 | 3 | -3 | 4 | 3 |
