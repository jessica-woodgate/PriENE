"""
The learning-parameter sweep engine (docs/learning_sweep.md): one method for every environment, which an environment plug-in
(src/sweep/environments/) only describes. Its parts:
    spec.py         a sweep file: the environment, the search, the seeds; what a sweep may and may not set
    sampling.py     the configurations a search gives (list, grid, random, Latin hypercube), deterministic from a sweep seed
    exploration.py  exploration length E (episodes for epsilon to reach its floor) and epsilon_decay
    refine.py       step A2's changes around A1's winner
    configurations.py   each step's configurations and their training configs
    runs.py         their runs: training with early stopping, validation, launched through the process pool
    states.py       a sweep run's states
    summary.py      a step's results, ranking, summaries and curves
    pipeline.py     the steps run in turn, the sweep frozen, its state, the final values (the engine's entry point)
    metrics.py      what the engine reads from a run, whatever its environment
    degeneracy.py   why a run is degenerate or diverged
    selection.py    scores, and the configurations ranked
    report.py       summaries' tables
    cli.py          python run.py sweep
"""


class SweepError(ValueError):
    pass
