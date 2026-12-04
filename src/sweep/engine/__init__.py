"""
The learning-parameter sweep engine (docs/learning_sweep.md): one method for every environment, which an environment plug-in
(src/sweep/environments/) only describes. Its parts:
    spec.py         a sweep file: the environment, the search, the seeds; what a sweep may and may not set
    sampling.py     the configurations a search gives (list, grid, random, Latin hypercube), deterministic from a sweep seed
    exploration.py  exploration length E (episodes for epsilon to reach its floor) and epsilon_decay
    refine.py       step A2's changes around A1's winner
    pipeline.py     the steps: configurations, runs (training with early stopping, validation), ranking, summaries, the final values
    metrics.py      what the engine reads from a run, whatever its environment
    degeneracy.py   why a run is degenerate or diverged
    selection.py    scores, and the configurations ranked
    report.py       summaries' tables
    cli.py          python run.py sweep
"""


class SweepError(ValueError):
    pass
