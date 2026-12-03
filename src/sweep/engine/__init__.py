"""
The learning-parameter sweep engine (docs/learning_sweep.md): one method for every environment, which an environment plug-in
(src/sweep/environments/) only describes. Its parts:
    sampling.py     the configurations a search gives (list, grid, random, Latin hypercube), deterministic from a sweep seed
    exploration.py  exploration length E (episodes for epsilon to reach its floor) and epsilon_decay
"""


class SweepError(ValueError):
    pass
