"""
Step A2's changes around A1's winner (docs/learning_sweep.md §1, docs/harvest_sweep.md §2.1), one each: learning rate x0.5 and x2, gamma
one value down and one up (the two nearest on one side at the edge of its values), and each other value of the fine parameters.
"""
from .sampling import significant


def changes(learning_rate, gamma, gammas, fine, current):
    """
    The changes, in order. gammas: gamma's values (sorted here); fine: each fine parameter's values; current: the winner's value of each
    fine parameter
    """
    found = [{"learning_rate": significant(learning_rate * factor)} for factor in (0.5, 2)]
    gammas = sorted(set(gammas))
    if gamma in gammas and len(gammas) > 1:
        i = gammas.index(gamma)
        neighbours = gammas[1:3] if i == 0 else gammas[-3:-1] if i == len(gammas) - 1 else [gammas[i - 1], gammas[i + 1]]
        found += [{"gamma": value} for value in neighbours]
    for name, options in fine.items():
        found += [{name: value} for value in options if value != current[name]]
    return found
