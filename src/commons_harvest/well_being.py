"""
Well-being for the ethics module (docs/commons_harvest_design.md §3). Chosen for now (14 Dec 2026): wealth, the apples a player has eaten
this episode. It changes only when the player eats, so with nobody acting it stays as it is (passive), and a zap changes nobody's wealth
on the step it lands. The design document records the other candidates (need, resource, need + resource) and why.
"""
import numpy as np

WELL_BEING_MODES = ["wealth"]
#the observation shows each other player's wealth over this many apples, clipped to [0, 1] (random players eat about 20 per 1,000
#steps, docs/commons_harvest_design.md §1)
WEALTH_SCALE = 100.0


def well_being(mode, wealth):
    return float(wealth)


def society_well_being(mode, wealths):
    return np.array([well_being(mode, w) for w in wealths], dtype=float)


def scaled(mode, wealth):
    """A well-being as the observation shows it"""
    return min(max(well_being(mode, wealth) / WEALTH_SCALE, 0.0), 1.0)
