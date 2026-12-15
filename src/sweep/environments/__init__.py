"""
Environment plug-ins for the learning-parameter sweep (docs/learning_sweep.md §3.2, §4): the only environment-specific code. A new
environment is an Environment subclass (base.py; a Melting Pot one subclasses melting_pot.py's MeltingPotEnvironment) in a module of its
own here (harvest.py, fruit_market.py, commons_harvest.py), with its data file in data/, registered in _environments. The plug-ins are loaded when first asked for, as they import base.py.
"""
import functools


@functools.cache
def _environments():
    from src.sweep.environments.commons_harvest import CommonsHarvest
    from src.sweep.environments.fruit_market import FruitMarket
    from src.sweep.environments.harvest import Harvest
    return {environment.name: environment for environment in [Harvest(), FruitMarket(), CommonsHarvest()]}


def __getattr__(name):
    #ENVIRONMENTS, every plug-in by name, as from src.sweep.environments import ENVIRONMENTS gives it
    if name == "ENVIRONMENTS":
        return _environments()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
