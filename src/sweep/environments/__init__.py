"""
Environment plug-ins for the learning-parameter sweep (docs/learning_sweep.md §3.2, §4): the only environment-specific code. A new
environment is an Environment subclass (base.py) in its environment's package (src/harvest/sweep/plugin.py,
src/fruit_market/sweep/plugin.py), registered in _environments. The plug-ins are loaded when first asked for, as they import base.py.
"""
import functools


@functools.cache
def _environments():
    from src.fruit_market.sweep.plugin import FruitMarket
    from src.harvest.sweep.plugin import Harvest
    return {environment.name: environment for environment in [Harvest(), FruitMarket()]}


def __getattr__(name):
    #ENVIRONMENTS, every plug-in by name, as from src.sweep.environments import ENVIRONMENTS gives it
    if name == "ENVIRONMENTS":
        return _environments()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
