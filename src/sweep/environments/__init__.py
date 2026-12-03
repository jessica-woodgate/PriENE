"""
Environment plug-ins for the learning-parameter sweep (docs/learning_sweep.md §3.2, §4): the only environment-specific code. A new
environment is a new module here with an Environment subclass (base.py), registered in ENVIRONMENTS.
"""
from .fruit_market import FruitMarket
from .harvest import Harvest

ENVIRONMENTS = {environment.name: environment for environment in [Harvest(), FruitMarket()]}
