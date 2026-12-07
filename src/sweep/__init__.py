"""
Parameter sweeps over training parameters (src/training_config.py).

The learning-parameter sweep, one method for every environment (docs/learning_sweep.md): the engine (engine/), the plug-in contract and
registry, and one plug-in per environment (environments/: base.py, harvest.py, fruit_market.py, and their data files in data/), run by
    python run.py sweep (--harvest | --fruit-market) [--step A1|A2] [--workers N] [--dry-run] [--status] [--summarise] [--list] ...
"""
