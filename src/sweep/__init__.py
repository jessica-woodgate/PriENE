"""
Parameter sweeps over training parameters (src/training_config.py).

The learning-parameter sweep, one method for every environment (docs/learning_sweep.md): the engine (engine/), the plug-in contract and
registry (environments/), and one plug-in per environment, in its own package (src/harvest/sweep/plugin.py,
src/fruit_market/sweep/plugin.py), run by
    python run.py sweep (--harvest | --fruitmarket) [--step A1|A2] [--workers N] [--dry-run] [--status] [--summarise] [--list] ...

Harvest's earlier steps A1, A2, A2b, B and S (docs/harvest_sweep.md) are in src/harvest/sweep/ (steps.py, summary.py):
    python -m src.harvest.sweep.steps ...
"""
