"""
Parameter sweeps over training parameters (src/training_config.py).

The learning-parameter sweep, one method for every environment (docs/learning_sweep.md): the engine (engine/) and one plug-in per
environment (environments/), run by
    python run.py sweep (--harvest | --fruitmarket) [--step A1|A2] [--workers N] [--dry-run] [--status] [--summarise] [--list] ...

Kept, so earlier sweeps stay readable and their commands keep working:
    harvest.py, harvest_summary.py   harvest's steps A1, A2, A2b, B and S (docs/harvest_sweep.md): python -m src.sweep.harvest ...
    spec.py, runner.py, run.py, summarise.py   the earlier sweep tool, used for Fruit Market's pilots (docs/fruit_market_sweep.md):
        python -m src.sweep.run configs/sweeps/<sweep>.yaml and python -m src.sweep.summarise configs/sweeps/<sweep>.yaml, deprecated
        for new sweeps (they print so)
"""
