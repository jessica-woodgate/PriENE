"""
Run a sweep: python -m src.sweep.run configs/sweeps/<sweep>.yaml [--workers N] [--dry-run]
Stop it at any time (Ctrl+C); running it again skips finished runs and continues unfinished ones.

Deprecated for new sweeps: the earlier sweep tool, kept so Fruit Market's pilots can still be rerun and read. New learning-parameter
sweeps: python run.py sweep (--harvest | --fruitmarket) (docs/learning_sweep.md).
"""
import argparse
import sys
from .spec import load
from .runner import SweepRunner

DEPRECATED = ("python -m src.sweep.run and src.sweep.summarise are the earlier sweep tool, kept for the sweeps made with it; new "
              "learning-parameter sweeps: python run.py sweep (--harvest | --fruitmarket), docs/learning_sweep.md")

def main(argv=None):
    print(f"Note: {DEPRECATED}", file=sys.stderr)
    parser = argparse.ArgumentParser(description="Run a training parameter sweep")
    parser.add_argument("sweep", help="the sweep file (configs/sweeps/*.yaml)")
    parser.add_argument("--workers", type=int, default=1, help="runs at the same time (default 1)")
    parser.add_argument("--dry-run", action="store_true", help="list the runs still to do without running them")
    args = parser.parse_args(argv)
    SweepRunner(load(args.sweep), workers=args.workers).run_all(dry_run=args.dry_run)

if __name__ == "__main__":
    main()
