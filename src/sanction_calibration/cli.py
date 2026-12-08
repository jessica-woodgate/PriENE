"""
python run.py calibrate <spec> (docs/sanction_calibration_plan.md §4): one environment's sanction calibration.

    python run.py calibrate configs/calibration/harvest.yaml --stage 1 --list       each run's command
    python run.py calibrate configs/calibration/harvest.yaml --stage 1 --status     each run's state
    python run.py calibrate configs/calibration/harvest.yaml --stage 1 [--workers n] [--retry-failed]   run it (resumes)
    python run.py calibrate configs/calibration/harvest.yaml --compute [--lambda x]  write calibration/<environment>.json and print f
"""
from . import compute as compute_module, launch, plan
from .spec import load


def main(spec_path, stage=None, list_runs=False, status=False, compute=False, lam=None, workers=1, retry_failed=False):
    spec = load(spec_path)
    if compute:
        content = compute_module.compute(spec, lam=lam)
        for line in compute_module.summary_lines(content):
            print(line)
        print(f"Written to {spec.artefact}")
        return 0
    stages = [stage] if stage is not None else list(plan.STAGES)
    if list_runs or status:
        for k in stages:
            problem = plan.not_ready(spec, k)
            print(f"Stage {k}" + (f" (can't start yet: {problem})" if problem else ""))
            for run in plan.stage_runs(spec, k):
                if list_runs:
                    print("  " + " ".join(launch.expand(spec, run.command)))
                else:
                    print(f"  {run.id:<55} {plan.state(spec, run)}")
        return 0
    if stage is None:
        raise SystemExit("--stage: give the stage to run (1, 2 or 3); each waits for the one before")
    outcomes = launch.run_stage(spec, stage, workers=workers, retry_failed=retry_failed)
    failed = [run_id for run_id, state in outcomes.items() if state not in ("complete", "complete (skipped)")]
    print(f"Stage {stage}: {len(outcomes) - len(failed)} of {len(outcomes)} runs complete" + (f"; not complete: {failed}" if failed else ""))
    return 1 if failed else 0
