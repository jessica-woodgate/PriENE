"""
python run.py calibrate <spec> (docs/sanction_calibration.md §4): one environment's sanction calibration.

    python run.py calibrate configs/calibration/harvest.yaml --stage 1 --list       each run's command
    python run.py calibrate configs/calibration/harvest.yaml --stage 1 --status     each run's state
    python run.py calibrate configs/calibration/harvest.yaml --stage 1 [--workers n] [--retry-failed]   run it (resumes)
    python run.py calibrate configs/calibration/harvest.yaml --stage 1 --job-scripts [--time --setup ...]   Slurm scripts in <folder>/jobs/
    python run.py calibrate configs/calibration/harvest.yaml --stage 1 --only <run>  one chain (what each job step runs)
    python run.py calibrate configs/calibration/harvest.yaml --compute [--lambda x]  write calibration/<environment>.json and print f
"""
import os

from . import compute as compute_module, launch, plan
from .spec import load


def renamed_folders(spec):
    """A calibration folder from before the baseline society was renamed (22 Dec 2026) holds it as selfish/: the mv commands that rename
    it (none if it doesn't), so that its runs aren't seen as missing and trained again"""
    return [f"mv {os.path.join(spec.folder, kind, 'selfish')} {os.path.join(spec.folder, kind, 'baseline')}"
            for kind in (plan.TRAIN, plan.ROLLOUTS) if os.path.isdir(os.path.join(spec.folder, kind, "selfish"))]


def main(spec_path, stage=None, list_runs=False, status=False, compute=False, lam=None, workers=1, retry_failed=False, only=None,
         job_scripts=None):
    """job_scripts: None, or the Slurm options as a dict (time_limit, cpus_per_task, mem_per_cpu, account, partition, setup lines)"""
    spec = load(spec_path)
    rename = renamed_folders(spec)
    if rename:
        raise SystemExit("This calibration's baseline society is still in selfish/ folders (its name before 22 Dec 2026); rename them "
                         "first:\n  " + "\n  ".join(rename))
    if (only or job_scripts is not None) and stage is None:
        raise SystemExit("--only and --job-scripts need --stage")
    if job_scripts is not None:
        try:
            paths = launch.job_scripts(spec, stage, **job_scripts)
        except (plan.PlanError, ValueError) as error:
            raise SystemExit(str(error)) from None
        for path in paths:
            print(path)
        print(f"Submit each from {spec.folder}: sbatch jobs/<script>.sh (resubmit one to continue its runs)")
        return 0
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
    outcomes = launch.run_stage(spec, stage, workers=workers, retry_failed=retry_failed, only=only)
    failed = [run_id for run_id, state in outcomes.items() if state not in ("complete", "complete (skipped)")]
    print(f"Stage {stage}: {len(outcomes) - len(failed)} of {len(outcomes)} runs complete" + (f"; not complete: {failed}" if failed else ""))
    return 1 if failed else 0
