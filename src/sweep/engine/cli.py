"""
python run.py sweep (--harvest | --fruit-market) [...]: the learning-parameter sweep (docs/learning_sweep.md §5). Non-interactive.

    python run.py sweep --harvest                     # run or resume the pipeline: A1, A2 (from A1's winner), then write the final values
    python run.py sweep --harvest --step A1           # just one step
    python run.py sweep --harvest --workers 8
    python run.py sweep --harvest --dry-run           # what would run; nothing started, nothing frozen
    python run.py sweep --harvest --status            # from the run folders only
    python run.py sweep --harvest --summarise         # rewrite each step's summaries
    python run.py sweep --harvest --list              # commands by configuration; jobs/<step>_config_<id>.sh (seeds as srun steps)
    python run.py sweep --harvest --write-final [--config A2:c03] [--force]
    python run.py sweep --harvest --smoke             # the whole pipeline with tiny budgets, in runs/<environment>/<environment>_sweep_smoke/
    python run.py sweep --harvest --measure-random    # the plug-in's random-policy data (before a sweep is frozen)
    python run.py sweep --harvest --run A1/config_c03/seed_201   # one run: its training (with early stopping), then its validation
The sweep file is configs/sweeps/<environment>_learning.yaml unless --sweep-file gives another.
"""
import copy
import os
import shlex
import sys
from ... import training_config as tc
from . import SweepError, metrics, pipeline
from . import spec as sweep_spec
from ..environments import ENVIRONMENTS

FLAGS = {"harvest": "harvest", "fruit_market": "fruit_market"}


def environment_name(args):
    chosen = [name for flag, name in FLAGS.items() if getattr(args, flag, False)]
    if len(chosen) != 1:
        raise SweepError(f"choose one environment: {', '.join('--' + flag.replace('_', '-') for flag in FLAGS)}")
    if chosen[0] not in ENVIRONMENTS:
        raise SweepError(f"no plug-in for {chosen[0]} yet")
    return chosen[0]


def sweep_path(args, name):
    return args.sweep_file or os.path.join(tc.REPO, "configs", "sweeps", f"{name}_learning.yaml")


def known_steps(spec):
    """The steps whose configurations can be listed now: A1 always; A2 once A1 has a winner"""
    state = pipeline.read_state(spec)
    steps = []
    for step in pipeline.STEPS:
        try:
            steps.append((step, pipeline.step_configurations(spec, step, state)))
        except SweepError:
            break
    return steps


def status(spec, log=print):
    for step, configurations in known_steps(spec):
        log(f"{step}:")
        for run in pipeline.runs_of(spec, step, configurations):
            report = metrics.training_report(run.train_folder)
            episodes = "" if report is None else f" episode {int(report['episode'].iloc[-1])}"
            log(f"  {run.label}/seed_{run.seed}: training {pipeline.train_state(run)}{episodes}, validation {pipeline.validation_state(run)}")


def list_commands(spec, args, log=print):
    folder = os.path.join(spec["folder"], "jobs")
    os.makedirs(os.path.join(folder, "logs"), exist_ok=True)
    flag = spec["environment"].flag
    for step, configurations in known_steps(spec):
        for c in configurations:
            if c.get("carried"):
                continue
            runs = [r for r in pipeline.runs_of(spec, step, [c])]
            log(f"# {step} {c['id']}: {c['values'] or 'c00 (today’s values)'}")
            for run in runs:
                log(shlex.join(pipeline.expand(run.train_command(), spec)))
                log(shlex.join(pipeline.expand(run.validate_command(), spec)))
            lines = ["#!/bin/bash", f"#SBATCH --job-name={spec['environment'].name}_{spec['name']}_{step}_{c['id']}", "#SBATCH --nodes=1",
                     f"#SBATCH --ntasks={len(runs)}", "#SBATCH --cpus-per-task=1", f"#SBATCH --time={args.time}",
                     "#SBATCH --output=jobs/logs/%x_%j.out", "#SBATCH --signal=B:USR1@600"]
            lines += [f"#SBATCH --account={args.account}"] if args.account else []
            lines += [f"#SBATCH --partition={args.partition}"] if args.partition else []
            if args.setup:
                with open(args.setup) as file:
                    lines += [line.rstrip("\n") for line in file]
            lines += [f"# {step} {c['id']}'s seeds as concurrent job steps; submit from {spec['folder']}; resubmitting continues them",
                      f"REPO={tc.REPO}", f"PYTHON={sys.executable}",
                      "trap 'kill -TERM $(jobs -p) 2>/dev/null' USR1"]
            lines += [f"srun --ntasks=1 --cpus-per-task=1 --exclusive \"$PYTHON\" \"$REPO/run.py\" sweep {flag} --sweep-file "
                      f"\"{spec['path']}\" --run {run.name} &" for run in runs]
            lines += ["wait", "wait", ""]
            path = os.path.join(folder, f"{step}_config_{c['id']}.sh")
            with open(path, "w") as file:
                file.write("\n".join(lines))
            os.chmod(path, 0o755)


def run_one(spec, name, log=print):
    """One run (step/config_<id>/seed_<s>, as --list and the job scripts give it): its training, then its validation"""
    for step, configurations in known_steps(spec):
        for run in pipeline.runs_of(spec, step, configurations):
            if run.name == name:
                state = pipeline.train(run, log=log)
                return pipeline.validate(run, log=log) if state == pipeline.DONE else state
    raise SweepError(f"no run {name} in this sweep (yet)")


def smoke_spec(environment, folder):
    """The whole pipeline with tiny budgets: 3 configurations x 2 seeds, 30 training episodes, 5 validation episodes"""
    tiny = copy.copy(environment)
    tiny.training_settings = {**environment.training_settings, **environment.smoke_settings}
    tiny.budget = {"episodes": 30}
    tiny.validation_episodes = 5
    tiny.ranges = {"learning_rate": {"log_uniform": [1.0e-4, 1.0e-3]}, "gamma": [0.9, 0.95], "exploration_episodes": [10, 20],
                   "target_update_interval": [50, 100], "max_experiences": [25000, 100000]}
    tiny.fine = {"hidden_units": [64, 128], "batch_size": [32, 64]}
    #30 episodes don't make a sensible policy (agents hoard or never eat): the smoke run checks the pipeline, not the policies, so it ranks
    #every configuration whatever its policy
    tiny.thresholds = {"max_action_share": 1.0}
    tiny.degenerate = lambda measures: []
    path = os.path.join(folder, "smoke.yaml")
    os.makedirs(folder, exist_ok=True)
    with open(path, "w") as file:
        file.write(f"environment: {environment.name}\nname: smoke\noutput_root: {os.path.dirname(os.path.dirname(folder))}\n"
                   "search: {method: latin_hypercube, configurations: 3, sampling_seed: 0}\nseeds: [201, 202]\n")
    spec = sweep_spec.load(path)
    spec["environment"] = tiny
    return spec


def main(args, log=print):
    try:
        name = environment_name(args)
        environment = ENVIRONMENTS[name]
        if args.measure_random:
            log(environment.measure_random_policy())
            return 0
        if args.smoke:
            spec = smoke_spec(environment, os.path.join(tc.REPO, "runs", name, f"{name}_sweep_smoke"))
            pipeline.run(spec, workers=args.workers or 2, log=log, poll_seconds=2, allow_dirty=True, allow_changed=True)
            log(f"written: {pipeline.write_final(spec, out=os.path.join(spec['folder'], f'{name}_learning.yaml'), force=True)}")
            return 0
        spec = sweep_spec.load(sweep_path(args, name))
        if args.status:
            status(spec, log)
        elif args.list:
            list_commands(spec, args, log)
        elif args.dry_run:
            for step, configurations in known_steps(spec):
                pending = [r for r in pipeline.runs_of(spec, step, configurations)
                           if pipeline.train_state(r) not in (pipeline.DONE, pipeline.STOPPED_EARLY) or pipeline.validation_state(r) != pipeline.DONE]
                log(f"{step}: {len(pending)} runs to do")
                for run in pending:
                    log(f"  {run.name}: {run.values or 'c00'}")
        elif args.summarise:
            state = pipeline.read_state(spec)
            for step, configurations in known_steps(spec):
                pipeline.summarise_step(spec, step, configurations, "c00" if step == "A1" else "A1:c00")
            pipeline.write_pipeline_summary(spec, state)
        elif args.write_final:
            log(f"written: {pipeline.write_final(spec, args.config, force=args.force)}")
        elif args.run:
            log(f"{args.run}: {run_one(spec, args.run, log)}")
        else:
            state = pipeline.run(spec, workers=args.workers or spec.get("workers", 1), steps=[args.step] if args.step else pipeline.STEPS,
                                 log=log, allow_dirty=args.allow_dirty, allow_changed=args.allow_changed)
            finals = [s for s in pipeline.STEPS if state["steps"].get(s, {}).get("finished")]
            if not args.step and finals == pipeline.STEPS:
                log(f"written: {pipeline.write_final(spec, force=args.force)}")
        return 0
    except (SweepError, tc.TrainingConfigError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
