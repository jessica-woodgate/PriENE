"""
python run.py sweep (--harvest | --fruit-market) [...]: the learning-parameter sweep (docs/learning_sweep.md §5). Non-interactive.

    python run.py sweep --harvest                     # run or resume the pipeline: A1, A2 (from A1's winner), then write the final values
    python run.py sweep --harvest --step A1           # just one step
    python run.py sweep --harvest --workers 8
    python run.py sweep --harvest --dry-run           # what would run; nothing started, nothing frozen
    python run.py sweep --harvest --status            # from the run folders only
    python run.py sweep --harvest --summarise         # rewrite each step's summaries
    python run.py sweep --harvest --list              # commands by configuration; jobs/<step>_config_<id>.sh (seeds as srun steps);
                                                      # step S's by candidate and society, jobs/S_config_<id>_<society>.sh
    python run.py sweep --harvest --write-final [--config A2:c03] [--force]
    python run.py sweep --harvest --smoke             # the whole pipeline with tiny budgets, in runs/<environment>/<environment>_sweep_smoke/
    python run.py sweep --harvest --measure-random    # the plug-in's random-policy data (before a sweep is frozen)
    python run.py sweep --harvest --run A1/config_c03/seed_201   # one run: its training (with early stopping), then its validation
The sweep file is configs/sweeps/<environment>_learning.yaml unless --sweep-file gives another.
"""
import os
import shlex
import sys
from ... import freezing
from ... import process_pool
from ... import training_config as tc
from . import SweepError, pipeline
from . import spec as sweep_spec
from ..environments import ENVIRONMENTS

FLAGS = {"harvest": "harvest", "fruit_market": "fruit_market", "commons_harvest": "commons_harvest"}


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
    """The steps whose configurations can be listed now: A1 always; A2 once A1 has a winner; A3 (if the environment has one) once A2 has;
    S (if the sweep file has a screen block) once the configurations it names have been made"""
    state = pipeline.read_state(spec)
    steps = []
    for step in pipeline.sweep_steps(spec):
        try:
            steps.append((step, pipeline.step_configurations(spec, step, state)))
        except SweepError:
            break
    return steps


def status(spec, log=print):
    for step, configurations in known_steps(spec):
        log(f"{step}:")
        for run in pipeline.runs_of(spec, step, configurations):
            report = run.training_report()
            episodes = "" if report is None else f" episode {int(report['episode'].iloc[-1])}"
            log(f"  {run.label}/seed_{run.seed}: training {pipeline.train_state(run)}{episodes}, validation {pipeline.validation_state(run)}")


def list_commands(spec, args, log=print, repo=tc.REPO):
    """
    The job-script route (docs/learning_sweep.md §11.1): the sweep frozen (or checked against what was frozen), each listed step's
    configurations written, so every command's training config exists before any job starts, then one script per configuration
    """
    pipeline.freeze_or_check(spec, args.allow_dirty, args.allow_changed, repo)
    folder = os.path.join(spec["folder"], "jobs")
    os.makedirs(os.path.join(folder, "logs"), exist_ok=True)
    flag = spec["environment"].flag
    for step, configurations in known_steps(spec):
        pipeline.write_configurations(spec, step, configurations)
        for c in configurations:
            if c.carried:
                continue
            log(f"# {step} {c.id}: {c.values or 'c00 (today’s values)'}")
            #one script per configuration; in step S, per candidate and society (its values of f and seeds). Runs an S candidate reuses
            #from an earlier step aren't in them
            groups = {}
            for run in pipeline.runs_of(spec, step, [c]):
                if run.step == step:
                    groups.setdefault(run.agent_type if step == pipeline.SCREEN else None, []).append(run)
            for society, runs in groups.items():
                name = f"{step}_config_{c.id}" + (f"_{society}" if society else "")
                for run in runs:
                    log(shlex.join(pipeline.expand(run.train_command(), spec)))
                    log(shlex.join(pipeline.expand(run.validate_command(), spec)))
                write_job_script(spec, args, os.path.join(folder, f"{name}.sh"), name, runs, flag)


def write_job_script(spec, args, path, name, runs, flag):
    """A Slurm script running runs (one configuration's seeds, or in step S one candidate's society at every f) as concurrent job steps"""
    try:
        lines = process_pool.slurm_header(f"{spec['environment'].name}_{spec['name']}_{name}", len(runs), 1, args.time,
                                          getattr(args, "mem_per_cpu", None) or process_pool.DEFAULT_MEM_PER_CPU, args.account,
                                          args.partition)
    except ValueError as error:
        raise SweepError(str(error)) from None
    if args.setup:
        with open(args.setup) as file:
            lines += [line.rstrip("\n") for line in file]
    lines += [f"# {name}'s runs as concurrent job steps; submit from {spec['folder']}; resubmitting continues them",
              f"REPO={tc.REPO}", f"PYTHON={sys.executable}",
              "trap 'kill -TERM $(jobs -p) 2>/dev/null' USR1"]
    lines += [f"srun --ntasks=1 --cpus-per-task=1 --exclusive \"$PYTHON\" \"$REPO/run.py\" sweep {flag} --sweep-file "
              f"\"{spec['path']}\" --run {run.name} &" for run in runs]
    lines += ["wait", "wait", ""]
    with open(path, "w") as file:
        file.write("\n".join(lines))
    os.chmod(path, 0o755)


def run_one(spec, name, log=print, repo=tc.REPO, allow_changed=False):
    """One run (step/config_<id>/seed_<s>, as --list and the job scripts give it): its training, then its validation, once the code and
    files are checked against the frozen sweep"""
    pipeline.freeze_or_check(spec, allow_changed=allow_changed, repo=repo)
    for step, configurations in known_steps(spec):
        for run in pipeline.runs_of(spec, step, configurations):
            if run.name == name:
                state = pipeline.train(run, log=log)
                return pipeline.validate(run, log=log) if state == pipeline.DONE else state
    raise SweepError(f"no run {name} in this sweep (yet)")


def smoke_spec(environment, folder):
    """The smoke sweep's spec: 3 configurations x 2 seeds, of the environment's smoke variant (Environment.smoke)"""
    path = os.path.join(folder, "smoke.yaml")
    os.makedirs(folder, exist_ok=True)
    with open(path, "w") as file:
        file.write(f"environment: {environment.name}\nname: smoke\noutput_root: {os.path.dirname(os.path.dirname(folder))}\n"
                   "search: {method: latin_hypercube, configurations: 3, sampling_seed: 0}\nseeds: [201, 202]\n")
    spec = sweep_spec.load(path)
    spec["environment"] = environment.smoke()
    return spec


def main(args, log=print, repo=tc.REPO):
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
            list_commands(spec, args, log, repo)
        elif args.dry_run:
            for step, configurations in known_steps(spec):
                pending = [r for r in pipeline.runs_of(spec, step, configurations) if pipeline.pending(r)]
                log(f"{step}: {len(pending)} runs to do")
                for run in pending:
                    log(f"  {run.name}: {run.values or 'c00'}")
        elif args.summarise:
            #each step's state recorded as the pipeline records it, so the next step (A2, from A1's winner) can be listed
            state = pipeline.read_state(spec)
            for step in pipeline.sweep_steps(spec):
                try:
                    configurations = pipeline.step_configurations(spec, step, state)
                except SweepError:
                    break
                if not os.path.isdir(pipeline.step_folder(spec, step)):
                    break
                pipeline.record_step(spec, step, configurations, state)
            pipeline.write_pipeline_summary(spec, state)
        elif args.write_final:
            log(f"written: {pipeline.write_final(spec, args.config, force=args.force)}")
        elif args.run:
            log(f"{args.run}: {run_one(spec, args.run, log, repo, args.allow_changed)}")
        else:
            all_steps = pipeline.sweep_steps(spec)
            state = pipeline.run(spec, workers=args.workers or spec.get("workers", 1), steps=[args.step] if args.step else all_steps,
                                 log=log, allow_dirty=args.allow_dirty, allow_changed=args.allow_changed)
            finals = [s for s in all_steps if state["steps"].get(s, {}).get("finished")]
            if not args.step and finals == all_steps:
                log(f"written: {pipeline.write_final(spec, force=args.force)}")
        return 0
    except (SweepError, tc.TrainingConfigError, freezing.FreezeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
