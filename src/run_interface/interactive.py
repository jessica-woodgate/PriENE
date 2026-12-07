"""
Interactive runs, and every run's summary (docs/run_interface.md §2.5, §2.8): prompts generated from the fields (only for fields that
apply given earlier answers, with each default and the allowed values, each answer checked at once), then the summary of every condition
with where it came from, the derived values, the seeds and their purposes, the training config, the checkpoint, the run folder, the
commit and what the run will do; then confirmation and the equivalent command. The resolved RunConfig is recorded with the run, in its
run folder's run.json (src/run_interface/execute.py), from which --config runs it again.
"""
import os
import shlex

from . import naming, scenarios
from .resolve import RUN_FIELDS, resolve


def _rule_problems(f, value, values, mode):
    """The scenario's rules broken by this answer, given the answers so far (those naming the field's flag)"""
    if values.get("scenario") not in scenarios.SCENARIOS:
        return []
    scenario = scenarios.get(values["scenario"])
    own = {g.name for g in scenario.fields}
    if f.name not in own:
        return []
    found = scenario.rules({k: v for k, v in {**values, f.name: value}.items() if k in own}, mode)
    return [problem for problem in found if f.flag in problem]


def asker(read=input, write=print, mode="train"):
    """ask(field, values, default) for resolve: the field's prompt with its default and allowed values, asked until a valid answer is
    given (each answer checked against the field and, at once, the scenario's rules); enter takes the default"""
    def ask(f, values, default=None):
        shown = "y" if default is True else "n" if default is False else default
        prompt = f"{f.prompt.rstrip('?: ')}" + (f" [{shown}]" if shown is not None else "") + f" ({f.describe_allowed(values)}): "
        while True:
            text = read(prompt).strip()
            if text == "":
                if default is not None:
                    return None
                write(f"  {f.flag} has no default: give a value")
                continue
            try:
                value = f.parse(text)
            except ValueError as error:
                write(f"  ✗ {error}")
                continue
            problem = f.problem(value, values) or next(iter(_rule_problems(f, value, values, mode)), None)
            if problem:
                write(f"  ✗ {problem}")
                continue
            return value
    return ask


def will(config):
    """What the run will do: start, continue from episode N, do nothing (complete), or restart (an incomplete test)"""
    from src.checkpoints import finished_episode
    from src.run_record import read_status
    agent = config.society.agent_types
    config = naming.in_a_run_folder(config)
    folder = naming.run_folder(config, agent, naming.config_name(config))
    if folder is not None and os.path.isdir(folder):
        status = read_status(folder)
        #a complete run: what execute.enter_run_folder does with it (naming.on_complete)
        action = naming.on_complete(config, folder, config.training_options.continue_run) if status == "complete" else None
        if action == "nothing":
            return "do nothing (complete)"
        if action == "rerun":
            return "run again (complete; its earlier outputs moved aside)"
        if action == "ask":
            return "ask whether to continue it from its checkpoint (complete; --continue y|n says)"
        if status == "running":
            return "refuse: it is already running"
        if status in ("incomplete", "failed", "stopped", "complete"):
            if config.mode == "train":
                episode = finished_episode(os.path.join(folder, ""), None)
                return f"continue from its checkpoint ({status})" if episode is None else f"continue from episode {episode + 1} ({status})"
            return f"restart ({status}; its earlier outputs moved aside)"
    return "start"


def summary(resolution, commit=None):
    """The pre-run summary of a resolution's RunConfig"""
    config, values, sources = resolution.config, resolution.values, resolution.sources
    scenario = scenarios.get(config.scenario.name)
    lines = [f"Run ({config.mode})"]
    run_names = {f.name for f in RUN_FIELDS}
    shown = [f for f in scenario.fields if f.name in values] + [f for f in RUN_FIELDS if f.name in values and values[f.name] is not None
                                                                  and f.name not in ("scenario",)]
    lines.append(f"  {'scenario':<26}{config.scenario.name:<44}{sources.get('scenario', '')}")
    for f in shown:
        value = values[f.name]
        text = "y" if value is True else "n" if value is False else str(value)
        if f.name in run_names and sources.get(f.name) == "default" and f.name not in ("seed", "test_seed"):
            continue
        lines.append(f"  {f.name:<26}{text:<44}{sources.get(f.name, '')}")
    derived = scenario.derived(values)
    if derived:
        lines.append(f"  {'derived':<26}" + ", ".join(f"{k} {v}" for k, v in derived.items()))
    purpose = config.seeds.purpose
    seed_text = f"training {config.seeds.training}" + (f", test {config.seeds.test}" if config.mode == "test" else "") + f" ({purpose})"
    lines.append(f"  {'seeds':<26}{seed_text}")
    if config.training.hashes:
        lines.append(f"  {'training config':<26}" + "; ".join(f"{p} (sha256 {h[:12]}…)" for p, h in config.training.hashes.items()))
    if values.get("_checkpoint_path"):
        lines.append(f"  {'checkpoint':<26}{values['_checkpoint_path']}")
    folder = naming.run_folder(naming.in_a_run_folder(config), config.society.agent_types, naming.config_name(config))
    lines.append(f"  {'run folder':<26}{os.path.relpath(folder) if folder.startswith(os.getcwd()) else folder}")
    if commit:
        lines.append(f"  {'code':<26}commit {commit[:10]}")
    for warning in resolution.warnings:
        lines.append(f"  ! {warning}")
    lines.append(f"  {'will':<26}{will(config)}")
    return "\n".join(lines)


def command(resolution):
    """The flags-only command that resolves to the same run (every value not left at its default)"""
    config, values, sources = resolution.config, resolution.values, resolution.sources
    parts = ["python", "run.py", config.mode]
    fields = {f.name: f for f in RUN_FIELDS}
    fields.update({f.name: f for f in scenarios.get(config.scenario.name).fields})
    for name, value in values.items():
        if name.startswith("_") or value is None or sources.get(name) in ("default", "checkpoint"):
            continue
        f = fields[name]
        parts += [f.flag, f.text(value)]
    return shlex.join(parts + ["--yes"])


def session(mode, flags=None, file_values=None, preset="paper", read=input, write=print):
    """
    An interactive session: prompts for what isn't given, the summary, confirmation, then where the run's YAML will be and the equivalent
    command. Returns the resolution (its config None if there were problems or the run wasn't confirmed)
    """
    resolution = resolve(mode, flags, file_values, preset=preset, ask=asker(read, write, mode))
    if resolution.problems:
        write("Error: " + f"{len(resolution.problems)} problems; nothing was run.")
        for problem in resolution.problems:
            write(f"  {problem}")
        return resolution
    write("")
    write(summary(resolution))
    if read("Run this? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        resolution.config = None
        return resolution
    config = resolution.config
    folder = naming.run_folder(naming.in_a_run_folder(config), config.society.agent_types, naming.config_name(config))
    write(f"Recorded with the run: {os.path.join(folder, 'run.json')}")
    write(f"Same run: python run.py {mode} --config {folder} --yes")
    write(f"     or: {command(resolution)}")
    return resolution
