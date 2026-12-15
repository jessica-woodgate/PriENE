"""
Running a run: execute(config) does everything run.py did once its prompts were answered, from a RunConfig
and nothing else (no module state read from run.py): the training config and its name, the checkpoint (prepared, or continued), the run
folder (entered and recorded), the model (built through the scenario registry), the run loop, convergence, and stopping on a signal.

Harvest scenarios run in execute, the Melting Pot scenarios (Fruit Market, Commons Harvest) in execute_melting_pot.

Every run works in a run folder of its own (src/run_record.py; docs/data_layout.md), its outputs in reports/ and checkpoint/, its record
in run.json (with its RunConfig, which --config reads to run it again) and its output in run.log: --run-folder names it; --output-root (and --experiment) put it in
<output-root>/<experiment>/<mode>/<condition>/<seed>/<society>/; a run given neither goes to runs/<environment>/<environment>_adhoc/
under the current directory, the same way. A complete run stops there (a complete training run continues only if --continue y says so,
or the prompt does), an incomplete or stopped training run continues from its checkpoint, an incomplete test run restarts with its earlier
outputs moved aside; SIGTERM or SIGUSR1 stop a training run at the end of its episode (with a checkpoint) and a test run at once.
"""
import contextlib
import datetime
import glob
import os
import signal
import time

from src import training_config as tc
from src.checkpoints import (CheckpointExistsException, checkpoint_in_run_folder, checkpoint_max_days, checkpoint_training_config,
                             finished_episode, loading_checkpoint_path, prepare_training_checkpoints, record_agent_types,
                             resolve_checkpoint, society_checkpoint_path, training_folder)
from src.convergence import CONVERGENCE_PREFIX, CRITERIA, ConvergenceMonitor
from src.output_paths import RUN_FOLDER_CHECKPOINT_DIR, RUN_FOLDER_RESULTS_DIR, results_dir, run_folder_layout, use_run_folder_layout
#STOPPED_EXIT_CODE: run.py's exit code for a run that stopped when asked to, as the runners read it
from src.process_pool import STOPPED_EXIT_CODE
from src.run_record import log_to_folder, read_status, write_run_record, write_status
from . import naming, scenarios
from .scenarios.base import AGENT_TYPES

STOP_SIGNALS = (signal.SIGTERM, signal.SIGUSR1)
DEFAULT_TEST_EPISODES = 1000


class RunStopped(Exception):
    pass


class Stop:
    """A recorded run asked to stop (SIGTERM, or SIGUSR1 as Slurm sends before a job's time limit): training stops at the end of its
    current episode, saving a checkpoint as any run's end does, and is recorded as stopped; testing stops at once"""
    def __init__(self, mode):
        self.mode, self.requested = mode, []

    def __call__(self, signum, frame):
        self.requested.append(signum)
        print(f"Received {signal.Signals(signum).name}: stopping" + (" at the end of this episode, after saving a checkpoint."
                                                                     if self.mode == "train" else "."))
        if self.mode != "train":
            raise RunStopped(signal.Signals(signum).name)


def format_duration(seconds):
    """A duration as hours, minutes and seconds, e.g. 3h 05m 12s (or 5m 12s, or 12s)"""
    hours, remainder = divmod(int(round(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def within_training_budget(model_inst):
    """Whether a training run may start or carry on its current episode: always, unless its training config limits it to
    max_training_episodes and that many have finished"""
    budget = model_inst.training_config.max_training_episodes
    return budget is None or model_inst.episode <= budget


def keeps_training(model_inst, convergence=None, stop=None):
    """
    Whether a training run trains on: until exploration has decayed to its floor (within its training config's budget, and a monitor's
    max_episodes), and then, given a
    ConvergenceMonitor (--until-converged), until its learning has converged or it reaches the monitor's max_episodes; without one, a
    run with a budget (max_training_episodes) trains on greedily to it, and a run without one stops; or until it is asked to stop
    (checked only between episodes, so it stops as a run does at its end)
    """
    if stop is not None and stop.requested and model_inst.day == 0:
        return False
    if not within_training_budget(model_inst):
        return False
    #the monitor's max_episodes is a cap during exploration too (until 9 Dec 2026 it was only checked at the floor, so a cap below the
    #floor episode, as in a smoke run, was overrun; real runs' caps, 2000 and 10000, are past every floor)
    exploring = round(model_inst.epsilon, 5) > model_inst.min_epsilon
    if exploring and (convergence is None or model_inst.episode <= convergence.max_episodes):
        return True
    if convergence is not None:
        return convergence.keep_training(model_inst.episode)
    #until 9 Dec 2026 a budgeted run stopped here, when exploration reached its floor, short of its budget (naming.short_of_budget)
    return model_inst.training_config.max_training_episodes is not None


def run_simulation(model_inst, render, wandb_project=None, convergence=None, stop=None):
    """One model's run loop: training until keeps_training says, testing for its max_episodes; returns the episodes it reached"""
    start_time = time.time()
    if wandb_project is not None:
        import wandb
        wandb.init(project=wandb_project)
    if render:
        from src.harvest.render_pygame import RenderPygame
        render_inst = RenderPygame(model_inst.max_width, model_inst.max_height)
    while (model_inst.training and keeps_training(model_inst, convergence, stop)) or (not model_inst.training and model_inst.episode <= model_inst.max_episodes):
        model_inst.step()
        if wandb_project is not None:
            import wandb
            wandb.log({'mean_episode_reward': model_inst._mean_reward()})
        if render:
            if not render_inst.render_pygame(model_inst):
                break
    model_inst.finish_episode(collect_data=False)
    num_episodes = model_inst.episode
    end_time = time.time()
    print(f"Simulation finished at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}, after {format_duration(end_time - start_time)}")
    return num_episodes


def agent_types_to_run(society_mix):
    #in a mixed society half the agents are baseline, so baseline alone isn't run
    return AGENT_TYPES[1:] if society_mix == "heterogeneous" else AGENT_TYPES


# --- what a run needs, from its RunConfig ---

def training_config_of(config, checkpoint_path=None):
    """
    The run's training config and its name in names (None for the scenario's own), as run.py chose them: training uses the file or parts
    given, else the scenario's own; testing uses the one the checkpoint was trained with unless one is given, which must be that one
    """
    ref = config.training
    #the config given and its name as the run folder carries it: naming's, so the summary names the folder the run writes
    given = naming.given_training_config(config)
    name_path = ref.path or ref.learning
    if config.mode == "train":
        training_config = given if given is not None else tc.for_scenario(config.scenario.name)
        return training_config, naming.config_name(config)
    recorded = checkpoint_training_config(checkpoint_path)
    if given is None:
        if recorded is not None:
            print(f"Testing with the training config the checkpoint was trained with (recorded in {checkpoint_path}settings.json).")
            return tc.TrainingConfig(**recorded), None
        return tc.for_scenario(config.scenario.name), None
    #a given config must be the one the checkpoint was trained with (its scenario's own when none is recorded), the default included
    trained_with = tc.TrainingConfig(**recorded) if recorded is not None else tc.for_scenario(config.scenario.name)
    if given != trained_with:
        raise SystemExit(f"{name_path} isn't the training config the checkpoint in {checkpoint_path} was trained with (recorded in its "
                         f"settings.json)")
    return given, naming.config_name(config)


def checkpoint_root(config):
    """A test run's checkpoint folder (holding <n>_agents folders), absolute, and the name it was given by"""
    from src.checkpoints import DEFAULT_CHECKPOINT
    value = config.checkpoint.value if config.checkpoint else ""
    root = checkpoint_in_run_folder(value) or resolve_checkpoint(value)
    if root is None:
        raise SystemExit(f"Invalid checkpoint. {value} is not a run, a trained checkpoint or a folder.")
    return os.path.abspath(root) + "/", value or DEFAULT_CHECKPOINT


def _commons(config):
    s = config.scenario
    return {k: s.get(k) for k in ("carrying_capacity", "growth_rate", "initial_stock")} if s.name == "commons" else None


def _groups(config):
    return config.scenario.get("groups", 1) if config.scenario.name in ("allotment", "capabilities") else 1


def _mixed_allotments(config):
    return config.society.layout if config.scenario.name == "allotment" and config.society.mix == "heterogeneous" else "split"


# --- the run folder ---

def enter_run_folder(config, condition, configuration, flags, ask_continue=None):
    """
    With --output-root or --run-folder, work in the run's own folder (src/run_record.py) and record the run there: everything the run
    writes lands in it, and its output is logged to run.log. A complete run stops here (relaunching it does nothing); an incomplete or
    failed training run is continued from its checkpoint (or restarted, if it stopped before saving one), and an incomplete or failed
    test run is restarted, its earlier outputs moved aside (into data/incomplete_<time>/, or incomplete_<time>/ in a run folder's own
    layout), never overwritten. flags: the run's state (continue_run is set to True when it continues)
    """
    from src.run_record import run_folder
    mode, society = config.mode, config.society.agent_types
    seed_label = f"seed_{config.seeds.training}" if mode == "train" else f"train_seed_{config.seeds.training}"
    folder = os.path.abspath(config.folder.run_folder if config.folder.run_folder is not None else
                             run_folder(config.folder.output_root, config.folder.experiment, mode, condition, society, seed_label))
    os.makedirs(folder, exist_ok=True)
    os.chdir(folder)
    log_to_folder(folder)
    status = read_status(folder)
    #what a complete run does: naming.on_complete, as the summary's "will" says it
    action = naming.on_complete(config, folder, flags.get("continue_run")) if status == "complete" else None
    if action == "continue (not converged)":
        #a training run that stopped when exploration decayed (or before converging) trains on from its checkpoint until converged
        print(f"{folder} is complete, but its learning hasn't converged: continuing it from its checkpoint until it has.")
        flags["continue_run"] = True
    elif action == "continue (short of budget)":
        #a budgeted training run that stopped when exploration decayed (as runs did until 9 Dec 2026) trains on to its budget
        print(f"{folder} is complete, but short of its training config's max_training_episodes: continuing it from its checkpoint to them.")
        flags["continue_run"] = True
    elif action in ("continue", "ask") and _continue_complete(folder, flags, ask_continue):
        #a complete direct training run (no experiment) trains on from its checkpoint only when asked to (--continue y, or the prompt)
        flags["continue_run"] = True
    elif action == "rerun":
        #a direct test run (no experiment) is run again when asked again, e.g. with other norms: its earlier outputs moved aside
        earlier = f"earlier_{len(glob.glob('earlier_*')) + 1}"
        os.makedirs(earlier)
        for output in [RUN_FOLDER_RESULTS_DIR.rstrip("/")]:
            if os.path.isdir(output):
                os.replace(output, os.path.join(earlier, output))
        print(f"{folder} is complete: running it again; its earlier outputs are in {earlier}/.")
    elif status == "complete":
        print(f"{folder} is complete: nothing to do.")
        raise SystemExit(0)
    if status == "running":
        raise SystemExit(f"{folder} is already running (see its status.json).")
    #the folders a run writes into: data/results and data/model_variables, or in a run folder's own layout reports/ and checkpoint/
    outputs = ([RUN_FOLDER_RESULTS_DIR.rstrip("/"), RUN_FOLDER_CHECKPOINT_DIR.rstrip("/")] if run_folder_layout() else
               [os.path.join("data", "results"), os.path.join("data", "model_variables")])
    if status in ["incomplete", "failed", "stopped"] and any(os.path.isdir(output) for output in outputs):
        saved = glob.glob(os.path.join(outputs[1], "**", "progress.json"), recursive=True)
        if mode == "train" and saved:
            print(f"{folder} stopped partway ({status}): continuing it from its checkpoint.")
            flags["continue_run"] = True
        else:
            aside = ("" if run_folder_layout() else "data/") + "incomplete_" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            os.makedirs(aside)
            for output in outputs:
                if os.path.isdir(output):
                    os.replace(output, os.path.join(aside, os.path.basename(output)))
            print(f"{folder} stopped partway ({status}): starting it again; its earlier outputs are in {aside}.")
    options = config.training_options
    write_run_record(folder, {**configuration, "mode": mode, "condition": condition, "society": society, "seed": config.seeds.training,
                              "test_seed": config.seeds.test if mode == "test" else None, "experiment": config.folder.experiment,
                              "checkpoint_every": options.checkpoint_every, "num_threads": config.threads, "folder": folder,
                              **({"until_converged": True, "convergence_max_episodes": options.convergence_max_episodes}
                                 if mode == "train" and options.until_converged else {}),
                              #the run's description (a RunConfig), which --config reads from run.json to run it again
                              "run_config": config.to_dict()})
    write_status(folder, "running")
    return folder


def _continue_complete(folder, flags, ask_continue):
    """Whether a complete training run is continued: --continue says, else the prompt (ask_continue), else not"""
    prompt = f"The training run in {folder} is complete. Do you want to continue it, training on from its checkpoint (stopped after episode)? (y, n): "
    if flags.get("continue_run") is not None:
        return bool(flags["continue_run"])
    return bool(ask_continue(prompt)) if ask_continue is not None else False


def recorded(config):
    return config.folder.output_root is not None or config.folder.run_folder is not None


in_a_run_folder = naming.in_a_run_folder


def run_recorded(config, run, stop):
    """Call run(), recording in the run's status.json (in a run folder) whether it completed, failed or was stopped"""
    if not recorded(config):
        return run()
    for stop_signal in STOP_SIGNALS:
        signal.signal(stop_signal, stop)
    try:
        result = run()
    except RunStopped as stopped:
        write_status(os.getcwd(), "stopped", signal=str(stopped))
        raise SystemExit(STOPPED_EXIT_CODE)
    except BaseException as error:
        write_status(os.getcwd(), "failed", error=f"{type(error).__name__}: {error}")
        raise
    write_status(os.getcwd(), "complete")
    return result


# --- continuing ---

def continued_episodes(checkpoint_path, agent_types, society_mix, file_strings, flags, ask_continue=None,
                       report_prefix="model_episode_reports_"):
    """
    For each agent type whose training run has already saved into checkpoint_path: continue it from the episode after the last one it
    finished (training never overwrites a run), if the run folder says so (flags["continue_run"]) or ask_continue(prompt) says y; otherwise
    stop. Returns the episode each continued agent type starts from
    """
    start_episodes = {}
    for agent_type in agent_types:
        folder = training_folder(checkpoint_path, society_mix, agent_type)
        if not os.path.exists(folder):
            continue
        finished = finished_episode(folder, results_dir()+report_prefix+file_strings[agent_type]+".csv")
        if finished is None:
            print(f"No episode of {agent_type}'s training in {folder} finished, so there is nothing to continue; move it to train again.")
            raise CheckpointExistsException(folder)
        prompt = (f"{agent_type}'s training in {folder} stopped after episode {finished}. Do you want to continue it from episode "
                  f"{finished+1}? (y, n): ")
        decided = flags.get("continue_run")
        if decided is None and ask_continue is not None:
            decided = ask_continue(prompt)
        elif decided is not None:
            print(prompt + ("y" if decided else "n"))
        if decided is None:
            raise SystemExit(f"{agent_type}'s training in {folder} stopped after episode {finished}: give --continue y to continue it from "
                             f"episode {finished+1}, or --continue n")
        if not decided:
            raise CheckpointExistsException(folder)
        start_episodes[agent_type] = finished+1
    return start_episodes


# --- the run ---

def apply_test_options(config, model_inst):
    """
    A test run's test options (RunConfig.test_options; docs/sanction_calibration.md §3.4) on a model just built: every agent's
    epsilon, random actions drawn by type (the scenario's action types, src/sanction_calibration/environments/), and the sanction
    observer, attached to the model's hook. Returns the observer (None: not observing)
    """
    options = config.test_options
    if options is None or config.mode != "test":
        return None
    from src.sanction_calibration import environments
    adapter = environments.for_scenario(config.scenario.name)
    agents = [a for a in model_inst.schedule.agents if a.agent_type != "berry"]
    groups = list(adapter.action_types(len(agents)).values()) if options.random_actions == "by_type" else None
    for agent in agents:
        #a test run's agents never learn, so their epsilon stays this
        agent.decision_module.epsilon = float(options.test_epsilon)
        agent.decision_module.q_network.action_groups = groups
    model_inst.epsilon = float(options.test_epsilon)
    if not options.observe_sanctions:
        return None
    from src.sanction_calibration.observer import SanctionObserver
    observer = SanctionObserver(len(agents), harmful=adapter.harmful)
    adapter.attach_observer(model_inst, observer)
    return observer


def attach_step_log(config, model_inst, file_string, society, condition):
    """
    A test run's step log (--log-steps; src/step_log.py), attached to the model just built, which writes it as each episode ends: in
    reports/step_log_<file string>.csv.gz, with the society, condition and training seed on every row. Refused if the file exists
    """
    options = config.test_options
    if options is None or not options.log_steps or config.mode != "test":
        return None
    from src.step_log import StepLog, path_for
    agent = next(a for a in model_inst.schedule.agents if a.agent_type != "berry")
    model_inst.step_log = StepLog(path_for(results_dir(), file_string), society, condition, config.seeds.training,
                                  model_inst.get_num_agents(), model_inst.observation_size(agent))
    return model_inst.step_log


def norms_config_of(config):
    """
    A test run's norms config (--norms-config; src/norms_config.py), read before the run enters its run folder (a relative path is the
    working directory's when the run was launched): (NormsConfig, what run.json records of it), or (None, None) when none is given, so
    every other run's run.json is as before
    """
    options = config.test_options
    if options is None or options.norms_config is None or config.mode != "test":
        return None, None
    from src import norms_config
    path = os.path.abspath(options.norms_config)
    return norms_config.load(path), norms_config.run_record(path)


@contextlib.contextmanager
def norms_settings(norms):
    """The run's norms config, set where every model reads it (SocietyModel.norms_config) for as long as the run lasts, then the one
    before it put back, so a later run in the same process (a test) starts from the defaults"""
    from src.society_model import SocietyModel
    before = SocietyModel.norms_config
    if norms is not None:
        SocietyModel.norms_config = norms
    try:
        yield
    finally:
        SocietyModel.norms_config = before


def save_observations(observer, file_string, stop):
    """The observer's record of a run that finished (a stopped run's is left unwritten)"""
    if observer is not None and not stop.requested:
        observer.save(results_dir()+"sanction_observations_"+file_string+".npz")


def build_and_run(config, scenario, m, stop, condition=None):
    """Build one agent type's model through the registry and run it (run.py's create_and_run_model); condition: the run's, as the step
    log records it"""
    training = m["training"]
    agent_type = m["agent_type"]
    m = dict(m)
    m["file_string"] = naming.output_file_string(training, scenario.name, m["seasons"], m["allotment_regrowth_delays"],
                                                 m["mixed_allotments"], m["society_mix"], agent_type)
    if training:
        m["checkpoint_path"] = society_checkpoint_path(m["checkpoint_path"], m["society_mix"], agent_type)
    else:
        m["checkpoint_path"] = loading_checkpoint_path(m["checkpoint_path"], m["society_mix"], agent_type)
    model_inst = scenario.build_model(m)
    model_inst.checkpoint_every = config.training_options.checkpoint_every
    observer = apply_test_options(config, model_inst)
    attach_step_log(config, model_inst, m["file_string"], agent_type, condition)
    if m["start_episode"] > 1:
        model_inst.reseed_for_continuing()
        print(f"Continuing {agent_type}'s training from episode {m['start_episode']}")
    if training and m["society_mix"] != "homogeneous":
        record_agent_types(m["checkpoint_path"], model_inst.get_living_agents())
    convergence = None
    if training and config.training_options.until_converged:
        #assessed from the run's model episode report, so it must be written
        if not m["write_data"]:
            raise SystemExit("--until-converged needs the run's data written (--write-data y): convergence is assessed from its model episode report")
        convergence = ConvergenceMonitor(results_dir()+"model_episode_reports_"+m["file_string"]+".csv",
                                         results_dir()+CONVERGENCE_PREFIX+m["file_string"]+".json", model_inst.min_epsilon,
                                         max_episodes=config.training_options.convergence_max_episodes)
    run_simulation(model_inst, m["render"], m["wandb_project"], convergence, stop)
    save_observations(observer, m["file_string"], stop)
    if stop.requested:
        raise RunStopped(signal.Signals(stop.requested[0]).name)


def set_threads(threads):
    """TensorFlow's intra- and inter-op threads, before any TensorFlow op runs"""
    if threads is None:
        return
    import tensorflow
    try:
        tensorflow.config.threading.set_intra_op_parallelism_threads(threads)
        tensorflow.config.threading.set_inter_op_parallelism_threads(threads)
    except RuntimeError:
        pass


def execute_melting_pot(config, checkpoint=None, ask_continue=None):
    """Run a Melting Pot scenario's RunConfig (src/melting_pot/scenario.py): as run.py's Fruit Market flow did (no rendering, the
    scenario's own names and settings); with --until-converged, the scenario's convergence criterion (src/convergence.py CRITERIA)"""
    from src.checkpoints import recorded_settings
    from src.melting_pot import guard
    name = config.scenario.name
    if not guard.available():
        print(guard.install_hint(name))
        return
    scenario = scenarios.get(name)
    report_prefix = scenario.REPORT_PREFIX + "model_episode_reports_"
    training = config.mode == "train"
    set_threads(config.threads)
    mix, agent_type = config.society.mix, config.society.agent_types
    agent_types = agent_types_to_run(mix) if agent_type == "all" else [agent_type]
    scenario_config = tc.for_scenario(name)
    given = training_config_of(config)[0] if (config.training.path or config.training.learning) and training else None
    if training:
        settings = scenario.settings(config)
        max_episodes = 0
        training_config = given or scenario_config
    else:
        root, _ = checkpoint or checkpoint_root(config)
        checkpoint_path = root+str(config.society.num_agents)+"_agents/"
        settings = recorded_settings(checkpoint_path)
        if settings.get("scenario") != name:
            raise ValueError(f"{checkpoint_path} wasn't trained in {name}")
        print(f"Testing with the settings the checkpoint was trained with: {settings}")
        max_episodes = config.episodes.test_episodes or scenario.TEST_EPISODES
        #the checkpoint's own, or a given file or parts checked against it, as a harvest test's
        training_config = training_config_of(config, checkpoint_path)[0]
    flags = {"continue_run": config.training_options.continue_run}
    condition = scenario.condition(settings, mix, naming.config_name(config))
    norms, norms_record = norms_config_of(config)
    enter_run_folder(config, condition,
                     {"scenario": name, **settings, "society_mix": mix, "agent_type": agent_type,
                      "write_data": config.outputs.write_data, "max_episodes": max_episodes,
                      "checkpoint": None if training else checkpoint_path, "training_config": training_config.to_dict(),
                      **({"norms_config": norms_record} if norms_record else {})}, flags, ask_continue)
    start_episodes = {}
    track_norms, norms_module_type = False, "rule_based"
    if training:
        #the run folder's checkpoint/ holds this run's checkpoint alone
        checkpoint_path = RUN_FOLDER_CHECKPOINT_DIR+str(settings["num_agents"])+"_agents/"
        start_episodes = continued_episodes(checkpoint_path, agent_types, mix,
                                            {t: scenario.file_string(True, settings, mix, t) for t in agent_types}, flags,
                                            ask_continue, report_prefix=report_prefix)
        #the training config is recorded only when it isn't the scenario's own, so runs trained with other parameters can't share a checkpoint
        recorded_config = {} if training_config == scenario_config else {"training_config": training_config.to_dict()}
        prepare_training_checkpoints(checkpoint_path, agent_types, {**settings, "seed": config.seeds.training, "society_mix": mix, **recorded_config},
                                     mix, continuing=start_episodes)
        print("Model variables will be written into", checkpoint_path)
    else:
        track_norms = config.outputs.norms
        norms_module_type = config.outputs.norms_module if track_norms else "rule_based"
    stop = Stop(config.mode)
    #training is seeded from the training seed; testing from the test seed, whatever the training seed
    run_seed = config.seeds.training if training else config.seeds.test

    def run():
        for this_type in agent_types:
            start_episode = start_episodes.get(this_type, 1)
            path = (society_checkpoint_path(checkpoint_path, mix, this_type) if training else loading_checkpoint_path(checkpoint_path, mix, this_type))
            file_string = scenario.file_string(training, settings, mix, this_type)
            model_inst = scenario.build_model({"settings": settings, "society_mix": mix, "agent_type": this_type, "max_episodes": max_episodes,
                                               "training": training, "checkpoint_path": path, "write_data": config.outputs.write_data,
                                               "track_norms": track_norms, "seed": run_seed, "norms_module_type": norms_module_type,
                                               "start_episode": start_episode, "training_config": training_config, "file_string": file_string,
                                               "write_agent_report": config.test_options.agent_report if config.test_options else True})
            model_inst.checkpoint_every = config.training_options.checkpoint_every
            observer = apply_test_options(config, model_inst)
            attach_step_log(config, model_inst, file_string, this_type, condition)
            if start_episode > 1:
                model_inst.reseed_for_continuing()
                print(f"Continuing {this_type}'s training from episode {start_episode}")
            if training and mix != "homogeneous":
                record_agent_types(path, model_inst.get_living_agents())
            convergence = None
            if training and config.training_options.until_converged:
                #the scenario's criterion (src/convergence.py CRITERIA), from its own episode report, which must be written
                if not config.outputs.write_data:
                    raise SystemExit("--until-converged needs the run's data written (--write-data y): convergence is assessed from its model episode report")
                convergence = ConvergenceMonitor(results_dir()+report_prefix+file_string+".csv",
                                                 results_dir()+CONVERGENCE_PREFIX+file_string+".json", model_inst.min_epsilon,
                                                 max_episodes=config.training_options.convergence_max_episodes, **CRITERIA[name])
            run_simulation(model_inst, False, config.outputs.wandb_project, convergence, stop)
            save_observations(observer, file_string, stop)
            model_inst.backend.close()
            if stop.requested:
                raise RunStopped(signal.Signals(stop.requested[0]).name)
    with norms_settings(norms):
        run_recorded(config, run, stop)


def execute(config, checkpoint=None, ask_continue=None, ask_days=None):
    """
    Run a RunConfig (a harvest scenario's here; a Melting Pot scenario's in execute_melting_pot). checkpoint: a test run's (absolute root, the name
    it was given by), if already resolved (run.py's prompt); ask_continue(prompt): whether to continue a stopped training run outside a run
    folder (None: --continue must say); ask_days(): a test run's days when neither its checkpoint's name nor its settings say (None: an
    error)
    """
    config = in_a_run_folder(config)
    #before any model is built, so every report and checkpoint path is the run folder's own
    use_run_folder_layout()
    if naming._melting_pot(config.scenario.name):
        return execute_melting_pot(config, checkpoint, ask_continue)
    scenario = scenarios.get(config.scenario.name)
    training = config.mode == "train"
    set_threads(config.threads)
    num_agents = config.society.num_agents
    num_allocations = _groups(config)
    mixed_allotments = _mixed_allotments(config)
    seasons = bool(config.scenario.get("seasons"))
    season_length = config.scenario.get("season_length", 25) if seasons else 25
    commons_parameters = _commons(config)
    width, height = scenario.grid({"num_agents": num_agents})
    flags = {"continue_run": config.training_options.continue_run}
    if training:
        max_days = config.episodes.days
        training_config, config_name = training_config_of(config)
        #the run folder's checkpoint/ holds this run's checkpoint alone; its settings are in run.json and checkpoint's settings.json
        checkpoint_path = RUN_FOLDER_CHECKPOINT_DIR+str(num_agents)+"_agents/"
        max_episodes = 0
    else:
        root, name = checkpoint or checkpoint_root(config)
        checkpoint_path = root+str(num_agents)+"_agents/"
        max_days = config.episodes.days or checkpoint_max_days(name, checkpoint_path)
        if max_days is None:
            if ask_days is None:
                raise SystemExit(f"--days: needed, as neither the checkpoint's name nor its settings ({checkpoint_path}) say its days")
            max_days = ask_days()
        training_config, config_name = training_config_of(config, checkpoint_path)
        max_episodes = config.episodes.test_episodes or DEFAULT_TEST_EPISODES
    write_data = config.outputs.write_data
    agent_type = config.society.agent_types
    condition = naming.harvest_condition(config.scenario.name, seasons, season_length, num_allocations, mixed_allotments,
                                         config.society.mix, num_agents, max_days, commons_parameters, config_name)
    norms, norms_record = norms_config_of(config)
    enter_run_folder(config, condition,
                     {"scenario": config.scenario.name, "seasons": seasons, "season_length": season_length if seasons else None,
                      "max_days": max_days, "society_mix": config.society.mix, "agent_type": agent_type, "num_agents": num_agents,
                      "num_allocations": num_allocations, "mixed_allotments": mixed_allotments, "commons_parameters": commons_parameters,
                      "write_data": write_data, "max_episodes": max_episodes, "checkpoint": None if training else checkpoint_path,
                      "training_config": training_config.to_dict(), **({"norms_config": norms_record} if norms_record else {})},
                     flags, ask_continue)
    start_episodes = {}
    if training:
        training_types = agent_types_to_run(config.society.mix) if agent_type == "all" else [agent_type]
        #a run that has already saved here can only be continued, never overwritten
        start_episodes = continued_episodes(checkpoint_path, training_types, config.society.mix,
                                            {t: naming.output_file_string(True, config.scenario.name, seasons, None, mixed_allotments,
                                                                          config.society.mix, t) for t in training_types}, flags, ask_continue)
        prepare_training_checkpoints(checkpoint_path, training_types,
                                     {"scenario": config.scenario.name, "seasons": seasons, "season_length": season_length if seasons else None,
                                      "num_allocations": num_allocations, "allotment_regrowth_delays": None,
                                      "max_days": max_days, "seed": config.seeds.training, "num_agents": num_agents, "society_mix": config.society.mix,
                                      "mixed_allotments": mixed_allotments if config.scenario.name == "allotment" and config.society.mix != "homogeneous" else None,
                                      **({"commons_parameters": commons_parameters} if commons_parameters else {}),
                                      #allotment agents always can throw between allotments; recorded for allotment only, so the settings
                                      #of other scenarios' checkpoints (and of allotment checkpoints trained with it on) still match
                                      **({"throw_between_allotments": True} if config.scenario.name == "allotment" else {}),
                                      #recorded only when it isn't the harvest scenarios' own, so runs trained with other parameters can't share a checkpoint
                                      **({"training_config": training_config.to_dict()} if training_config != tc.DEFAULT else {})},
                                     config.society.mix, continuing=start_episodes)
        print("Model variables will be written into", checkpoint_path)
        track_norms, render, norms_module_type = False, False, "rule_based"
    else:
        track_norms, render = config.outputs.norms, config.outputs.render
        norms_module_type = config.outputs.norms_module if track_norms else "rule_based"
    stop = Stop(config.mode)
    #training is seeded from the training seed; testing from the test seed, whatever the training seed, so every trained society faces
    #the same episodes
    run_seed = config.seeds.training if training else config.seeds.test
    common = {"society_mix": config.society.mix, "num_agents": num_agents, "num_start_berries": num_agents * 3, "num_allocations": num_allocations,
              "max_width": width, "max_height": height, "max_episodes": max_episodes, "max_days": max_days, "training": training,
              "checkpoint_path": checkpoint_path, "write_data": write_data, "track_norms": track_norms, "render": render,
              "wandb_project": config.outputs.wandb_project, "seed": run_seed, "norms_module_type": norms_module_type, "seasons": seasons,
              "season_length": season_length, "allotment_regrowth_delays": None, "mixed_allotments": mixed_allotments,
              "commons_parameters": commons_parameters, "training_config": training_config}
    types = agent_types_to_run(config.society.mix) if agent_type == "all" else [agent_type]

    def run():
        for this_type in types:
            build_and_run(config, scenario, {**common, "agent_type": this_type, "start_episode": start_episodes.get(this_type, 1)}, stop,
                          condition)
    with norms_settings(norms):
        run_recorded(config, run, stop)
