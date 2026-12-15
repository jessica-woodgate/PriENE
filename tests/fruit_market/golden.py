"""
Fruit Market's golden outputs: what its scenario does, recorded before the shared Melting Pot layer (src/melting_pot/) was extracted from
it (14 Dec 2026), so the refactor can be checked to leave it exactly as it was. Every output is text, compared exactly
(tests/fruit_market/test_fruit_market_golden.py):
    - naming and resolution: each flag set's resolved RunConfig, file string, checkpoint name, condition, settings, config name,
      environment and run folder; describe's text; run.json records read back; a test's settings from its checkpoint
    - model runs on the stand-in substrate (tests/fruit_market/fruit_market_stand_in.py) with scripted, seeded actions, so nothing
      depends on TensorFlow's arithmetic: training and test reports, agent reports, norms files, observations and sanction observations,
      for every option
    - one run through run.py's execute (stand-in substrate, DQN agents): its file tree, settings.json, run.json's configuration and
      its reports' headers (their values depend on TensorFlow's arithmetic, so they aren't compared)
Record again only for an intended change in behaviour:
    python -m tests.fruit_market.golden --record
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FOLDER = os.path.join(REPO, "tests", "reference_data", "fruit_market_golden")
ROLES = ["apple_farmer", "apple_farmer", "banana_farmer", "banana_farmer"]
#flag sets resolved for training (by the run interface's field names)
FLAG_SETS = {
    "defaults": {},
    "short": {"steps": 200, "players": 4, "grappling": "n"},
    "options": {"well_being": "preference", "sanction_mode": "joint", "observation": "view", "society_mix": "heterogeneous",
                "agent_types": "maximin"},
    "learning_config": {"training_config": "configs/training/fruit_market_calibration.yaml", "players": 8},
    "parts": {"learning": "configs/training/fruit_market_learning.yaml", "sanction": "2.5"},
}
#model runs: options of FruitMarketModel, and whether it trains
MODEL_RUNS = {
    "train_utilitarian": ({"agent_type": "utilitarian", "training": True}, {}),
    "train_baseline_mixed": ({"agent_type": "maximin", "training": True, "society_mix": "heterogeneous"}, {}),
    "test_average_norms": ({"agent_type": "average", "training": False, "track_norms": True}, {}),
    "test_veto_bayesian": ({"agent_type": "veto", "training": False, "track_norms": True, "norms_module_type": "bayesian"}, {}),
    "test_joint_preference_view": ({"agent_type": "egalitarian", "training": False},
                                   {"sanction_mode": "joint", "well_being_mode": "preference", "observation_mode": "view"}),
    "test_grappling_off_observed": ({"agent_type": "majoritarian", "training": False, "observe": True}, {"grappling": False}),
}
STEPS, EPISODES = 25, 2


def _text(value):
    return json.dumps(value, indent=1, sort_keys=True, default=str) + "\n"


def naming_outputs(tmp):
    """Resolution and names for each flag set, describe's text, run.json records read back, and a test's settings from a checkpoint"""
    from src.run_interface import naming, records, resolve, scenarios
    out = {"describe.txt": scenarios.describe("fruit_market") + "\n" + scenarios.describe("fruit_market", "test") + "\n"}
    for name, flags in FLAG_SETS.items():
        r = resolve.resolve("train", {"scenario": "fruit_market", **flags})
        assert not r.problems, r.problems
        config = r.config
        located = naming.in_a_run_folder(config)
        out[f"naming/{name}.json"] = _text({
            "config": config.to_dict(), "sources": r.sources, "warnings": r.warnings,
            "file_string": naming.file_string(config, "utilitarian"), "checkpoint_name": naming.checkpoint_name(config),
            "condition": naming.condition(config, naming.config_name(config)), "settings": naming.fruit_market_settings(config),
            "config_name": naming.config_name(config), "environment": naming.environment_of(config.scenario.name),
            "run_folder": os.path.relpath(naming.run_folder(located, "utilitarian", naming.config_name(config)), os.getcwd()),
            "test_episodes": resolve.resolve("test", {"scenario": "fruit_market"}).values.get("test_episodes"),
        })
    record = {"configuration": {"scenario": "fruit_market", "max_days": 300, "num_agents": 4, "grappling": False, "well_being": "need",
                                "sanction": "joint", "observation": "view", "society_mix": "homogeneous", "agent_type": "all",
                                "mode": "test", "seed": 3, "test_seed": 4000, "max_episodes": 50, "checkpoint": "/x/y/"},
              "command": ["python", "run.py", "test", "--training-config", "configs/training/fruit_market.yaml"]}
    out["naming/from_record.json"] = _text(records.from_record(record).to_dict())
    #a test run's settings come from its checkpoint
    root = os.path.join(tmp, "checkpoint_root")
    os.makedirs(os.path.join(root, "4_agents"))
    settings = {"scenario": "fruit_market", "max_days": 120, "num_agents": 4, "grappling": False, "well_being": "preference",
                "sanction": "joint", "observation": "view", "seed": 9, "society_mix": "homogeneous"}
    with open(os.path.join(root, "4_agents", "settings.json"), "w") as file:
        json.dump(settings, file)
    r = resolve.resolve("test", {"scenario": "fruit_market", "checkpoint": root, "seed": 9})
    values = {k: (v.replace(tmp, "<tmp>") if isinstance(v, str) else v) for k, v in r.values.items() if k != "_checkpoint_settings"}
    out["naming/test_from_checkpoint.json"] = _text({"values": values, "sources": r.sources, "problems": r.problems,
                                                     "config": r.config.to_dict() if r.config else None})
    return {k: v.replace(tmp, "<tmp>") for k, v in out.items()}


class Scripted:
    """Stands in for an agent's decision module: seeded random actions (grappling left out when it is off); never learns"""
    def __init__(self, rng, actions):
        self.rng, self.allowed, self.epsilon = rng, actions, 0.0

    def choose_action(self, observation):
        return int(self.rng.choice(self.allowed))

    def learn(self, *args):
        pass

    def start_episode(self):
        pass

    def save_models(self, episode):
        pass

    def get_epsilon(self):
        return 0.0

    def get_mean_loss(self):
        return 0.0


def _trees():
    from src.fruit_market import substrate as fm
    trees = np.zeros((fm.MAP_HEIGHT, fm.MAP_WIDTH), dtype=int)
    for x in range(8, 16):
        trees[12, x] = fm.RIPE_APPLE if x % 2 else fm.RIPE_BANANA
        trees[16, x] = fm.RIPE_BANANA if x % 2 else fm.RIPE_APPLE
    #a tree of each player's own fruit one step ahead of it (the stand-in's players start at (10 + i, 15), facing north)
    for x, code in zip(range(10, 14), [fm.RIPE_APPLE, fm.RIPE_APPLE, fm.RIPE_BANANA, fm.RIPE_BANANA]):
        trees[14, x] = code
    return trees


def model_outputs(tmp):
    """Each model run's report files, observations (hashed) and sanction observations"""
    from src.fruit_market import substrate as fm
    from src.fruit_market.model import FruitMarketModel
    from src.output_paths import results_dir
    from src.sanction_calibration.observer import SanctionObserver
    from tests.fruit_market.fruit_market_stand_in import StandInBackend
    out = {}
    for name, (run, options) in MODEL_RUNS.items():
        folder = os.path.join(tmp, name)
        os.makedirs(folder)
        os.chdir(folder)
        if not run["training"]:
            #a test loads a checkpoint: a trainer's untrained networks, saved as a run's end saves them
            trainer = FruitMarketModel("homogeneous", len(ROLES), run["agent_type"], 1, STEPS, True, "checkpoints/", False, False,
                                       filepath="trainer", seed=11, backend=StandInBackend(ROLES), **options)
            trainer.finish_episode(collect_data=False)
        backend = StandInBackend(ROLES, trees=_trees(), inventories=[(2, 1), (1, 2), (0, 3), (3, 0)])
        model = FruitMarketModel(run.get("society_mix", "homogeneous"), len(ROLES), run["agent_type"], EPISODES, STEPS, run["training"],
                                 "checkpoints/", True, run.get("track_norms", False), filepath=name, seed=11,
                                 norms_module_type=run.get("norms_module_type", "rule_based"), backend=backend, **options)
        rng = np.random.default_rng(5)
        allowed = [a for a in range(fm.NUM_ACTIONS) if options.get("grappling", True) or a not in fm.GRAPPLING_ACTIONS]
        for agent in model.schedule.agents:
            agent.decision_module = Scripted(rng, allowed)
        observer = None
        if run.get("observe"):
            observer = SanctionObserver(len(ROLES), harmful=("hold_attempts", "shove_attempts", "pull_attempts", "grapple_connects"))
            model.sanction_observer = observer
        observations = hashlib.sha256()
        while model.episode <= EPISODES:
            for agent in model.schedule.agents:
                observations.update(np.asarray(model.observe(agent), dtype=float).round(10).tobytes())
            model.step()
        model.finish_episode(collect_data=False)
        out[f"models/{name}/observations.sha256"] = observations.hexdigest() + "\n"
        out[f"models/{name}/actions.json"] = _text(backend.actions)
        for path in sorted(glob.glob(os.path.join(results_dir(), "*")) + glob.glob("*.json") + glob.glob("*.csv")):
            if os.path.isfile(path):
                with open(path) as file:
                    out[f"models/{name}/{os.path.basename(path)}"] = file.read()
        if observer is not None:
            out[f"models/{name}/sanction_observations.json"] = _text({k: (np.asarray(v).round(10) if np.asarray(v).dtype.kind == "f" else np.asarray(v)).tolist()
                                                                     for k, v in observer.arrays().items()})
        os.chdir(tmp)
    return out


def execute_outputs(tmp, monkeypatch=None):
    """One training run through the run interface's execute: stand-in substrate, DQN agents, a step into the second episode"""
    from src.fruit_market.model import FruitMarketModel
    from src.run_interface import execute, resolve
    from src import output_paths
    from tests.fruit_market.fruit_market_stand_in import StandInBackend
    original = FruitMarketModel.__init__

    def init(self, *args, **kwargs):
        kwargs.setdefault("backend", StandInBackend(["apple_farmer", "banana_farmer"]))
        original(self, *args, **kwargs)
        self.min_epsilon = 0.9995
    FruitMarketModel.__init__ = init
    cwd = os.getcwd()
    folder = os.path.join(tmp, "execute")
    os.makedirs(folder)
    os.chdir(folder)
    try:
        r = resolve.resolve("train", {"scenario": "fruit_market", "steps": 3, "players": 2, "grappling": "n", "agent_types": "utilitarian",
                                      "seed": 42})
        execute.execute(r.config)
    finally:
        FruitMarketModel.__init__ = original
        os.chdir(cwd)
        output_paths.use_run_folder_layout(False)
    out = {}
    tree = sorted(os.path.relpath(path, folder) for path in glob.glob(os.path.join(folder, "**"), recursive=True))
    out["execute/tree.txt"] = "\n".join(tree) + "\n"
    run_folder = glob.glob(os.path.join(folder, "runs", "fruit_market", "fruit_market_adhoc", "train", "*", "*", "*"))[0]
    with open(os.path.join(run_folder, "checkpoint", "2_agents", "settings.json")) as file:
        out["execute/settings.json"] = file.read()
    with open(os.path.join(run_folder, "run.json")) as file:
        configuration = json.load(file)["configuration"]
    configuration["folder"] = os.path.relpath(configuration["folder"], folder)
    out["execute/run_configuration.json"] = _text(configuration)
    for path in sorted(glob.glob(os.path.join(run_folder, "reports", "*.csv"))):
        with open(path) as file:
            out[f"execute/headers/{os.path.basename(path)}"] = file.readline()
    return {k: v.replace(tmp, "<tmp>") for k, v in out.items()}


def outputs():
    """Every golden output, by its path under the golden folder"""
    cwd = os.getcwd()
    tmp = os.path.realpath(tempfile.mkdtemp(prefix="fm_golden_"))
    os.chdir(tmp)
    try:
        return {**naming_outputs(tmp), **model_outputs(tmp), **execute_outputs(tmp)}
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)


def record():
    if os.path.isdir(FOLDER):
        shutil.rmtree(FOLDER)
    for path, text in outputs().items():
        full = os.path.join(FOLDER, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as file:
            file.write(text)
    print(f"recorded {FOLDER}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    if parser.parse_args().record:
        record()
