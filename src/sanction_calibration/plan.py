"""
The calibration's runs, stage by stage (docs/sanction_calibration.md §4.2-§4.3, §6.1), each a run.py command in a run folder of its
own under the spec's folder (runs/<environment>/<name>/):

    stage 1  rollouts of the random society (by type, and uniform for sensitivity) and of the baseline society (one per training seed);
             the baseline society trained first where the spec names no existing runs (Fruit Market)
    stage 2  Rule B's candidates for the reference setup: f_c for each candidate, and the sanction-only society, per training seed, each
             trained (f_c = 1 reused from f1_candidate_runs where given) and rolled out
    stage 3  lambda = 1 societies: every setup trained with each of the spec's rules' shared calibrated sanction (from the artefact),
             per training seed, and rolled out; with the spec's rules A alone it needs stage 1, not stage 2; and every setup with
             each of the spec's fixed_sanctions (hand-set f, as {setup}_fixed<f>), beside them
Stage 4 (per-setup scope, other lambdas) is decided at gate 3 (§6.2) and isn't planned here.

Every training run uses the spec's training config as parts (learning, and harvest's rewards) and a generated sanction part, all written
to <folder>/parts/; a rollout is a test run with the observer on (--observe-sanctions y) at the calibration's test seed.
"""
import os
from dataclasses import dataclass

import yaml

from src import training_config as tc
from src.run_record import read_status
from . import environments
from .spec import _repo

ROLLOUTS, TRAIN = "rollouts", "train"
STAGES = (1, 2, 3)
RULES = ("A", "B")


@dataclass(frozen=True)
class Run:
    id: str                 #its folder under the spec's folder, e.g. train/average_f3/seed_1, rollouts/baseline/seed_1
    stage: int
    kind: str               #train or rollout
    society: str            #baseline, random_by_type, random_uniform, or a trained society (average_f3, average_sanction_only, maximin_A)
    seed: int               #the training seed (None for the random societies' rollouts)
    command: tuple          #with {python}, {repo} and {calibration} (the spec's folder) for this machine to fill in
    after: str = None       #the run it needs first (a rollout's training run)

    def folder(self, spec):
        return os.path.join(spec.folder, self.id)


class PlanError(ValueError):
    pass


def candidate_label(value):
    """f3 for 3, f0.5 for 0.5: as rules.py reads a candidate's f_c back"""
    return f"f{float(value):g}"


def fixed_label(value):
    """fixed1 for 1, fixed0.5 for 0.5: a stage-3 society trained with a hand-set sanction (apart from stage 2's f_c candidates)"""
    return f"fixed{float(value):g}"


# ── the generated training config parts ─────────────────────────

def parts(spec):
    """Every part a training run uses, by name, as {name: (path relative to the spec's folder, its values)}"""
    learning, rewards, _ = tc.split(tc.load(spec.training_config))
    found = {"learning": ("parts/learning.yaml", learning),
             "learning_sanction_only": ("parts/learning_sanction_only.yaml", {**learning, "environment_reward_weight": 0.0}),
             "sanction_sanction_only": ("parts/sanction_sanction_only.yaml", {"sanction": 1.0})}
    if spec.environment == "harvest":
        found["rewards"] = ("parts/rewards.yaml", rewards)
    for value in spec.candidates:
        found[f"sanction_{candidate_label(value)}"] = (f"parts/sanction_{candidate_label(value)}.yaml", {"sanction": float(value)})
    for value in spec.fixed_sanctions:
        found[f"sanction_{fixed_label(value)}"] = (f"parts/sanction_{fixed_label(value)}.yaml", {"sanction": float(value)})
    for rule in RULES:
        found[f"sanction_{rule}_shared"] = (f"parts/sanction_{rule}_shared.yaml",
                                            {"mode": "calibrated", "artefact": spec.artefact, "rule": rule, "scope": "shared"})
    return found


def write_parts(spec):
    """Write the generated parts (unchanged ones left alone, so a planned run's files never change under it)"""
    for path, values in parts(spec).values():
        full = os.path.join(spec.folder, path)
        text = yaml.safe_dump(values, sort_keys=True)
        if os.path.exists(full):
            with open(full) as file:
                if file.read() == text:
                    continue
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as file:
            file.write(text)


def _part(spec, name):
    return "{calibration}/" + parts(spec)[name][0]


# ── commands ────────────────────────────────────────────────────

def _common(spec):
    #one TensorFlow thread a run, as the final runs and the sweeps (a job step has one CPU)
    from src.sweep.environments.base import run_flags
    return ["--yes", "--purpose", "calibration", "--write-data", "y", "--num-threads", "1", *run_flags(spec.scenario_settings())]


def train_command(spec, adapter, run_id, agent_type, seed, sanction, sanction_only=False):
    learning = _part(spec, "learning_sanction_only" if sanction_only else "learning")
    rewards = ["--rewards", _part(spec, "rewards")] if spec.environment == "harvest" else []
    return ("{python}", "{repo}/run.py", "train", "--run-folder", "{calibration}/" + run_id, *_common(spec), "--agent-type", agent_type,
            "--seed", str(seed), "--learning", learning, *rewards, "--sanction", _part(spec, sanction), *spec.training_length_flags())


def rollout_command(spec, adapter, run_id, checkpoint, agent_type, seed, epsilon, random_actions="uniform"):
    report = ["--agent-report", "n"] if spec.environment in environments.MELTING_POT else []
    return ("{python}", "{repo}/run.py", "test", "--run-folder", "{calibration}/" + run_id, *_common(spec), "--agent-type", agent_type,
            "--seed", str(seed), "--test-seed", str(spec.test_seed), "--checkpoint", checkpoint, "--test-episodes", str(spec.episodes),
            "--norms", "n", "--test-epsilon", f"{float(epsilon):g}", "--random-actions", random_actions, "--observe-sanctions", "y", *report)


# ── the stages ──────────────────────────────────────────────────

def _trained(spec, adapter, stage, society, agent_type, seed, sanction, existing=None, sanction_only=False):
    """A trained society's rollout at one seed, and its training run unless existing (a run folder) is given"""
    train_id = f"{TRAIN}/{society}/seed_{seed}"
    runs = []
    if existing is None:
        runs.append(Run(train_id, stage, "train", society, seed, train_command(spec, adapter, train_id, agent_type, seed, sanction, sanction_only)))
        checkpoint = "{calibration}/" + train_id
    else:
        checkpoint = existing
    rollout_id = f"{ROLLOUTS}/{society}/seed_{seed}"
    runs.append(Run(rollout_id, stage, "rollout", society, seed,
                    rollout_command(spec, adapter, rollout_id, checkpoint, agent_type, seed, spec.epsilon),
                    after=train_id if existing is None else None))
    return runs


def _existing(folder, *names):
    """A run folder in an existing experiment the spec names (None: none named, so it is trained)"""
    return None if folder is None else os.path.join(_repo(folder), *names)


def stage_runs(spec, stage):
    adapter = environments.get(spec.environment)
    runs = []
    if stage == 1:
        for seed in spec.training_seeds:
            runs += _trained(spec, adapter, 1, "baseline", "baseline", seed, "sanction_sanction_only",
                             existing=_existing(spec.baseline_runs, f"seed_{seed}"))
        #the random society: one rollout of the first baseline checkpoint, every action random (its weights are never used)
        first = spec.training_seeds[0]
        checkpoint = _existing(spec.baseline_runs, f"seed_{first}") or "{calibration}/" + f"{TRAIN}/baseline/seed_{first}"
        after = None if spec.baseline_runs else f"{TRAIN}/baseline/seed_{first}"
        for kind in ("by_type", "uniform"):
            run_id = f"{ROLLOUTS}/random_{kind}"
            runs.append(Run(run_id, 1, "rollout", f"random_{kind}", None,
                            rollout_command(spec, adapter, run_id, checkpoint, "baseline", first, 1.0, kind), after=after))
    elif stage == 2:
        setup = spec.reference_setup
        for value in spec.candidates:
            label = candidate_label(value)
            for seed in spec.training_seeds:
                existing = _existing(spec.f1_candidate_runs, setup, f"seed_{seed}") if float(value) == 1.0 else None
                runs += _trained(spec, adapter, 2, f"{setup}_{label}", setup, seed, f"sanction_{label}", existing=existing)
        for seed in spec.training_seeds:
            runs += _trained(spec, adapter, 2, f"{setup}_sanction_only", setup, seed, "sanction_sanction_only", sanction_only=True)
    elif stage == 3:
        for rule in spec.rules:
            for setup in spec.setups:
                for seed in spec.training_seeds:
                    runs += _trained(spec, adapter, 3, f"{setup}_{rule}", setup, seed, f"sanction_{rule}_shared")
        for value in spec.fixed_sanctions:
            label = fixed_label(value)
            for setup in spec.setups:
                for seed in spec.training_seeds:
                    runs += _trained(spec, adapter, 3, f"{setup}_{label}", setup, seed, f"sanction_{label}")
    else:
        raise PlanError(f"stage {stage} isn't planned here (stages {list(STAGES)}; stage 4 is decided at gate 3)")
    return runs


def every_run(spec, stages=STAGES):
    return [run for stage in stages for run in stage_runs(spec, stage)]


def state(spec, run):
    return read_status(run.folder(spec))


def not_ready(spec, stage):
    """Why a stage can't start yet (None: it can): the previous stage's runs must be complete, and stage 3 needs the artefact with the
    shared result of each of the spec's rules. Stage 2 is Rule B's, so with the spec's rules A alone stage 3 waits for stage 1 instead"""
    if stage > 1:
        previous = 1 if stage == 3 and "B" not in spec.rules else stage - 1
        unfinished = [run.id for run in stage_runs(spec, previous) if state(spec, run) != "complete"]
        if unfinished:
            return f"stage {previous} isn't complete ({len(unfinished)} runs, e.g. {unfinished[0]})"
    if stage == 3:
        from . import artefact
        try:
            content = artefact.read(spec.artefact)
        except artefact.ArtefactError as error:
            return str(error)
        missing = [rule for rule in spec.rules if not content["rules"].get(rule, {}).get("shared")]
        if missing:
            return f"{spec.artefact} has no shared result for rule {missing} (compute after stage {2 if 'B' in missing else 1})"
    return None


def rollout_societies(spec, stages=STAGES):
    """The rollouts each society has, in seed order: {society: [(seed, run)]}"""
    found = {}
    for run in every_run(spec, stages):
        if run.kind == "rollout":
            found.setdefault(run.society, []).append((run.seed, run))
    return found
