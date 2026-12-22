"""
The calibration pipeline (docs/sanction_calibration.md §4): a spec is checked at once; each stage's runs are planned with their
generated parts and commands; a stage waits for the one before (stage 3 for the artefact); and, end to end through run.py, a small harvest
calibration trains its societies, rolls them out, computes both rules into an artefact, and trains a society with the calibrated
sanction it gives.
"""
import json
import os

import numpy as np
import pytest
import yaml

from src import training_config as tc
from src.sanction_calibration import compute, launch, plan
from src.sanction_calibration.spec import SpecError, load

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _spec(tmp_path, **changes):
    config = tmp_path / "short.yaml"
    tc.save(tc.load(os.path.join(tc.CONFIG_DIR, "harvest.yaml")).with_values({"max_training_episodes": 2}), str(config))
    values = {"environment": "harvest", "name": "calibration_test", "training_config": str(config), "training_seeds": [1, 2],
              "test_seed": 5000, "episodes": 2, "candidates": [1, 3], "setups": ["average", "maximin"], "lambda": 1.0,
              "bootstrap": {"resamples": 200, "seed": 5001}, "output_root": str(tmp_path / "runs"),
              "artefact": str(tmp_path / "calibration" / "harvest.json"), "scenario": {"days": 10}, "training_length": "config"}
    values.update(changes)
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(values))
    return load(str(path))


def test_the_harvest_spec_loads():
    spec = load(os.path.join(REPO, "configs", "calibration", "harvest.yaml"))
    assert spec.training_seeds == (1, 2, 3, 4, 5) and spec.test_seed == 5000 and spec.candidates == (1, 3, 10)
    assert spec.folder.endswith(os.path.join("runs", "harvest", "harvest_calibration"))
    assert spec.artefact.endswith(os.path.join("calibration", "harvest.json"))


def test_every_problem_with_a_spec_is_named_at_once(tmp_path):
    with pytest.raises(SpecError) as error:
        _spec(tmp_path, environment="harvest", training_seeds=[201], test_seed=4000, episodes=1, candidates=[0], setups=["kantian"],
              reference_setup="veto", training_length="forever", scenario={"weather": "rain"})
    message = str(error.value)
    for part in ["reserved for sweeps", "reserved for final", "episodes 1", "candidates [0]", "kantian", "reference_setup 'veto'",
                 "training_length 'forever'", "['weather']"]:
        assert part in message, part


def test_the_stages_plan_their_runs(tmp_path):
    spec = _spec(tmp_path)
    first = plan.stage_runs(spec, 1)
    assert [r.id for r in first] == ["train/baseline/seed_1", "rollouts/baseline/seed_1", "train/baseline/seed_2", "rollouts/baseline/seed_2",
                                     "rollouts/random_by_type", "rollouts/random_uniform"]
    random_by_type = first[4]
    assert random_by_type.after == "train/baseline/seed_1" and "--test-epsilon" in random_by_type.command
    assert random_by_type.command[random_by_type.command.index("--random-actions") + 1] == "by_type"
    second = {r.id for r in plan.stage_runs(spec, 2)}
    assert {"train/average_f1/seed_1", "train/average_f3/seed_2", "train/average_sanction_only/seed_1",
            "rollouts/average_sanction_only/seed_2"} <= second
    third = {r.id for r in plan.stage_runs(spec, 3)}
    assert len(third) == 2 * 2 * 2 * 2 and "train/maximin_B/seed_2" in third
    #every rollout that needs a training run is in that run's chain, and no run is in two
    chains = launch.chains(first)
    assert sorted(r.id for chain in chains for r in chain) == sorted(r.id for r in first)
    assert [r.id for r in chains[0]] == ["train/baseline/seed_1", "rollouts/baseline/seed_1", "rollouts/random_by_type", "rollouts/random_uniform"]


def test_a_calibration_folder_with_the_old_selfish_name_is_refused_until_renamed(tmp_path):
    from src.sanction_calibration import cli
    spec = _spec(tmp_path)
    os.makedirs(os.path.join(spec.folder, "rollouts", "selfish", "seed_1"))
    with pytest.raises(SystemExit, match="rename them first") as error:
        cli.main(spec.path, stage=1, status=True)
    assert f"mv {os.path.join(spec.folder, 'rollouts', 'selfish')} {os.path.join(spec.folder, 'rollouts', 'baseline')}" in str(error.value)
    assert "train" not in str(error.value).split("first:")[1]
    os.rename(os.path.join(spec.folder, "rollouts", "selfish"), os.path.join(spec.folder, "rollouts", "baseline"))
    assert cli.main(spec.path, stage=1, status=True) == 0


def test_existing_runs_are_reused_and_not_trained(tmp_path):
    for name in ["baseline/seed_1", "baseline/seed_2", "average/seed_1", "average/seed_2"]:
        os.makedirs(tmp_path / "final" / name)
    spec = _spec(tmp_path, baseline_runs=str(tmp_path / "final" / "baseline"), f1_candidate_runs=str(tmp_path / "final"))
    first = plan.stage_runs(spec, 1)
    assert all(r.kind == "rollout" and r.after is None for r in first)
    assert str(tmp_path / "final" / "baseline" / "seed_1") in first[0].command
    second = plan.stage_runs(spec, 2)
    assert not [r for r in second if r.id.startswith("train/average_f1/")]
    assert str(tmp_path / "final" / "average" / "seed_2") in next(r for r in second if r.id == "rollouts/average_f1/seed_2").command


def test_the_generated_parts_give_the_spec_config_and_each_sanction(tmp_path):
    spec = _spec(tmp_path)
    plan.write_parts(spec)
    read = {name: tc.read_part(name.split("_")[0], os.path.join(spec.folder, path)) for name, (path, _) in plan.parts(spec).items()
            if not name.endswith("_shared")}
    assert tc.compose(read["learning"], read["rewards"], read["sanction_f3"]) == tc.load(spec.training_config).with_values({"sanction": 3.0})
    assert read["learning_sanction_only"]["environment_reward_weight"] == 0.0 and read["sanction_sanction_only"] == {"sanction": 1.0}


def test_a_stage_waits_for_the_one_before_and_stage_3_for_the_artefact(tmp_path):
    spec = _spec(tmp_path)
    assert plan.not_ready(spec, 1) is None
    assert "stage 1 isn't complete" in plan.not_ready(spec, 2)
    with pytest.raises(plan.PlanError, match="can't start"):
        launch.run_stage(spec, 2)


def test_with_rule_a_alone_stage_3_trains_only_it_and_needs_only_stage_1(tmp_path, monkeypatch):
    from src.run_record import write_status
    from src.sanction_calibration import artefact
    spec = _spec(tmp_path, rules=["A"])
    third = {r.id for r in plan.stage_runs(spec, 3)}
    assert len(third) == 2 * 2 * 2 and "train/maximin_A/seed_2" in third and not [i for i in third if "_B/" in i]
    #stage 3 waits for stage 1, not for stage 2 (Rule B's candidates, never run here)
    assert "stage 1 isn't complete" in plan.not_ready(spec, 3)
    for run in plan.stage_runs(spec, 1):
        os.makedirs(run.folder(spec))
        write_status(run.folder(spec), "complete")
    assert "no such calibration artefact" in plan.not_ready(spec, 3)
    #an artefact with Rule A's shared result alone is enough; with both rules in the spec, it isn't
    monkeypatch.setattr(artefact, "read", lambda path: {"rules": {"A": {"shared": {"f": 2.0}}, "B": {}}})
    assert plan.not_ready(spec, 3) is None
    both = _spec(tmp_path)
    for run in plan.stage_runs(both, 2):
        os.makedirs(run.folder(both), exist_ok=True)
        write_status(run.folder(both), "complete")
    assert "no shared result for rule ['B']" in plan.not_ready(both, 3)


def test_a_spec_names_only_known_rules_and_positive_fixed_sanctions(tmp_path):
    with pytest.raises(SpecError, match=r"rules \['A', 'C'\]"):
        _spec(tmp_path, rules=["A", "C"])
    with pytest.raises(SpecError, match=r"fixed_sanctions \[1, 0\]"):
        _spec(tmp_path, fixed_sanctions=[1, 0])
    with pytest.raises(SpecError, match=r"fixed_sanctions \[1, 1.0\]"):
        _spec(tmp_path, fixed_sanctions=[1, 1.0])
    spec = _spec(tmp_path)
    assert spec.rules == ("A", "B") and spec.fixed_sanctions == ()


def test_stage_3_trains_every_setup_with_each_fixed_sanction_beside_the_rules(tmp_path):
    spec = _spec(tmp_path, rules=["A"], fixed_sanctions=[1, 8])
    third = plan.stage_runs(spec, 3)
    assert {r.society for r in third} == {"average_A", "maximin_A", "average_fixed1", "maximin_fixed1", "average_fixed8", "maximin_fixed8"}
    assert len(third) == 3 * 2 * 2 * 2
    #a fixed society's training run reads its own part, which gives that f; stage 2's candidate societies (average_f1) are distinct
    train = next(r for r in third if r.id == "train/maximin_fixed8/seed_2")
    part = train.command[train.command.index("--sanction") + 1]
    assert part.endswith("parts/sanction_fixed8.yaml") and train.command[train.command.index("--agent-type") + 1] == "maximin"
    plan.write_parts(spec)
    assert tc.read_part("sanction", os.path.join(spec.folder, "parts", "sanction_fixed8.yaml")) == {"sanction": 8.0}
    assert not [r for r in third if r.society == "average_f1"]


def test_only_runs_the_chains_named(tmp_path):
    spec = _spec(tmp_path)
    started = []

    def launch_run(command, folder, log_path):
        started.append(os.path.relpath(folder, spec.folder))
        return "complete"

    launch.run_stage(spec, 1, launch=launch_run, log=lambda line: None, only=["train/baseline/seed_2"])
    assert started == ["train/baseline/seed_2", "rollouts/baseline/seed_2"]
    with pytest.raises(plan.PlanError, match="not the first run of a chain"):
        launch.run_stage(spec, 1, launch=launch_run, only=["rollouts/baseline/seed_2"])


def test_job_scripts_run_each_societys_chains_as_job_steps(tmp_path):
    spec = _spec(tmp_path)
    paths = launch.job_scripts(spec, 1, time_limit="12:00:00", setup=["source activate prenv"], python="/env/bin/python")
    assert [os.path.relpath(p, spec.folder) for p in paths] == ["jobs/stage1_baseline.sh"]
    script = open(paths[0]).read()
    assert "#SBATCH --ntasks=2" in script and "#SBATCH --time=12:00:00" in script and "source activate prenv" in script
    assert f"SPEC={spec.path}" in script and "PYTHON=/env/bin/python" in script
    steps = [line for line in script.splitlines() if line.startswith("srun ")]
    assert [step.split("--only ")[1] for step in steps] == ["train/baseline/seed_1 &", "train/baseline/seed_2 &"]
    assert all('calibrate "$SPEC" --stage 1' in step for step in steps)
    with pytest.raises(ValueError, match="over"):
        launch.job_scripts(spec, 1, time_limit="25:00:00")
    with pytest.raises(plan.PlanError, match="can't start"):
        launch.job_scripts(spec, 2)


def test_a_harvest_calibration_end_to_end(tmp_path):
    #after 2 training episodes a greedy society never forages, so no sanction fires and Rule A's f is inf (never_fires, refused for
    #training); half-random trained societies give every rule something to measure
    spec = _spec(tmp_path, epsilon=0.5)
    for stage in (1, 2):
        outcomes = launch.run_stage(spec, stage, workers=4, log=lambda line: None)
        assert set(outcomes.values()) == {"complete"}, outcomes
    content = compute.compute(spec)
    assert content["rules"]["A"]["per_setup"].keys() == {"average", "maximin"}
    shared_b = content["rules"]["B"]["shared"]
    assert shared_b["reference_setup"] == "average" and set(shared_b["anchor_share"]) == {"f1", "f3", "sanction_only"}
    assert content["seeds"]["paired_episodes"] is True and len(content["rollouts"]) == 2 + 2 + 3 * 2
    assert content["scenario"]["days"] == 10
    shared_a = content["rules"]["A"]["shared"]
    assert np.isfinite(shared_a["f"]) and shared_a["f"] > 0 and not shared_a["flags"], shared_a
    #a society trained with the shared Rule A sanction the artefact gives
    part = tmp_path / "calibrated.yaml"
    part.write_text(yaml.safe_dump({"mode": "calibrated", "artefact": spec.artefact, "rule": "A", "scope": "shared"}))
    from tests.test_run_paths import run_py
    folder = tmp_path / "calibrated_run"
    run_py(tmp_path, ["train", "--yes", "--purpose", "calibration", "-s", "1", "--scenario", "basic", "--seasons", "n", "--num-agents", "4",
                      "--days", "10", "--society-mix", "homogeneous", "--agent-type", "maximin", "--write-data", "y",
                      "--learning", os.path.join(spec.folder, "parts", "learning.yaml"), "--rewards", os.path.join(spec.folder, "parts", "rewards.yaml"),
                      "--sanction", str(part), "--run-folder", str(folder)])
    with open(folder / "run.json") as file:
        record = json.load(file)["configuration"]
    assert record["training_config"]["sanction"] == pytest.approx(content["rules"]["A"]["shared"]["f"])
    assert spec.artefact in record["run_config"]["training"]["hashes"]
    #a rollout's observations are complete
    with np.load(compute.observations(os.path.join(spec.folder, "rollouts", "baseline", "seed_1"))) as saved:
        assert saved["episodes"].tolist() == [1, 2]
