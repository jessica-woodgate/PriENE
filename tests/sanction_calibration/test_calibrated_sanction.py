"""
A calibrated sanction part (docs/sanction_calibration_plan.md §3.5): read_part takes f from the artefact (per setup or shared, at its
lambda or another), and refuses an artefact calibrated with other learning or rewards parts, flagged results, positive_sanction_only and
unknown keys; run resolution refuses a training run in another scenario and records the artefact's hash; mode: fixed and plain numbers
are read as before.
"""
import os

import pytest
import yaml

from src import training_config as tc
from src.run_interface import resolve
from src.sanction_calibration import artefact
from src.sanction_calibration.observer import SETUPS

SCENARIO = {"scenario": "basic", "seasons": False, "num_agents": 4, "days": 20, "society_mix": "homogeneous"}
F_UNIT = {s: 0.2 * (i + 1) for i, s in enumerate(SETUPS)}


def _write(path, values):
    with open(path, "w") as file:
        yaml.safe_dump(values, file)
    return str(path)


@pytest.fixture
def calibrated(tmp_path):
    """Learning and rewards parts, an artefact calibrated with them (lambda 0.5), and calibrated sanction parts, by name"""
    learning, rewards, _ = tc.split(tc.DEFAULT)
    files = {"learning": _write(tmp_path / "learning.yaml", learning), "rewards": _write(tmp_path / "rewards.yaml", rewards)}
    config = tc.compose(learning, rewards, {"sanction": 1.0})

    def entry(f_unit, flags=()):
        return {"f_unit": f_unit, "f": f_unit * 0.5, "flags": list(flags)}
    per_setup = {s: entry(f) for s, f in F_UNIT.items()}
    per_setup_b = dict(per_setup, veto=entry(F_UNIT["veto"], ["denominator_clamped"]))
    rules = {"A": {"per_setup": per_setup, "shared": dict(per_setup["average"], reference_setup="average")},
             "B": {"per_setup": per_setup_b, "shared": dict(per_setup["average"], reference_setup="average")}}
    files["artefact"] = str(tmp_path / "calibration" / "harvest.json")
    artefact.write(files["artefact"], {"environment": "harvest", "config_hash": tc.calibration_hash(config), "scenario": SCENARIO,
                                       "scenario_hash": artefact.scenario_hash(SCENARIO), "lambda": 0.5, "rules": rules, "societies": {},
                                       "seeds": {}, "code": {}})
    for name, values in {"per_setup": {"rule": "A", "scope": "per_setup"}, "shared": {"rule": "A", "scope": "shared", "lambda": 2.0},
                         "flagged": {"rule": "B", "scope": "per_setup"},
                         "allowed": {"rule": "B", "scope": "per_setup", "allow_flagged": True}}.items():
        files[name] = _write(tmp_path / f"{name}.yaml", {"mode": "calibrated", "artefact": files["artefact"], **values})
    return files


def test_a_calibrated_part_gives_each_setups_f_or_the_shared_one(calibrated):
    found = tc.read_part("sanction", calibrated["per_setup"])
    assert found["sanction_by_setup"] == {s: pytest.approx(f * 0.5) for s, f in F_UNIT.items()}
    assert found["sanction"] == pytest.approx(F_UNIT["average"] * 0.5)
    assert tc.read_part("sanction", calibrated["shared"]) == {"sanction": pytest.approx(F_UNIT["average"] * 2.0)}


def test_flagged_results_need_allow_flagged(calibrated):
    with pytest.raises(tc.TrainingConfigError, match="denominator_clamped"):
        tc.read_part("sanction", calibrated["flagged"])
    assert tc.read_part("sanction", calibrated["allowed"])["sanction_by_setup"]["veto"] == pytest.approx(F_UNIT["veto"] * 0.5)


@pytest.mark.parametrize("values, message", [
    ({"mode": "guessed", "sanction": 1.0}, "mode 'guessed'"),
    ({"mode": "calibrated", "rule": "A", "scope": "shared"}, "needs \\['artefact'\\]"),
    ({"mode": "calibrated", "artefact": "x.json", "rule": "A", "scope": "shared", "sanction": 2.0}, "not \\['sanction'\\]"),
    ({"mode": "calibrated", "artefact": "x.json", "rule": "A", "scope": "shared", "positive_sanction_only": True}, "two-sided"),
    ({"mode": "calibrated", "artefact": "missing.json", "rule": "A", "scope": "shared"}, "no such calibration artefact"),
])
def test_bad_sanction_parts_are_refused(tmp_path, values, message):
    with pytest.raises(tc.TrainingConfigError, match=message):
        tc.read_part("sanction", _write(tmp_path / "part.yaml", values))


def test_fixed_parts_and_numbers_read_as_before(tmp_path):
    assert tc.read_part("sanction", _write(tmp_path / "fixed.yaml", {"mode": "fixed", "sanction": 1.5})) == {"sanction": 1.5}
    assert tc.read_part("sanction", _write(tmp_path / "plain.yaml", {"sanction": 1.5})) == {"sanction": 1.5}
    assert tc.read_part("sanction", 0.4) == {"sanction": 0.4}
    assert tc.calibration_of(0.4) is None and tc.calibration_of(str(tmp_path / "plain.yaml")) is None


def test_a_composed_file_refuses_an_artefact_calibrated_with_other_parts(tmp_path, calibrated):
    path = _write(tmp_path / "composed.yaml", {"compose": {"learning": calibrated["learning"], "rewards": calibrated["rewards"],
                                                           "sanction": calibrated["per_setup"]}})
    assert tc.load(path).sanction_by_setup["maximin"] == pytest.approx(F_UNIT["maximin"] * 0.5)
    learning, _, _ = tc.split(tc.DEFAULT)
    other = _write(tmp_path / "other_learning.yaml", {**learning, "learning_rate": 0.0123})
    path = _write(tmp_path / "other.yaml", {"compose": {"learning": other, "rewards": calibrated["rewards"], "sanction": calibrated["per_setup"]}})
    with pytest.raises(tc.TrainingConfigError, match="recalibrate"):
        tc.load(path)
    _, rewards, _ = tc.split(tc.DEFAULT)
    positive = _write(tmp_path / "positive_rewards.yaml", {**rewards, "positive_sanction_only": True})
    path = _write(tmp_path / "positive.yaml", {"compose": {"learning": calibrated["learning"], "rewards": positive,
                                                           "sanction": calibrated["per_setup"]}})
    with pytest.raises(tc.TrainingConfigError, match="positive_sanction_only"):
        tc.load(path)


def test_a_composed_file_is_final_when_its_learning_part_is(tmp_path, calibrated):
    path = _write(tmp_path / "composed.yaml", {"compose": {"learning": calibrated["learning"], "rewards": calibrated["rewards"],
                                                           "sanction": calibrated["per_setup"]}})
    assert "its learning part isn't final" in tc.final_problem(path)
    tc.mark_final(calibrated["learning"])
    assert tc.final_problem(path) is None
    assert tc.composed_sources(path) == {"learning": calibrated["learning"], "rewards": calibrated["rewards"],
                                         "sanction": calibrated["per_setup"], "artefact": calibrated["artefact"]}
    #a flagged result is refused here too, as when it is loaded
    flagged = _write(tmp_path / "composed_flagged.yaml", {"compose": {"learning": calibrated["learning"], "rewards": calibrated["rewards"],
                                                             "sanction": calibrated["flagged"]}})
    assert "denominator_clamped" in tc.final_problem(flagged)


def test_a_final_experiment_freezes_a_composed_calibrated_config_as_the_whole_config(tmp_path, calibrated):
    from src import final_runs as fr
    from tests.test_final_runs import experiment_file, git_repo
    tc.mark_final(calibrated["learning"])
    path = _write(tmp_path / "composed.yaml", {"compose": {"learning": calibrated["learning"], "rewards": calibrated["rewards"],
                                                           "sanction": calibrated["per_setup"]}})
    experiment = fr.load(experiment_file(tmp_path, config=path, train={**SCENARIO, "seasons": "n"}))
    manifest = fr.freeze(experiment, repo=git_repo(tmp_path), log=lambda *a: None)
    frozen = os.path.join(experiment["folder"], fr.FROZEN_CONFIG)
    assert tc.composed_parts(frozen) is None and tc.load(frozen) == tc.load(path)
    assert tc.load(frozen).sanction_by_setup["veto"] == pytest.approx(F_UNIT["veto"] * 0.5)
    sources = manifest["files"][fr.FROZEN_CONFIG]["composed_from"]
    assert set(sources) == {"learning", "rewards", "sanction", "artefact"}
    assert sources["artefact"]["sha256"] == fr.sha256(calibrated["artefact"])
    readme = open(os.path.join(experiment["folder"], "README.md")).read()
    assert "the whole config given by the composed" in readme and "veto" in readme
    #the artefact was calibrated in 20-day basic harvest: an experiment training in another scenario is refused before freezing
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(fr.FinalRunError, match="calibrated in another scenario: days 200"):
        fr.load(experiment_file(other, config=path, train={**SCENARIO, "seasons": "n", "days": 200}))


def _train(calibrated, **changes):
    flags = {**SCENARIO, "agent_types": "maximin", "learning": calibrated["learning"], "rewards": calibrated["rewards"],
             "sanction": calibrated["per_setup"], **changes}
    return resolve.resolve("train", flags=flags)


def test_a_training_run_with_a_calibrated_sanction_records_its_artefact(calibrated):
    r = _train(calibrated)
    assert not r.problems, r.problems
    assert r.config.training.hashes[calibrated["artefact"]] == artefact.file_sha256(calibrated["artefact"])
    from src.run_interface.execute import training_config_of
    config = training_config_of(r.config)[0]
    assert config.sanction_for("maximin") == pytest.approx(F_UNIT["maximin"] * 0.5)


def test_a_training_run_in_another_scenario_or_with_other_parts_is_refused(calibrated, tmp_path):
    problems = " ".join(_train(calibrated, days=200, num_agents=6).problems)
    assert "calibrated in another scenario" in problems and "days 200 (calibrated with 20)" in problems
    assert "num_agents 6 (calibrated with 4)" in problems
    learning, _, _ = tc.split(tc.DEFAULT)
    other = _write(tmp_path / "other_learning.yaml", {**learning, "gamma": 0.5})
    assert any("recalibrate" in p for p in _train(calibrated, learning=other).problems)


def test_an_artefact_changed_by_hand_is_refused(calibrated):
    with open(calibrated["artefact"]) as file:
        import json
        content = json.load(file)
    content["scenario"]["days"] = 200
    with open(calibrated["artefact"], "w") as file:
        json.dump(content, file)
    assert any("scenario_hash" in p for p in _train(calibrated, days=200).problems)
