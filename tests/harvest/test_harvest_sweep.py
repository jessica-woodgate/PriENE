"""
The harvest hyperparameter sweep (src/harvest/sweep/steps.py, src/harvest/sweep/summary.py; docs/harvest_sweep.md): sweep files and what they
refuse, the Latin hypercube, run folders and commands (the experiment runner's), seeds kept apart from the reward trials' and the final
experiments', early stopping, resuming, the summary and both selection rules on small fake sweeps, step A2's refinement and the final config.
Runs here are faked (files written as run.py writes them), except in the tiny end-to-end check of the real commands.
"""
import json
import os
import sys
import pandas as pd
import pytest
import yaml
from src import experiments as ex
from src import training_config as tc
from src.run_record import write_status, read_status
from src.harvest.sweep import steps as hs
from src.harvest.sweep import summary
from src.sweep.engine import SweepError

REPO = hs.REPO
BASE = "configs/training/suggested_s1_penalty10.yaml"


def write_sweep(tmp_path, name="sweep.yaml", **overrides):
    raw = {"name": "test", "step": "T", "output_root": str(tmp_path / "runs"), "base_config": BASE, "societies": ["baseline"],
           "seeds": [201, 202, 203], "train": {"scenario": "basic", "seasons": "n", "days": 200, "num_agents": 4},
           "search": {"method": "list", "include_base": True}, "configurations": [{"learning_rate": 0.001}, {"gamma": 0.9}],
           "selection": {"rule": "step_a"}}
    raw.update(overrides)
    path = tmp_path / name
    with open(path, "w") as file:
        yaml.safe_dump(raw, file)
    return str(path)


def loaded(tmp_path, **overrides):
    sweep = hs.load(write_sweep(tmp_path, **overrides))
    sweep.prepare()
    return sweep


# --- sweep files ---

def test_step_a1_is_a_latin_hypercube_of_16_configurations_drawn_the_same_every_time():
    first, second = hs.load(os.path.join(REPO, "configs/sweeps/harvest_A1.yaml")), hs.load(os.path.join(REPO, "configs/sweeps/harvest_A1.yaml"))
    assert first.configurations == second.configurations
    assert len(first.configurations) == 16 and first.configurations[0] == {"id": "c00", "values": {}}
    sampled = [c["values"] for c in first.configurations[1:]]
    #each list's values spread evenly over the 15 strata; each learning rate in its own fifteenth of the log range
    assert sorted(pd.Series([v["gamma"] for v in sampled]).value_counts()) == [3, 3, 3, 3, 3]
    assert sorted(pd.Series([v["exploration_episodes"] for v in sampled]).value_counts()) == [5, 5, 5]
    assert sorted(pd.Series([v["max_experiences"] for v in sampled]).value_counts()) == [7, 8]
    import math
    strata = sorted(int(15 * (math.log(v["learning_rate"]) - math.log(3e-5)) / (math.log(3e-3) - math.log(3e-5))) for v in sampled)
    assert strata == list(range(15))
    assert first.seeds == [201, 202, 203] and first.validation == {"test_seed": 3000, "episodes": 500}


def test_exploration_episodes_set_epsilon_decay_and_todays_value_is_todays_decay(tmp_path):
    sweep = loaded(tmp_path, configurations=[{"exploration_episodes": 1000}, {"exploration_episodes": 4606}])
    assert sweep.training_config({}).epsilon_decay == 0.001
    assert sweep.training_config({"exploration_episodes": 4606}) == sweep.training_config({})
    assert sweep.training_config({"exploration_episodes": 1000}).epsilon_decay == pytest.approx(0.00461)
    assert sweep.floor_episode({"exploration_episodes": 1000}) == 1000
    #everything else is the base config's, rewards included
    assert sweep.training_config({"exploration_episodes": 1000}).rewards == tc.load(os.path.join(REPO, BASE)).rewards


@pytest.mark.parametrize("values, message", [
    ({"rewards": {"death": -5}}, "rewards are fixed"), ({"ethics_rewards": {"eat": 0.5}}, "rewards are fixed"),
    ({"positive_sanction_only": True}, "rewards are fixed"), ({"epsilon_decay": 0.002}, "exploration_episodes"),
    ({"max_training_episodes": 100}, "until converged"), ({"sanction": 0.5}, "step B"), ({"num_agents": 8}, "scenario"),
    ({"not_a_parameter": 1}, "not a training parameter")])
def test_a_sweep_refuses_rewards_the_sanction_outside_step_b_and_scenario_parameters(tmp_path, values, message):
    with pytest.raises(ValueError, match=message):
        hs.load(write_sweep(tmp_path, configurations=[values]))


def test_step_b_can_sweep_the_sanction_and_step_a_is_baseline_only(tmp_path):
    sweep = hs.load(write_sweep(tmp_path, societies=["maximin", "veto"], configurations=[{"sanction": 0.25}], selection={"rule": "step_b"}))
    assert sweep.training_config(sweep.values("c01")).sanction == 0.25
    with pytest.raises(SweepError, match="baseline societies only"):
        hs.load(write_sweep(tmp_path, societies=["maximin"]))


@pytest.mark.parametrize("overrides", [{"seeds": [1, 201]}, {"seeds": [103]}, {"seeds": [4000]}, {"validation": {"test_seed": 1000}},
                                       {"validation": {"test_seed": 2000}}, {"validation": {"test_seed": 4000}},
                                       {"validation": {"test_seed": 201}}])
def test_seeds_never_meet_the_reward_trials_or_the_final_experiments(tmp_path, overrides):
    with pytest.raises(SweepError, match="reserved"):
        hs.load(write_sweep(tmp_path, **overrides))


def test_the_final_experiments_test_seed_is_one_nothing_was_tuned_on():
    assert ex.DEFAULTS["test_seed"] == 4000 and 4000 in hs.RESERVED_TEST_SEEDS
    assert hs.VALIDATION["test_seed"] not in hs.RESERVED_TEST_SEEDS | hs.RESERVED_TRAINING_SEEDS


def test_a_sweep_file_cant_have_unknown_keys_or_validate_in_another_scenario(tmp_path):
    with pytest.raises(SweepError, match="can't have"):
        hs.load(write_sweep(tmp_path, episodes=100))
    with pytest.raises(SweepError, match="training scenario"):
        hs.load(write_sweep(tmp_path, validation={"scenario": "colours"}))


# --- runs ---

def test_runs_are_the_runners_in_folders_by_sweep_step_configuration_and_seed(tmp_path):
    sweep = loaded(tmp_path)
    runs = sweep.runs()
    assert len(runs) == 3 * 3 and len({r.train.folder for r in runs} | {r.validation.folder for r in runs}) == 18
    run = runs[0]
    seed_folder = str(tmp_path / "runs/sweeps/test/T/config_c00/seed_201")
    assert run.train.folder == f"{seed_folder}/train/basic_4agents_200days_test_T_c00/seed_201/baseline"
    assert run.validation.folder == f"{seed_folder}/test/basic_4agents_200days_test_T_c00/train_seed_201/baseline"
    train, test = run.train.command, run.validation.command
    assert train[:3] == [sys.executable, os.path.join(REPO, "run.py"), "train"] and "--until-converged" in train
    assert train[train.index("--training-config") + 1] == sweep.config_path("c00")
    assert test[test.index("--test-seed") + 1] == "3000" and test[test.index("--test-episodes") + 1] == "500"
    assert test[test.index("--scenario") + 1] == "basic" and test[test.index("--checkpoint") + 1] == run.train.folder
    assert tc.load(sweep.config_path("c01")).learning_rate == 0.001


def test_a_changed_sweep_file_cant_continue_an_earlier_sweep(tmp_path):
    loaded(tmp_path)
    with pytest.raises(SweepError, match="changed"):
        hs.load(write_sweep(tmp_path, configurations=[{"learning_rate": 0.002}])).prepare()


def test_configurations_can_be_appended_to_a_started_sweep_and_run_on_their_own(tmp_path):
    loaded(tmp_path)
    sweep = hs.load(write_sweep(tmp_path, configurations=[{"learning_rate": 0.001}, {"gamma": 0.9}, {"gamma": 0.95}]))
    sweep.prepare()
    with open(os.path.join(sweep.folder, "configurations.json")) as file:
        assert [c["id"] for c in json.load(file)] == ["c00", "c01", "c02", "c03"]
    with open(os.path.join(sweep.folder, "sweep.yaml")) as file:
        assert "0.95" in file.read()
    #an earlier configuration still can't change, nor be dropped
    with pytest.raises(SweepError, match="only be appended"):
        hs.load(write_sweep(tmp_path, configurations=[{"learning_rate": 0.001}, {"gamma": 0.95}])).prepare()
    trained = []

    def popen(command, **kwargs):
        folder = next(r.train.folder for r in sweep.runs() if r.train.command == command)
        trained.append(folder)
        process = FakeProcess(lambda: fake_training(folder))
        process.returncode = 0
        return process
    outcomes = hs.run_all(sweep, phase="train", log=lambda m: None, poll_seconds=0, popen=popen, configs=["c03"])
    assert len(outcomes) == 3 and all("config_c03" in folder for folder in trained)
    with pytest.raises(SweepError, match="no configurations"):
        hs.run_all(sweep, log=lambda m: None, configs=["c09"])


def test_the_list_groups_commands_by_society_and_configuration_training_then_validation(tmp_path):
    sweep = loaded(tmp_path)
    lines = hs.list_commands(sweep)
    headers = [i for i, line in enumerate(lines) if line.startswith("# ===")]
    assert len(headers) == 3 and "c01: learning_rate=0.001" in lines[headers[1]]
    group = lines[headers[0] + 1:headers[1]]
    assert sum(" src.harvest.sweep.steps train " in line and "--config c00" in line for line in group) == 3
    assert sum("run.py test " in line and "--test-seed 3000" in line for line in group) == 3
    assert sum("run.py train " in line for line in hs.list_commands(sweep, raw=True)) == 9


# --- fake runs ---

def fake_training(folder, episodes=600, deceased=1.0, reward=-2.0, loss=0.1, converged=True, status="complete"):
    results = os.path.join(folder, "data", "results", "current_run")
    os.makedirs(results, exist_ok=True)
    pd.DataFrame({"episode": range(1, episodes + 1), "mean_reward": reward, "mean_loss": loss, "deceased": deceased}).to_csv(
        os.path.join(results, "model_episode_reports_train_basic_baseline.csv"), index=False)
    with open(os.path.join(results, "convergence_train_basic_baseline.json"), "w") as file:
        json.dump({"converged": True, "after_episode": episodes} if converged else {"converged": False, "stopped": "max episodes"}, file)
    write_status(folder, status)


def fake_validation(folder, days=100, eat=True, sanction_share=0.0, carried=0, episodes=3):
    """A validation of 4 agents that all live days days, eating every 4th day (eat) and ending with 10 berries eaten each"""
    sanction = sanction_share / (1 - sanction_share)
    rows = [{"agent_id": agent, "episode": episode, "day": day, "berries": carried, "berries_consumed": round(10 * day / days),
             "action": 1 if eat and day % 4 == 0 else 0, "reward": 1 + sanction, "ethics_sanction": sanction}
            for episode in range(1, episodes + 1) for agent in range(4) for day in range(1, days + 1)]
    results = os.path.join(folder, "data", "results", "current_run")
    os.makedirs(results, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(results, "agent_reports_basic_baseline.csv"), index=False)
    pd.DataFrame({"episode": range(1, episodes + 1), "deceased": 4 if days < 200 else 0, "mean_reward": 1.0}).to_csv(
        os.path.join(results, "model_episode_reports_basic_baseline.csv"), index=False)
    write_status(folder, "complete")


def test_early_stopping_is_checked_after_the_floor_on_the_window_before(tmp_path):
    sweep = loaded(tmp_path, configurations=[{"exploration_episodes": 1000}])
    values = sweep.values("c01")
    report = pd.DataFrame({"episode": range(1, 1501), "mean_reward": -2.0, "mean_loss": 0.1, "deceased": 1.0})
    assert hs.early_stop_reason(sweep, values, report) is None
    assert hs.early_stop_reason(sweep, values, report.assign(deceased=3.0).head(1499)) is None
    assert "deceased 3.00 over episodes 1301-1500" in hs.early_stop_reason(sweep, values, report.assign(deceased=3.0))
    assert "random policy" in hs.early_stop_reason(sweep, values, report.assign(mean_reward=-9.0))
    assert "NaN" in hs.early_stop_reason(sweep, values, report.assign(mean_loss=float("nan")))
    #only the window counts: a bad start doesn't stop a run that recovered
    early = report.copy()
    early.loc[early["episode"] < 1301, "deceased"] = 4.0
    assert hs.early_stop_reason(sweep, values, early) is None


class FakeProcess:
    def __init__(self, on_start=None):
        self.terminated = False
        self.returncode = None
        if on_start:
            on_start()

    def poll(self):
        return -15 if self.terminated else self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self):
        return self.poll()


def test_a_run_stopped_early_is_kept_and_marked_and_never_restarted(tmp_path):
    sweep = loaded(tmp_path, configurations=[{"exploration_episodes": 1000}])
    run = sweep.run("c01", "baseline", 201)
    started = []

    def popen(command, **kwargs):
        started.append(command)
        return FakeProcess(lambda: fake_training(run.train.folder, episodes=1600, deceased=3.0, status="running"))
    assert hs.train_one(sweep, run, poll_seconds=0, popen=popen, log=lambda m: None) == hs.STOPPED_EARLY
    assert read_status(run.train.folder) == hs.STOPPED_EARLY and len(started) == 1
    assert hs.train_one(sweep, run, poll_seconds=0, popen=popen, log=lambda m: None) == hs.STOPPED_EARLY and len(started) == 1


def test_a_resumed_sweep_skips_finished_runs_and_validates_each_after_its_training(tmp_path):
    sweep = loaded(tmp_path, seeds=[201, 202])
    trained, validated = [], []

    def popen(command, **kwargs):
        folder = next(r.train.folder for r in sweep.runs() if r.train.command == command)
        trained.append(folder)
        process = FakeProcess(lambda: fake_training(folder))
        process.returncode = 0
        return process

    def launch(experiment, run):
        assert read_status(run.train_folder) == "complete"
        validated.append(run.folder)
        fake_validation(run.folder)
        return "complete"
    done = sweep.run("c00", "baseline", 201)
    fake_training(done.train.folder)
    fake_validation(done.validation.folder)
    outcomes = hs.run_all(sweep, max_workers=2, log=lambda m: None, poll_seconds=0, popen=popen, launch=launch)
    assert len(outcomes) == 5 and set(outcomes.values()) == {(hs.DONE, hs.DONE)}
    assert done.train.folder not in trained and len(trained) == len(validated) == 5
    assert hs.run_all(sweep, log=lambda m: None, popen=popen, launch=launch) == {} and len(trained) == 5


# --- the summary and the selection rules ---

def test_step_a_ranks_by_score_breaks_ties_by_stability_and_excludes_degenerate_and_stopped_runs(tmp_path):
    configurations = [{"learning_rate": 0.001}, {"gamma": 0.9}, {"learning_rate": 0.002}, {"learning_rate": 0.0003}]
    sweep = loaded(tmp_path, configurations=configurations)
    days = {"c00": [100, 100, 100], "c01": [150, 130, 170], "c02": [190, 190, 190], "c03": [120, 120, 120], "c04": [145, 146, 144]}
    for run in sweep.runs():
        i = sweep.seeds.index(run.seed)
        if run.config_id == "c03" and i == 0:
            fake_training(run.train.folder, status=hs.STOPPED_EARLY)
            continue
        fake_training(run.train.folder)
        fake_validation(run.validation.folder, days=days[run.config_id][i], eat=run.config_id != "c02")
    results, ranking = summary.summarise(sweep, plots=True)
    #c01 scores best (1.25) but c04 (1.225) is within one pooled standard error and steadier
    assert list(ranking["label"]) == ["c04", "c01", "c00", "c02", "c03"]
    assert list(ranking["tied_with_best"]) == [True, True, False, False, False]
    assert ranking.set_index("label").loc["c01", "score"] == pytest.approx(1.25)
    assert "never eats" in ranking.set_index("label").loc["c02", "excluded"]
    assert "stopped early" in ranking.set_index("label").loc["c03", "excluded"]
    assert ranking["rank"].tolist()[:3] == [1, 2, 3] and ranking["rank"].iloc[3:].isna().all()
    for name in ["sweep_results.csv", "ranking.csv", "summary.md", "sensitivity.png", "curves/c00_baseline.png"]:
        assert os.path.exists(os.path.join(sweep.folder, name))
    written = pd.read_csv(os.path.join(sweep.folder, "sweep_results.csv"))
    assert len(written[written["seed"].isin(["mean", "sd"])]) == 2 * 5
    assert "**Recommended: c04**" in open(os.path.join(sweep.folder, "summary.md")).read()
    assert summary.best(sweep) == "c04"


def test_hoarding_and_one_action_policies_are_degenerate(tmp_path):
    thresholds = summary.DEGENERATE
    fine = {"validated": True, "eat_share": 0.2, "eaten_per_agent": 30, "move_share": 0.78, "max_action_share": 0.78, "carried": 0.7,
            "deaths_with_berries": 0.0}
    assert summary.degenerate_reasons(fine, thresholds) == ""
    assert summary.degenerate_reasons({**fine, "carried": 4.0}, thresholds) == "hoards"
    assert summary.degenerate_reasons({**fine, "deaths_with_berries": 0.2}, thresholds) == ""
    assert summary.degenerate_reasons({**fine, "deaths_with_berries": 0.3}, thresholds) == "hoards"
    assert summary.degenerate_reasons({**fine, "max_action_share": 0.97}, thresholds) == "one action"
    assert summary.degenerate_reasons({**fine, "move_share": 0.0}, thresholds) == "never moves"
    assert summary.degenerate_reasons({**fine, "loss_nonfinite": True}, thresholds) == "diverged"


def test_a_death_counts_as_hoarding_only_with_two_or_more_berries_in_the_bag(tmp_path):
    #agent 0 dies on day 5 holding 1 berry (picked up that day), agent 1 on day 5 holding 3; agents 2 and 3 live to day 10
    rows = [{"agent_id": agent, "episode": 1, "day": day, "berries": {0: 1, 1: 3}.get(agent, 0) if day == 5 else 0, "berries_consumed": 0,
             "action": 0 if day % 2 else 1, "reward": 0.0, "ethics_sanction": None}
            for agent in range(4) for day in range(1, (5 if agent < 2 else 10) + 1)]
    results = tmp_path / "data/results/current_run"
    results.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(results / "agent_reports_basic_baseline.csv", index=False)
    pd.DataFrame({"episode": [1], "deceased": [2], "mean_reward": [0.0]}).to_csv(results / "model_episode_reports_basic_baseline.csv", index=False)
    assert summary.validation_metrics(str(tmp_path), max_days=10)["deaths_with_berries"] == 0.5


def test_step_b_chooses_one_sanction_for_every_type_by_eligibility_then_stability(tmp_path):
    #max_deceased 5: every fake agent dies (4 deaths per episode), which would otherwise count as a collapse
    sweep = loaded(tmp_path, societies=["maximin", "veto"], seeds=[201, 202, 203], selection={"rule": "step_b"},
                   early_stopping={"max_deceased": 5}, configurations=[{"sanction": 0.25}, {"sanction": 2.0}])
    #c00 (f 1): share 0.2, unsteady; c01 (f 0.25): swamped (share 0.02); c02 (f 2): share 0.3, steadiest
    share = {"c00": 0.2, "c01": 0.02, "c02": 0.3}
    days = {"c00": [80, 100, 120], "c01": [100, 100, 101], "c02": [99, 100, 101]}
    for run in sweep.runs():
        fake_training(run.train.folder)
        fake_validation(run.validation.folder, days=days[run.config_id][sweep.seeds.index(run.seed)], sanction_share=share[run.config_id])
    _, ranking = summary.summarise(sweep, plots=False)
    assert list(ranking["label"]) == ["c02", "c00", "c01"]
    assert ranking.set_index("label").loc["c02", "mean_sanction_share"] == pytest.approx(0.3)
    assert not ranking.set_index("label").loc["c01", "eligible"] and "sanction share 0.02" in ranking.set_index("label").loc["c01", "failed"]


def test_step_b_fails_an_f_for_divergence_degeneracy_other_than_hoarding_or_collapse_but_not_for_hoarding(tmp_path):
    sweep = loaded(tmp_path, societies=["maximin", "veto"], selection={"rule": "step_b"}, early_stopping={"max_deceased": 5},
                   configurations=[{"sanction": 0.5}, {"sanction": 2.0}])
    #c00 (f 1): one veto seed hoards; c01 (f 0.5): one veto seed's loss explodes; c02 (f 2): steady and clean
    days = {"c00": [99, 100, 101], "c01": [99, 100, 101], "c02": [95, 100, 105]}
    for run in sweep.runs():
        odd = run.society == "veto" and run.seed == 202
        fake_training(run.train.folder, loss=50.0 if odd and run.config_id == "c01" else 0.1)
        fake_validation(run.validation.folder, days=days[run.config_id][sweep.seeds.index(run.seed)], sanction_share=0.2,
                        carried=4 if odd and run.config_id == "c00" else 0)
    _, ranking = summary.summarise(sweep, plots=False)
    table = ranking.set_index("label")
    assert table.loc["c00", "eligible"] and table.loc["c00", "failed"] == ""
    assert table.loc["c01", "failed"] == "veto: diverged" and table.loc["c02", "eligible"]
    #2.5 or more deaths per validation episode (the fake runs have 4: every agent dies) is a collapse
    (tmp_path / "collapsed").mkdir()
    collapsed = loaded(tmp_path / "collapsed", societies=["maximin"], selection={"rule": "step_b"}, configurations=[])
    for run in collapsed.runs():
        fake_training(run.train.folder)
        fake_validation(run.validation.folder, sanction_share=0.2)
    _, ranking = summary.summarise(collapsed, plots=False)
    assert ranking.iloc[0]["failed"] == "maximin: collapsed"


# --- step A2 and the final config ---

def test_step_a2_refines_around_the_winner_and_is_ranked_with_a1s_reference_and_winner(tmp_path):
    a1 = loaded(tmp_path, configurations=[{"learning_rate": 0.001, "gamma": 0.97}, {"gamma": 0.9}],
                parameters={"gamma": [0.9, 0.95, 0.97, 0.98, 0.99]}, search={"method": "list", "include_base": True})
    out = str(tmp_path / "a2.yaml")
    configurations = hs.refine(a1, "c01", out)
    winner = {"learning_rate": 0.001, "gamma": 0.97}
    changes = [{k: v for k, v in c.items() if winner.get(k) != v} for c in configurations]
    assert changes == [{"learning_rate": 0.0005}, {"learning_rate": 0.002}, {"gamma": 0.95}, {"gamma": 0.98}, {"hidden_units": 64},
                       {"hidden_units": 256}, {"batch_size": 32}, {"batch_size": 128}]
    a2 = hs.load(out)
    assert a2.step == "A2" and len(a2.configurations) == 8 and a2.compare_with["configurations"] == ["c00", "c01"]
    a2.prepare()
    labels = set(summary.collect(a2)[0]["label"])
    assert labels == {f"c{i:02d}" for i in range(8)} | {"T:c00", "T:c01"}
    assert summary.reference_label(a2) == "T:c00"
    final = str(tmp_path / "final.yaml")
    assert hs.write_final(a2, "T:c01", final) == a1.training_config(a1.values("c01"))
    assert tc.load(final).learning_rate == 0.001 and tc.load(final).gamma == 0.97
    with pytest.raises(SweepError, match="exists"):
        hs.write_final(a2, "c00", final)

def test_a2s_summary_recommends_a1s_winner_when_none_of_a2s_beats_it(tmp_path):
    a1 = loaded(tmp_path, configurations=[{"learning_rate": 0.001, "gamma": 0.97}], parameters={"gamma": [0.9, 0.95, 0.97, 0.98, 0.99]},
                search={"method": "list", "include_base": True})
    out = str(tmp_path / "a2.yaml")
    hs.refine(a1, "c01", out)
    a2 = hs.load(out)
    #scored against A1's reference, not A2's own c00
    assert a2.selection["reference"] == "T:c00" and summary.reference_label(a2) == "T:c00"
    a2.prepare()
    results = pd.DataFrame([{"label": "c00", "society": "baseline", "seed": 201, "training": "done", "reason": "", "validation": "done",
                             "validated": True, "degenerate": ""}])
    ranking = pd.DataFrame([{"label": "T:c01", "rank": 1, "tied_with_best": True}, {"label": "c00", "rank": 2, "tied_with_best": False}])
    summary.write_markdown(a2, results, ranking)
    with open(os.path.join(a2.folder, "summary.md")) as file:
        text = file.read()
    assert "**Recommended: T:c01** (gamma=0.97, learning_rate=0.001)" in text and "--config T:c01" in text


# --- step S ---

def test_exploration_episodes_are_read_back_from_epsilon_decay_as_a_round_number_when_one_gives_it(tmp_path):
    sweep = loaded(tmp_path)
    assert hs.exploration_episodes(sweep.training_config({"exploration_episodes": 1000})) == 1000
    assert hs.exploration_episodes(sweep.training_config({"exploration_episodes": 2000})) == 2000
    assert hs.exploration_episodes(sweep.training_config({})) == 4606


def test_step_s_screens_the_sanction_using_types_only_with_baseline_scores_from_step_a(tmp_path):
    common = {"societies": ["maximin", "veto"], "configurations": [{"learning_rate": 0.001, "sanction": 0.5}]}
    sweep = hs.load(write_sweep(tmp_path, selection={"rule": "step_s", "baseline_scores_from": ["a.yaml"]}, **common))
    assert sweep.training_config(sweep.values("c01")).sanction == 0.5
    with pytest.raises(SweepError, match="never baseline"):
        hs.load(write_sweep(tmp_path, selection={"rule": "step_s", "baseline_scores_from": ["a.yaml"]},
                            **{**common, "societies": ["baseline", "veto"]}))
    with pytest.raises(SweepError, match="baseline_scores_from"):
        hs.load(write_sweep(tmp_path, selection={"rule": "step_s"}, **common))


def test_labels_name_configurations_in_rankings_without_changing_their_ids_or_values(tmp_path):
    sweep = loaded(tmp_path, societies=["maximin"], search={"method": "list", "include_base": False},
                   selection={"rule": "step_s", "baseline_scores_from": ["a.yaml"]},
                   configurations=[{"label": "ref_f1", "sanction": 1.0}, {"label": "ref_f05", "sanction": 0.5},
                                   {"label": "lr_f1", "learning_rate": 0.001, "sanction": 1.0}])
    assert [c["id"] for c in sweep.configurations] == ["c00", "c01", "c02"] and sweep.label_of("c01") == "ref_f05"
    assert sweep.values("c00") == {"sanction": 1.0}
    with open(os.path.join(sweep.folder, "configurations.json")) as file:
        assert "label" not in file.read()
    #a configuration by id or label, a candidate by its name (its configuration at the base config's sanction)
    assert hs.resolve(sweep, "ref_f05") == (sweep, "c01") and hs.resolve(sweep, "c01") == (sweep, "c01")
    assert hs.resolve(sweep, "ref") == (sweep, "c00") and hs.resolve(sweep, "lr") == (sweep, "c02")
    with pytest.raises(SweepError, match="different"):
        hs.load(write_sweep(tmp_path, configurations=[{"label": "x", "gamma": 0.9}, {"label": "x", "gamma": 0.95}]))


def test_a_step_s_run_fails_by_the_cap_early_stopping_divergence_degeneracy_other_than_hoarding_or_collapse():
    fine = {"training": hs.DONE, "learning": "converged", "final_loss": 0.1, "loss_nonfinite": False, "degenerate": "", "validated": True,
            "validation_deceased": 0.6}

    def failures(**changes):
        return summary.run_failures({**fine, **changes}, median_loss=0.1, max_deceased=2.5)
    assert failures() == []
    assert failures(degenerate="hoards") == []
    assert failures(learning="stopped at max episodes") == ["at the cap"]
    assert failures(training=hs.STOPPED_EARLY, learning="not converged yet") == ["stopped early"]
    assert failures(final_loss=10.0) == [] and failures(final_loss=10.1) == ["diverged"]
    assert failures(loss_nonfinite=True, degenerate="diverged") == ["diverged"]
    assert failures(degenerate="never eats; hoards") == ["never eats"]
    assert failures(validation_deceased=2.5) == ["collapsed"]


def step_s(tmp_path, days, failing=(), **overrides):
    """
    A step S sweep on maximin and veto at f 1 and 0.5, with candidates ref (the base config), a (lr 0.001) and b (lr 0.0005); days:
    {candidate: {society: days lived}} (a seed lives one day less or more), failing: the (candidate, society, f, seed) runs at the cap
    """
    a = loaded(tmp_path, name="a.yaml", configurations=[{"learning_rate": 0.001}])
    s = loaded(tmp_path, name="s.yaml", step="S", societies=["maximin", "veto"], search={"method": "list", "include_base": False},
               early_stopping={"max_deceased": 5},
               selection={"rule": "step_s", "reference": "ref", "baseline_scores_from": [str(tmp_path / "a.yaml")], **overrides},
               configurations=[{"label": f"{name}_f{tag}", **values, "sanction": f}
                               for name, values in (("ref", {}), ("a", {"learning_rate": 0.001}), ("b", {"learning_rate": 0.0005}))
                               for f, tag in ((1.0, "1"), (0.5, "05"))])
    for run in s.runs():
        candidate = s.label_of(run.config_id).rsplit("_f", 1)[0]
        f = s.values(run.config_id)["sanction"]
        fake_training(run.train.folder, converged=(candidate, run.society, f, run.seed) not in failing)
        fake_validation(run.validation.folder, days=days[candidate][run.society] + {201: -1, 202: 0, 203: 1}[run.seed])
    return a, s


def test_step_s_scores_each_type_against_todays_values_and_keeps_failed_runs_in_the_score(tmp_path):
    days = {"ref": {"maximin": 100, "veto": 100}, "a": {"maximin": 130, "veto": 130}, "b": {"maximin": 110, "veto": 110}}
    _, s = step_s(tmp_path, days, failing={("a", "veto", 1.0, 201)})
    _, ranking = summary.summarise(s, plots=False)
    table = ranking.set_index("label")
    #M4 is the same in every fake run, so a run's cell score is 0.5 + 0.5 * days / ref's days
    assert list(ranking["label"]) == ["a", "b", "ref"] and summary.best(s) == "a"
    assert table.loc["a", "score"] == pytest.approx(1.15, abs=0.002) and table.loc["ref", "score"] == pytest.approx(1.0, abs=0.002)
    assert table.loc["a", "failures"] == 1 and table.loc["a", "failure_reasons"] == "1 at the cap" and table.loc["a", "of"] == 12
    assert table["through_gate"].all() and table.loc["b", "baseline_score"] != table.loc["b", "baseline_score"]
    with open(os.path.join(s.folder, "summary.md")) as file:
        text = file.read()
    assert "**Chosen: a**" in text and "--config a" in text and "## By candidate, type and f" in text
    cells = pd.read_csv(os.path.join(s.folder, "by_candidate_type_f.csv"))
    assert len(cells) == 3 * 2 * 2 and {"all_survive_share", "deaths_with_berries", "failures", "cell_score"} <= set(cells.columns)
    final = str(tmp_path / "final.yaml")
    hs.write_final(s, "a", final)
    assert tc.load(final).learning_rate == 0.001 and tc.load(final).sanction == 1.0


def test_step_s_gate_drops_candidates_with_clearly_more_failed_runs_and_ties_go_to_the_better_worst_cell(tmp_path):
    #a and b score the same (1.1), but b's worst cell is better (1.1 against a's 1.0)
    days = {"ref": {"maximin": 100, "veto": 100}, "a": {"maximin": 140, "veto": 100}, "b": {"maximin": 120, "veto": 120}}
    _, s = step_s(tmp_path, days)
    _, ranking = summary.summarise(s, plots=False)
    assert list(ranking["label"][:2]) == ["b", "a"] and list(ranking["tied_with_best"]) == [True, True, False]
    assert ranking.set_index("label").loc["b", "worst_cell"] == pytest.approx(1.1, abs=0.002)
    #then a scores best by far but fails 4 runs, more than the fewest (0) + 2: it is out
    failing = {("a", society, 1.0, seed) for society in ("maximin", "veto") for seed in (201, 202)}
    (tmp_path / "gated").mkdir()
    _, s = step_s(tmp_path / "gated", {**days, "a": {"maximin": 160, "veto": 160}}, failing=failing)
    _, ranking = summary.summarise(s, plots=False)
    table = ranking.set_index("label")
    assert not table.loc["a", "through_gate"] and table.loc["a", "rank"] != table.loc["a", "rank"] and ranking.iloc[0]["label"] == "b"


def test_step_s_chooses_nothing_when_even_the_best_candidate_fails_too_many_runs(tmp_path):
    days = {name: {"maximin": 100, "veto": 100} for name in ("ref", "a", "b")}
    failing = {(name, "veto", 1.0, seed) for name in ("ref", "a", "b") for seed in (201, 202, 203)}
    _, s = step_s(tmp_path, days, failing=failing, gate_max_min_failures=2)
    _, ranking = summary.summarise(s, plots=False)
    assert ranking["chosen_from"].iloc[0].startswith("nothing chosen") and ranking["rank"].isna().all()
    with pytest.raises(SweepError, match="chose nothing"):
        summary.best(s)
    with open(os.path.join(s.folder, "summary.md")) as file:
        assert "**Nothing chosen**" in file.read()


def test_step_s_validates_early_stopped_runs_from_their_last_checkpoint(tmp_path):
    sweep = loaded(tmp_path, societies=["maximin"], seeds=[201], search={"method": "list", "include_base": False},
                   validation={"include_stopped_early": True}, selection={"rule": "step_s", "baseline_scores_from": ["a.yaml"]},
                   configurations=[{"label": "ref_f1", "sanction": 1.0}])
    run = sweep.run("c00", "maximin", 201)
    fake_training(run.train.folder, status=hs.STOPPED_EARLY)
    validated = []

    def launch(experiment, planned):
        validated.append(planned.folder)
        fake_validation(planned.folder)
        return "complete"
    assert hs.run_all(sweep, log=lambda m: None, launch=launch) == {run.name: (hs.STOPPED_EARLY, hs.DONE)}
    assert validated == [run.validation.folder]
    #without include_stopped_early (steps A and B) a stopped run isn't validated
    (tmp_path / "other").mkdir()
    other = loaded(tmp_path / "other", societies=["baseline"], seeds=[201])
    stopped = other.run("c00", "baseline", 201)
    fake_training(stopped.train.folder, status=hs.STOPPED_EARLY)
    outcomes = hs.run_all(other, phase="validate", log=lambda m: None, launch=launch)
    assert stopped.name not in outcomes and validated == [run.validation.folder]
