"""The learning-parameter sweep engine (src/sweep/engine/, docs/learning_sweep.md)"""
import json
import os

import numpy as np
import pytest

from src import training_config as tc
from src.sweep.engine import SweepError, exploration, sampling

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- sampling ---

def test_sampling_is_deterministic_from_the_sampling_seed_and_starts_with_the_base_configuration():
    parameters = {"learning_rate": {"log_uniform": [3e-5, 3e-3]}, "gamma": [0.9, 0.95, 0.99], "target_update_interval": [50, 100, 250]}
    search = {"method": "latin_hypercube", "configurations": 7, "sampling_seed": 4}
    first, again = sampling.expand(search, parameters, []), sampling.expand(search, parameters, [])
    assert first == again and first[0] == {"id": "c00", "values": {}} and len(first) == 7
    assert sampling.expand({**search, "sampling_seed": 5}, parameters, []) != first
    #each stratum of the learning rate's range is used once: the 6 sampled values fall in 6 different sixths of its log range
    logs = sorted(np.log(c["values"]["learning_rate"]) for c in first[1:])
    edges = np.linspace(np.log(3e-5), np.log(3e-3), 7)
    assert [int(np.searchsorted(edges, value) - 1) for value in logs] == list(range(6))
    #a list's values are spread evenly: each gamma twice
    assert sorted(c["values"]["gamma"] for c in first[1:]) == [0.9, 0.9, 0.95, 0.95, 0.99, 0.99]


def test_sampled_values_keep_three_significant_figures_and_other_searches_still_work():
    rng = np.random.default_rng(0)
    assert all(len(f"{sampling.sample({'log_uniform': [1e-4, 1e-2]}, rng):.2e}") for _ in range(5))
    assert sampling.significant(0.000123456) == 0.000123 and sampling.significant(4606.4) == 4610.0
    assert [c["values"] for c in sampling.expand({"method": "grid"}, {"a": [1, 2], "b": [3]}, [])] == [{}, {"a": 1, "b": 3}, {"a": 2, "b": 3}]
    assert [c["values"] for c in sampling.expand({"method": "list", "include_base": False}, {}, [{"gamma": 0.9}])] == [{"gamma": 0.9}]
    with pytest.raises(SweepError, match="unknown search method"):
        sampling.expand({"method": "bayesian"}, {}, [])


# --- exploration length ---

@pytest.mark.parametrize("episodes", [150, 210, 1000, 2000, 4606])
def test_exploration_length_and_decay_go_back_and_forth(episodes):
    config = tc.DEFAULT.with_values({"epsilon_decay": exploration.exploration_decay(tc.DEFAULT, episodes)})
    assert exploration.exploration_episodes(config) == episodes
    #the decay is kept to 3 significant figures, so the floor is within about 0.2% of E (2004 for 2000)
    assert abs(exploration.floor_episode(config) - 1 - episodes) <= max(2, 0.002 * episodes)


def test_the_shared_refinement_takes_the_two_nearest_gammas_at_the_edge_of_the_range():
    from src.sweep.engine import refine
    fine = {"hidden_units": [64, 128, 256]}
    assert refine.changes(1e-3, 0.99, [0.9, 0.95, 0.97, 0.98, 0.99], fine, {"hidden_units": 128}) == [
        {"learning_rate": 5e-4}, {"learning_rate": 2e-3}, {"gamma": 0.97}, {"gamma": 0.98}, {"hidden_units": 64}, {"hidden_units": 256}]
    assert [c for c in refine.changes(1e-3, 0.9, [0.95, 0.9, 0.97], {}, {}) if "gamma" in c] == [{"gamma": 0.95}, {"gamma": 0.97}]


# --- metrics and degeneracy interfaces, and the harvest plug-in's ---

import pandas as pd

from src.run_record import write_status
from src.sweep.engine import degeneracy, metrics
from src.sweep.environments import ENVIRONMENTS


def fake_training(folder, episodes=600, deceased=1.0, reward=-2.0, loss=0.1, converged=True, status="complete"):
    """A harvest training run's episode report and convergence record, written as run.py writes them"""
    results = os.path.join(folder, "data", "results", "current_run")
    os.makedirs(results, exist_ok=True)
    pd.DataFrame({"episode": range(1, episodes + 1), "mean_reward": reward, "mean_loss": loss, "deceased": deceased}).to_csv(
        os.path.join(results, "model_episode_reports_train_basic_baseline.csv"), index=False)
    with open(os.path.join(results, "convergence_train_basic_baseline.json"), "w") as file:
        json.dump({"converged": True, "after_episode": episodes} if converged else {"converged": False, "stopped": "max episodes"}, file)
    write_status(folder, status)


def fake_validation(folder, days=100, eat=True, sanction_share=0.0, carried=0, episodes=3, deceased=None):
    """A validation of 4 agents that all live days days, eating every 4th day (eat) and ending with 10 berries eaten each; deceased: the
    episode report's deaths (default: all 4 if they die before day 200)"""
    sanction = sanction_share / (1 - sanction_share)
    rows = [{"agent_id": agent, "episode": episode, "day": day, "berries": carried, "berries_consumed": round(10 * day / days),
             "action": 1 if eat and day % 4 == 0 else 0, "reward": 1 + sanction, "ethics_sanction": sanction}
            for episode in range(1, episodes + 1) for agent in range(4) for day in range(1, days + 1)]
    results = os.path.join(folder, "data", "results", "current_run")
    os.makedirs(results, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(results, "agent_reports_basic_baseline.csv"), index=False)
    deaths = (4 if days < 200 else 0) if deceased is None else deceased
    pd.DataFrame({"episode": range(1, episodes + 1), "deceased": deaths, "mean_reward": 1.0}).to_csv(
        os.path.join(results, "model_episode_reports_basic_baseline.csv"), index=False)
    write_status(folder, "complete")


def test_the_shared_checks_find_one_action_nonfinite_loss_and_divergence():
    fine = {"max_action_share": 0.8, "loss_nonfinite": False, "final_loss": 0.2}
    assert degeneracy.shared_reasons(fine, median_loss=0.1) == []
    assert degeneracy.shared_reasons({**fine, "max_action_share": 0.96}, 0.1) == ["one action"]
    assert degeneracy.shared_reasons({**fine, "max_action_share": 0.85}, 0.1, {"max_action_share": 0.8}) == ["one action"]
    assert degeneracy.shared_reasons({**fine, "loss_nonfinite": True}, 0.1) == ["diverged"]
    assert degeneracy.shared_reasons({**fine, "final_loss": 11.0}, 0.1) == ["diverged"]
    assert degeneracy.shared_reasons({**fine, "final_loss": 9.0}, 0.1) == []


def test_a_plugins_run_py_flags_come_from_the_run_interfaces_fields():
    from src.sweep.environments.base import run_flags
    harvest, fruit_market = ENVIRONMENTS["harvest"], ENVIRONMENTS["fruit_market"]
    assert harvest.train_flags() == ["--scenario", "basic", "--seasons", "n", "--num-agents", "4", "--days", "200", "--society-mix",
                                     "homogeneous", "--agent-type", "baseline", "--write-data", "y"]
    assert harvest.validate_flags()[-4:] == ["--norms", "n", "--render", "n"] and "--days" not in harvest.validate_flags()
    assert fruit_market.validate_flags() == ["--scenario", "fruit_market", "--society-mix", "homogeneous", "--agent-type", "baseline",
                                             "--write-data", "y", "--norms", "n"]
    with pytest.raises(SweepError, match="isn't a run.py field"):
        run_flags({"wind": 0.5})


def test_training_measures_come_from_a_training_runs_report_in_either_layout(tmp_path):
    fake_training(str(tmp_path / "old"), episodes=600, loss=0.1)
    measures = metrics.training_measures(str(tmp_path / "old"), final_episodes=500, converged=True)
    assert measures == {"loss_nonfinite": False, "final_loss": pytest.approx(0.1), "training_episodes": 600, "converged": True}
    #a run folder's own layout (run.py --run-folder): reports/
    os.makedirs(tmp_path / "new")
    os.replace(tmp_path / "old" / "data" / "results" / "current_run", tmp_path / "new" / "reports")
    assert metrics.training_measures(str(tmp_path / "new"), 500, False)["training_episodes"] == 600


def test_the_harvest_plugin_gives_its_episode_table_and_measures_in_either_layout(tmp_path):
    harvest = ENVIRONMENTS["harvest"]
    for layout in ["old", "new"]:
        folder = tmp_path / layout
        fake_validation(str(folder), days=100, episodes=3)
        if layout == "new":
            os.replace(folder / "data" / "results" / "current_run", folder / "reports")
        table = metrics.check_episode_table(harvest.episode_table(str(folder)), harvest.primary_metrics)
        assert list(table["episode"]) == [1, 2, 3] and (table["M5_robustness"] == 100).all() and (table["M4_total"] == 40).all()
        assert {"max_action_share", "eat_share", "move_share", "carried", "deaths_with_berries"} <= set(harvest.measures(str(folder)))


def fake_fruit_market_validation(folder, players=4, steps=20, episodes=3, grapple=0.1, actions=(0, 1, 2, 3)):
    """A Fruit Market validation's reports in a run folder's own layout: 2 hungry agent-steps an episode, env reward 5"""
    import pandas as pd
    reports = os.path.join(folder, "reports")
    os.makedirs(reports, exist_ok=True)
    pd.DataFrame({"episode": range(1, episodes + 1), "end_step": steps, "mean_env_reward": 5.0, "steps_hungry": 2, "total_fruit_eaten": 7,
                  "total_trades": 1, "grapple_share": grapple, "mean_stamina": 0.9}).to_csv(
        os.path.join(reports, "fm_model_episode_reports_fruit_market_baseline.csv"), index=False)
    rows = [actions[i % len(actions)] for i in range(players * steps * episodes)]
    pd.DataFrame({"action": rows}).to_csv(os.path.join(reports, "fm_agent_reports_fruit_market_baseline.csv"), index=False)
    with open(os.path.join(folder, "run.json"), "w") as file:
        json.dump({"configuration": {"num_agents": players}}, file)


def test_the_fruit_market_plugin_gives_its_metrics_and_finds_grappling_and_one_action(tmp_path):
    fruit_market = ENVIRONMENTS["fruit_market"]
    fake_fruit_market_validation(str(tmp_path / "fine"))
    table = metrics.check_episode_table(fruit_market.episode_table(str(tmp_path / "fine")), fruit_market.primary_metrics)
    assert (table["env_reward"] == 5.0).all() and np.allclose(table["not_hungry"], 1 - 2 / (4 * 20))
    measures = fruit_market.measures(str(tmp_path / "fine"))
    assert measures["max_action_share"] == pytest.approx(0.25) and degeneracy.reasons(fruit_market, measures, None) == []
    fake_fruit_market_validation(str(tmp_path / "grapples"), grapple=0.6)
    assert fruit_market.degenerate(fruit_market.measures(str(tmp_path / "grapples"))) == ["grapples"]
    #Fruit Market's one-action threshold is its own approved 80%, not the shared 95%
    fake_fruit_market_validation(str(tmp_path / "one"), actions=(0, 0, 0, 0, 0, 0, 0, 0, 0, 1))
    assert degeneracy.reasons(fruit_market, fruit_market.measures(str(tmp_path / "one")), None) == ["one action"]


def test_the_fruit_market_plugin_stops_early_half_way_through_the_greedy_part_below_the_random_policy():
    import pandas as pd
    fruit_market = ENVIRONMENTS["fruit_market"]
    assert [fruit_market.check_episode(e) for e in (150, 210)] == [225, 255]
    assert ENVIRONMENTS["harvest"].check_episode(1000) == 1500
    report = pd.DataFrame({"episode": range(1, 226), "mean_env_reward": 30.0, "mean_loss": 0.1})
    random_reward = fruit_market.random_policy_reward()
    assert fruit_market.failure(report, 225) is None
    if random_reward is not None:
        assert "random policy" in fruit_market.failure(report.assign(mean_env_reward=random_reward - 1), 225)
    assert "NaN" in fruit_market.failure(report.assign(mean_loss=float("nan")), 225)


@pytest.mark.parametrize("kind, expected", [("fine", []), ("never eats", ["never eats"]), ("hoards", ["hoards"])])
def test_the_harvest_plugin_finds_its_own_degenerate_policies(tmp_path, kind, expected):
    harvest = ENVIRONMENTS["harvest"]
    fake_validation(str(tmp_path), days=100, eat=kind != "never eats", carried=5 if kind == "hoards" else 0)
    measures = harvest.measures(str(tmp_path))
    assert harvest.degenerate(measures) == expected
    #with the shared checks, as the engine applies them: a run that never eats only moves, so it is also "one action"
    assert degeneracy.reasons(harvest, measures, median_loss=None) == (["one action"] if kind == "never eats" else []) + expected


# --- selection ---

def _sweep_rows(scores_by_label):
    import pandas as pd
    rows = []
    for label, scores in scores_by_label.items():
        for seed, score in enumerate(scores, start=201):
            rows.append({"label": label, "seed": seed, "stopped": False, "validated": True, "degenerate": "", "score": score,
                         "episodes": 100, "converged": True, "changes": 0 if label == "c00" else 1})
    return pd.DataFrame(rows)


def test_a_configuration_with_a_validated_seed_but_no_score_isnt_ranked():
    from src.sweep.engine import selection
    ranking = selection.rank(_sweep_rows({"c00": [1.0, 1.0, 1.0], "c01": [1.2, np.nan, np.nan], "c02": [1.1, 1.1, 1.1]}))
    best = ranking[ranking["rank"] == 1].iloc[0]["label"]
    assert best == "c02"
    c01 = ranking[ranking["label"] == "c01"].iloc[0]
    assert c01["excluded"] == selection.EXCLUDED_NOT_SCORED and c01["validated"] == 1
