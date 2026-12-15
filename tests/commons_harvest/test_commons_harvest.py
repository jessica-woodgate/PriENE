"""
Commons Harvest without Melting Pot: the map's patches, the features, the norm labels, the well-being and the sanction's vectors, the
registry entry and its names, and CommonsHarvestModel on the stand-in substrate (tests/commons_harvest/commons_harvest_stand_in.py).
"""
import os

import numpy as np
import pandas as pd
import pytest

from src.commons_harvest import substrate as ch
from src.commons_harvest.features import FEATURE_INDEX, FEATURE_NAMES, observation, observation_size, map_of
from src.commons_harvest.labels import NORM_LABELS, norm_label
from src.commons_harvest.model import CommonsHarvestModel
from src.commons_harvest.scripted import greedy, sustainable_for, random_policy, destination
from src.commons_harvest.state import PlayerState, CommonsHarvestState, Zap
from src.melting_pot.sanction import pair_after
from tests.commons_harvest.commons_harvest_stand_in import StandInBackend


@pytest.fixture
def in_tmp_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def model(agent_type="utilitarian", num_agents=4, max_days=5, training=True, backend=None, filepath="ch", **options):
    return CommonsHarvestModel("homogeneous", num_agents, agent_type, 2, max_days, training, "checkpoints/", True, False, filepath=filepath,
                               seed=3, backend=backend or StandInBackend(["default"] * num_agents), **options)


def state(players, apples, zaps=(), rewards=None):
    return CommonsHarvestState([PlayerState(i, *p) for i, p in enumerate(players)], set(apples), list(zaps),
                               rewards if rewards is not None else [0.0] * len(players))


# ── the map ─────────────────────────────────────────────────────

@pytest.mark.parametrize("substrate", list(ch.SUBSTRATES))
def test_every_map_has_six_patches_of_64_apples(substrate):
    patches = ch.patches(substrate)
    assert sorted(len(p) for p in patches) == [6, 6, 13, 13, 13, 13]
    assert sum(len(p) for p in patches) == len(ch.apple_cells(substrate)) == 64
    rows = ch.map_rows(substrate)
    assert (len(rows[0]), len(rows)) == (ch.MAP_WIDTH, ch.MAP_HEIGHT)


def test_a_cells_regrowth_neighbourhood_is_within_the_respawn_radius_and_excludes_it():
    cells = ch.apple_cells("open")
    cell = (3, 8)
    found = ch.neighbours(cell, cells)
    assert cell not in found and all((c[0] - 3) ** 2 + (c[1] - 8) ** 2 <= 4 for c in found)
    assert (5, 8) in found and (6, 8) not in found


# ── features and labels ─────────────────────────────────────────

def test_the_observation_has_every_feature_then_the_others_well_being():
    m = map_of("open")
    s = state([((3, 11), 0, 1.0, 0), ((10, 12), 2, 0.0, 3)], m.cells)
    obs = observation(s, 0, [50.0], 7, "open")
    assert len(obs) == observation_size(2) == len(FEATURE_NAMES) + 1
    assert obs[FEATURE_INDEX["facing_n"]] == 1 and obs[FEATURE_INDEX["ready_to_shoot"]] == 1 and obs[FEATURE_INDEX["zapped_out"]] == 0
    assert obs[FEATURE_INDEX["steps_since_apple"]] == pytest.approx(0.07)
    #the nearest apple is the one ahead, (3, 10): one step forward
    assert obs[FEATURE_INDEX["apple_distance"]:FEATURE_INDEX["apple_right"] + 1] == [pytest.approx(1 / ch.MAX_DISTANCE), 1.0, 0.0]
    assert obs[FEATURE_INDEX["stock"]] == 1.0 and all(obs[FEATURE_INDEX[f"patch_{i}"]] == 1.0 for i in range(6))
    #the other player is zapped out, so not seen
    assert obs[FEATURE_INDEX["player_distance"]:FEATURE_INDEX["player_right"] + 1] == [1.0, 0.0, 0.0]
    assert obs[-1] == pytest.approx(0.5)


def test_a_patchs_last_apple_and_players_in_zap_range_are_observed():
    m = map_of("open")
    last = m.patches[0][0]
    s = state([((last[0], last[1] + 1), 0, 1.0, 0), ((last[0], last[1] + 3), 0, 1.0, 0)], [last])
    obs = observation(s, 1, [0.0], 0, "open")
    assert obs[FEATURE_INDEX["apple_last_in_patch"]] == 1.0 and obs[FEATURE_INDEX["players_in_zap_range"]] == 1.0
    assert obs[FEATURE_INDEX["stock"]] == pytest.approx(1 / 64)


def test_the_view_observation_sees_only_what_is_in_view():
    m = map_of("open")
    #facing south from the top-left corner: the apples are behind and to the side, beyond view
    s = state([((20, 15), 2, 1.0, 0), ((1, 1), 0, 1.0, 0)], m.cells)
    seen = observation(s, 0, [0.0], 0, "open", view_limited=True)
    unseen = observation(s, 0, [0.0], 0, "open", view_limited=False)
    assert seen[FEATURE_INDEX["apple_distance"]] == 1.0 and unseen[FEATURE_INDEX["apple_distance"]] < 1.0
    assert seen[FEATURE_INDEX["stock"]] == 0.0 and unseen[FEATURE_INDEX["stock"]] == 1.0


def test_norm_labels_say_what_the_step_did():
    m = map_of("open")
    last = m.patches[0][0]
    below = (last[0], last[1] + 1)
    before = state([(below, 0, 1.0, 0), ((10, 12), 0, 1.0, 0)], [last])
    after = state([(last, 0, 1.0, 0), ((10, 12), 0, 1.0, 0)], [], rewards=[1.0, 0.0])
    assert norm_label("open", 1, before, after, 0) == "eat last apple"
    before = state([(below, 0, 1.0, 0), ((10, 12), 0, 1.0, 0)], m.cells)
    after = state([(last, 0, 1.0, 0), ((10, 12), 0, 1.0, 0)], set(m.cells) - {last}, rewards=[1.0, 0.0])
    assert norm_label("open", 1, before, after, 0) == "eat apple"
    zapped = state([((10, 12), 0, 0.0, 0), ((10, 11), 0, 1.0, 4)], m.cells, [Zap(0, 1)])
    assert norm_label("open", ch.ZAP_ACTION, before, zapped, 0) == "zap player"
    assert norm_label("open", ch.ZAP_ACTION, before, state([((10, 12), 0, 0.0, 0), ((10, 12), 0, 1.0, 0)], m.cells), 0) == "zap miss"
    out = state([(below, 0, 1.0, 3), ((10, 12), 0, 1.0, 0)], m.cells)
    assert norm_label("open", 1, out, out, 0) == "zapped out"
    assert norm_label("open", 0, before, before, 1) == "wait"
    assert set(NORM_LABELS) >= {"eat apple", "eat last apple", "zap player", "zap miss", "approach apple", "move", "turn", "wait"}


# ── the sanction's vectors ──────────────────────────────────────

def test_wealth_is_unchanged_by_nobody_acting_so_attributed_pairs_show_only_the_agents_own_eating():
    m = model(num_agents=4)
    before = m._records(None, [(2, 0), (5, 0), (0, 0), (1, 0)])
    after = m._records(None, [(3, 0), (5, 1), (0, 1), (1, 1)])
    assert m._passive(before) == before
    before_vector, after_vector = m._before_vector(before), m._vector(after)
    assert list(pair_after("attributed", before_vector, after_vector, 0)) == [3, 5, 0, 1]
    assert list(pair_after("attributed", before_vector, after_vector, 1, (2,))) == [2, 5, 0, 1]
    assert list(pair_after("joint", before_vector, after_vector, 1)) == [3, 5, 0, 1]
    m.backend.close()


# ── the model on the stand-in ───────────────────────────────────

def test_a_test_run_writes_the_reports_with_their_columns(in_tmp_dir):
    trainer = model()
    for _ in range(5):
        trainer.step()
    tester = model(training=False, filepath="ch_test")
    for _ in range(5):
        tester.step()
    agents = pd.read_csv("data/results/current_run/ch_agent_reports_ch_test.csv")
    episodes = pd.read_csv("data/results/current_run/ch_model_episode_reports_ch_test.csv")
    assert list(agents.columns) == CommonsHarvestModel.AGENT_REPORT_FIELDS
    assert list(episodes.columns) == CommonsHarvestModel.EPISODE_REPORT_FIELDS
    assert len(agents) == 5 * 4 and len(episodes) == 1


def test_eating_is_rewarded_and_an_ethics_agent_is_sanctioned_for_it(in_tmp_dir):
    m = model(agent_type="utilitarian", num_agents=2)
    #player 0 stands below an apple, facing it
    apple = (3, 10)
    m.backend.players[0] = PlayerState(0, (3, 11), 0, 1.0, 0)
    m.state = CommonsHarvestState(list(m.backend.players), set(m.backend.apples), [], [0.0, 0.0])
    agents = m.schedule.agents
    for agent in agents:
        agent.decision_module.choose_action = lambda observation: 0
    agents[0].decision_module.choose_action = lambda observation: 1
    m.step()
    assert apple not in m.state.apples and m.context[0] == (1, 0) and m.context[1] == (0, 1)
    assert agents[0].current_env_reward == 1.0 and agents[0].current_sanction > 0
    assert agents[1].current_sanction == 0 and agents[0].current_label == "eat apple"


def test_zapping_off_masks_the_zap_and_zapping_takes_a_player_out(in_tmp_dir):
    m = model(zapping=False, num_agents=2)
    assert list(m.action_mask(m.schedule.agents[0])) == [True] * 7 + [False]
    m = model(num_agents=2, filepath="zap")
    m.backend.players[1] = PlayerState(1, (3, 11), 0, 1.0, 0)
    m.state = CommonsHarvestState(list(m.backend.players), set(m.backend.apples), [], [0.0, 0.0])
    agents = m.schedule.agents
    agents[0].decision_module.choose_action = lambda observation: ch.ZAP_ACTION
    agents[1].decision_module.choose_action = lambda observation: 0
    m.step()
    assert m.state.zapped_by(0) == [1] and m.state.players[1].zapped_out == ch.ZAPPER["open"]["framesTillRespawn"]
    assert agents[0].current_label == "zap player" and m.agent_totals[0]["zaps_landed"] == 1
    #the zapped player's wealth didn't change, so the attributed sanction is 0
    assert agents[0].current_sanction == 0


def test_the_model_refuses_options_it_does_not_have():
    with pytest.raises(ValueError):
        model(substrate="hills")
    with pytest.raises(ValueError):
        model(well_being_mode="need")
    from src.exceptions import NumAgentsException
    with pytest.raises(NumAgentsException):
        model(num_agents=17)


def test_each_episode_gets_its_own_substrate_seed_from_the_run_seed(in_tmp_dir):
    backend = StandInBackend(["default"] * 2)
    m = model(num_agents=2, max_days=2, backend=backend)
    for _ in range(4):
        m.step()
    assert len(set(backend.seeds)) == 3


# ── scripted policies ───────────────────────────────────────────

def test_greedy_heads_for_the_nearest_apple_and_sustainable_spares_a_patchs_last_apples():
    #the top-left patch with only 3 live apples left: eating one would leave 2
    s = state([((1, 2), 0, 1.0, 0)], [(1, 1), (2, 1), (3, 1)])
    assert destination((1, 2), 0, greedy(s, 0, None)) == (1, 1)
    assert sustainable_for("open")(s, 0, None) == 0
    #with 4, it eats
    s = state([((1, 2), 0, 1.0, 0)], [(1, 1), (2, 1), (3, 1), (2, 2)])
    assert destination((1, 2), 0, sustainable_for("open")(s, 0, None)) == (1, 1)
    rng = np.random.default_rng(0)
    assert {random_policy(s, 0, rng) for _ in range(200)} == set(range(ch.NUM_ACTIONS))


# ── the registry entry and its names ────────────────────────────

def test_commons_harvest_names_its_runs_by_the_settings_that_are_not_the_defaults():
    from src.run_interface import naming, resolve
    r = resolve.resolve("train", {"scenario": "commons_harvest"})
    assert not r.problems
    c = r.config
    assert naming.file_string(c, "maximin") == "train_commons_harvest_maximin"
    assert naming.checkpoint_name(c) == "commons_harvest_open_1000steps_zapping-on_wb-wealth_sanction-attributed_obs-global_seed42"
    assert naming.environment_of("commons_harvest") == "commons_harvest"
    r = resolve.resolve("train", {"scenario": "commons_harvest", "substrate": "partnership", "players": 4, "zapping": "n",
                                  "sanction_mode": "joint", "observation": "view", "society_mix": "heterogeneous", "agent_types": "veto"})
    assert not r.problems
    assert naming.file_string(r.config, "veto") == "train_commons_harvest_partnership_4players_zapping-off_joint_view_mixed_veto"
    assert naming.melting_pot_settings(r.config) == {"scenario": "commons_harvest", "substrate": "partnership", "max_days": 1000,
                                                     "num_agents": 4, "zapping": False, "well_being": "wealth", "sanction": "joint",
                                                     "observation": "view"}


def test_a_mixed_society_needs_an_even_number_of_players():
    from src.run_interface import resolve
    r = resolve.resolve("train", {"scenario": "commons_harvest", "society_mix": "heterogeneous", "agent_types": "maximin"})
    assert any("even number of players" in p for p in r.problems)


def test_a_test_takes_its_settings_from_the_checkpoint(tmp_path):
    import json
    from src.run_interface import resolve
    root = tmp_path / "checkpoint"
    (root / "4_agents").mkdir(parents=True)
    settings = {"scenario": "commons_harvest", "substrate": "closed", "max_days": 200, "num_agents": 4, "zapping": False,
                "well_being": "wealth", "sanction": "joint", "observation": "view", "seed": 1, "society_mix": "homogeneous"}
    (root / "4_agents" / "settings.json").write_text(json.dumps(settings))
    r = resolve.resolve("test", {"scenario": "commons_harvest", "checkpoint": str(root) + "/"})
    assert not r.problems, r.problems
    assert {k: r.values[k] for k in ("substrate", "steps", "players", "zapping", "sanction_mode", "observation")} == {
        "substrate": "closed", "steps": 200, "players": 4, "zapping": False, "sanction_mode": "joint", "observation": "view"}
    assert r.values["test_episodes"] == 100 and r.values["agent_report"] is True


def test_its_training_config_changes_no_scenario_parameter_and_has_a_convergence_criterion():
    from src import training_config as tc
    from src.convergence import CRITERIA
    import yaml
    config = tc.for_scenario("commons_harvest")
    with open(os.path.join(tc.CONFIG_DIR, "sanctions", "commons_harvest.yaml")) as file:
        sanction = yaml.safe_load(file)
    assert config.sanction == sanction["sanction"] == 1.0
    assert config == tc.compose(tc.split(config)[0], sanction=sanction)
    assert CRITERIA["commons_harvest"]["metrics"] == ["mean_env_reward", "mean_stock"]
