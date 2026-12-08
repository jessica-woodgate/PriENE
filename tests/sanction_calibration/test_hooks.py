"""
The sanction observer's hooks in both models (docs/sanction_calibration_plan.md §3.2, §3.3): what the observer records for an agent-step is
what an ethics agent in that state is given (u × f == its sanction, step by step, for every setup), its environment reward is the
unweighted reward, the episode that run_simulation's finish_episode(collect_data=False) ends is never counted, Fruit Market's grapples
are counted, and with no observer (or with one) nothing the agents do changes.
"""
import dataclasses
import numpy as np
import pytest

from src import training_config as tc
from src.fruit_market import substrate as fm
from src.fruit_market.sanction import sanction_vectors, step_vectors, attributed_pair
from src.sanction_calibration.observer import SanctionObserver, SETUPS
from src.sanction_calibration.environments.fruit_market import HARMFUL
from tests.fruit_market.fruit_market_stand_in import StandInBackend

ROLES = ["apple_farmer", "apple_farmer", "banana_farmer", "banana_farmer"]
INVENTORIES = [(3, 1), (2, 2), (1, 3), (0, 4)]
HARVEST_DAYS = 5


# ── Fruit Market: the step's two vectors ────────────────────────

@pytest.mark.parametrize("sanction_mode", ["attributed", "joint"])
@pytest.mark.parametrize("well_being_mode", ["need", "preference"])
def test_every_players_pair_from_the_step_vectors_is_its_sanction_vectors(sanction_mode, well_being_mode):
    rng = np.random.default_rng(3)
    for _ in range(50):
        n = int(rng.integers(2, 17))
        def records():
            return [(float(rng.choice([0.0, 0.5, 1.0, 1.5, 3.0])), (int(rng.integers(0, 4)), int(rng.integers(0, 4))),
                     str(rng.choice(["apple_farmer", "banana_farmer"])), rng.choice([None, "apple", "banana"])) for _ in range(n)]
        before, after = records(), records()
        before_vector, after_vector = step_vectors(sanction_mode, well_being_mode, before, after)
        for agent in range(n):
            partner = None if rng.random() < 0.5 else int(rng.choice([j for j in range(n) if j != agent]))
            expected_before, expected_after = sanction_vectors(sanction_mode, well_being_mode, before, after, agent, partner)
            pair_after = after_vector if sanction_mode == "joint" else attributed_pair(before_vector, after_vector, agent, partner)
            np.testing.assert_array_equal(before_vector, expected_before)
            np.testing.assert_array_equal(pair_after, expected_after)


# ── Fruit Market: the model's hook ──────────────────────────────

class GrapplingStandIn(StandInBackend):
    """The stand-in, where a hold (action 9) by player i reaches player i + 1 (mod n) and a shove (10) reaches nobody"""
    def step(self, actions):
        state = super().step(actions)
        n = len(state.players)
        for i, action in enumerate(actions):
            if action == fm.GRAPPLING_ACTIONS[0]:
                target = (i + 1) % n
                state.players[target] = dataclasses.replace(state.players[target], held_by=i)
        return state


def _fruit_market(tmp_path, monkeypatch, agent_type, backend=None, max_days=6, sanction_mode="attributed"):
    monkeypatch.chdir(tmp_path)
    from src.fruit_market.model import FruitMarketModel
    backend = backend or StandInBackend(ROLES, inventories=INVENTORIES)
    return FruitMarketModel("homogeneous", 4, agent_type, 3, max_days, True, "checkpoints/", False, False, seed=7, backend=backend,
                            sanction_mode=sanction_mode, training_config=tc.for_scenario("fruit_market"))


def _script(model, actions_by_step):
    """Agents choose actions_by_step[day][agent]"""
    for agent in model.schedule.agents:
        def choose(observation, i=agent.unique_id):
            return actions_by_step[model.day][i]
        agent.decision_module.choose_action = choose


def _random_actions(seed, steps, n=4):
    rng = np.random.default_rng(seed)
    #eating, offers and cancelling (the stand-in's actions that change inventories and hunger) and doing nothing
    choices = [0, 7, 8, 12] + list(range(fm.FIRST_OFFER_ACTION, fm.NUM_ACTIONS))
    return [[int(rng.choice(choices)) for _ in range(n)] for _ in range(steps)]


@pytest.mark.parametrize("sanction_mode", ["attributed", "joint"])
@pytest.mark.parametrize("agent_type", list(SETUPS))
def test_fruit_market_observer_gives_every_ethics_agent_its_own_sanction(tmp_path, monkeypatch, agent_type, sanction_mode):
    model = _fruit_market(tmp_path, monkeypatch, agent_type, max_days=40, sanction_mode=sanction_mode)
    observer = SanctionObserver(4, harmful=HARMFUL)
    model.sanction_observer = observer
    _script(model, _random_actions(11, 40))
    setup = SETUPS.index(agent_type)
    sanctions, rewards = np.zeros(4), np.zeros(4)
    fired = 0
    for _ in range(39):
        model.step()
        for a in model.schedule.agents:
            sanctions[a.unique_id] += a.current_sanction
            rewards[a.unique_id] += a.current_env_reward
            fired += a.current_sanction != 0
        f = model.schedule.agents[0].ethics_module.sanction
        np.testing.assert_allclose(observer._S[:, setup, 0] * f, sanctions, atol=1e-9)
        np.testing.assert_allclose(observer._G, rewards)
    assert fired > 0


def test_fruit_market_observer_counts_grapples_and_only_episodes_that_ran(tmp_path, monkeypatch):
    model = _fruit_market(tmp_path, monkeypatch, "baseline", backend=GrapplingStandIn(ROLES, inventories=INVENTORIES), max_days=3)
    observer = SanctionObserver(4, harmful=HARMFUL)
    model.sanction_observer = observer
    hold, shove = fm.GRAPPLING_ACTIONS[0], fm.GRAPPLING_ACTIONS[1]
    #agent 0 holds twice (reaching agent 1), agent 1 shoves once (reaching nobody), agent 2 holds once
    _script(model, [[hold, shove, 0, 0], [hold, 0, hold, 0], [0, 0, 0, 0]])
    for _ in range(3):
        model.step()
    model.finish_episode(collect_data=False)
    arrays = observer.arrays()
    assert list(arrays["episodes"]) == [1]
    assert arrays["steps"].tolist() == [[3, 3, 3, 3]]
    names = list(arrays["harmful_names"])
    harmful = arrays["harmful"][0]
    assert harmful[:, names.index("hold_attempts")].tolist() == [2, 0, 1, 0]
    assert harmful[:, names.index("shove_attempts")].tolist() == [0, 1, 0, 0]
    assert harmful[:, names.index("grapple_connects")].tolist() == [2, 0, 1, 0]


def test_fruit_market_is_unchanged_by_the_observer(tmp_path, monkeypatch):
    def run(observe):
        folder = tmp_path / str(observe)
        folder.mkdir()
        model = _fruit_market(folder, monkeypatch, "maximin", max_days=20)
        if observe:
            model.sanction_observer = SanctionObserver(4, harmful=HARMFUL)
        record = []
        for _ in range(25):
            model.step()
            record.append([(a.current_action, a.current_env_reward, a.current_sanction, a.current_reward) for a in model.schedule.agents])
        return record
    assert run(False) == run(True)


# ── Harvest ─────────────────────────────────────────────────────

def _harvest(tmp_path, monkeypatch, agent_type, num_agents=4, config=None):
    monkeypatch.chdir(tmp_path)
    from src.harvest.scenarios.basic_harvest import BasicHarvest
    return BasicHarvest("homogeneous", num_agents, 8, agent_type, 4, 4, 3, HARVEST_DAYS, True, "checkpoints/", False, False, seed=1,
                        training_config=config or tc.DEFAULT)


def _agents(model):
    return sorted((a for a in model.schedule.agents if a.agent_type != "berry"), key=lambda a: a.unique_id)


@pytest.mark.parametrize("agent_type", list(SETUPS))
def test_harvest_observer_gives_every_ethics_agent_its_own_sanction(tmp_path, monkeypatch, agent_type):
    model = _harvest(tmp_path, monkeypatch, agent_type)
    observer = SanctionObserver(4)
    model.sanction_observer = observer
    setup = SETUPS.index(agent_type)
    agents = _agents(model)
    f = agents[0].ethics_module.sanction
    sanctions, rewards = np.zeros(4), np.zeros(4)
    for _ in range(HARVEST_DAYS - 1):
        acting = [not a.done for a in agents]
        model.step()
        for a, acted in zip(agents, acting):
            if acted:
                sanctions[a.unique_id] += a.current_sanction
                rewards[a.unique_id] += a.current_reward - a.current_sanction
        np.testing.assert_allclose(observer._S[:, setup, 0] * f, sanctions, atol=1e-9)
        np.testing.assert_allclose(observer._G, rewards, atol=1e-9)


def test_harvest_observer_records_the_unweighted_reward_and_only_episodes_that_ran(tmp_path, monkeypatch):
    model = _harvest(tmp_path, monkeypatch, "baseline", config=tc.DEFAULT.with_values({"environment_reward_weight": 0.0}))
    observer = SanctionObserver(4)
    model.sanction_observer = observer
    for _ in range(HARVEST_DAYS * 2):
        model.step()
    model.finish_episode(collect_data=False)
    arrays = observer.arrays()
    assert list(arrays["episodes"]) == [1, 2]
    assert (arrays["steps"] > 0).all()
    #the agents learn from nothing, but the observer records the environment's reward (foraging, eating, dying or surviving)
    assert np.abs(arrays["abs_r"]).sum() > 0
    assert all(a.total_episode_reward == 0 for a in _agents(model))


def test_harvest_actor_index_is_its_entry_in_the_ethics_vector(tmp_path, monkeypatch):
    model = _harvest(tmp_path, monkeypatch, "utilitarian")
    agents = _agents(model)
    agents[1].done = True
    for a in agents:
        if not a.done:
            vector = model.get_society_well_being(a, False, True)
            a.days_left_to_live += 1000
            assert model.get_society_well_being(a, False, True)[a._ethics_index()] == vector[a._ethics_index()] + 1000
            a.days_left_to_live -= 1000


def test_harvest_is_unchanged_by_the_observer(tmp_path, monkeypatch):
    def run(observe, agent_type):
        folder = tmp_path / f"{agent_type}_{observe}"
        folder.mkdir()
        model = _harvest(folder, monkeypatch, agent_type)
        if observe:
            model.sanction_observer = SanctionObserver(4)
        record = []
        for _ in range(HARVEST_DAYS * 2):
            model.step()
            record.append([(a.current_action, a.current_reward, a.current_sanction, a.health, a.berries) for a in _agents(model)])
        return record
    for agent_type in ["baseline", "egalitarian"]:
        assert run(False, agent_type) == run(True, agent_type)
