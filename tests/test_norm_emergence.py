"""
Emergence and the agent subclasses (docs/norms_analysis.md, Step 1's throw and recipient labels, Step 3): a norm needs at least
min_agents_for_norm (3) living agents; each episode's norm window ends when living agents fall below that, or with the episode; the
per-episode norms file (<filepath>_norm_episodes.csv); an artefact's antecedent in Harvest reads the living others and the dead others from
the well-being reading, whatever the others' order; and the optional recipient label's bucket rule for the neediest.
"""
import json

import pandas as pd
import pytest

from src.norms_config import NormsConfig, NormsConfigError
from src.society_model import SocietyModel
from tests.test_norms_module import ARTEFACT, fruit_market_model, harvest_model, in_tmp_dir, learning_agents, write_artefact  # noqa: F401

NORM = "IF,x,THEN,eat"


def hold(agents, antecedent="IF,x", action="eat", day=6):
    for agent in agents:
        agent.norms_module.reset()
        agent.norms_module.update_behaviour_base(antecedent, action, 1.0, day=day, episode=1)


def kill(model, agents):
    """Agents that died on an earlier step: off the grid and out of living_agents, as HarvestModel._remove_agent leaves them"""
    for agent in agents:
        agent.done = True
        model._remove_agent(agent)


# --- the minimum number of living agents ---

def test_no_norm_emerges_with_2_living_agents(in_tmp_dir):
    model = harvest_model(in_tmp_dir)
    agents = learning_agents(model)
    kill(model, agents[:2])
    hold(agents[2:])
    model.day = 7
    model._check_emerged_norms()
    assert len(model.living_agents) == 2 and model.emerged_norms == {}


def test_a_norm_emerges_with_3_of_3_living_agents(in_tmp_dir):
    model = harvest_model(in_tmp_dir)
    agents = learning_agents(model)
    kill(model, agents[:1])
    hold(agents[1:])
    model.day = 7
    model._check_emerged_norms()
    assert len(model.living_agents) == 3
    assert model.emerged_norms[NORM]["adoption"] == 3 and model.emerged_norms[NORM]["first_day_held"] == 7
    assert model.norm_window_end is None


def test_3_of_4_living_agents_is_short_of_the_90_percent_threshold(in_tmp_dir):
    model = harvest_model(in_tmp_dir)
    agents = learning_agents(model)
    hold(agents[1:])
    model.day = 7
    model._check_emerged_norms()
    assert model.emerged_norms == {}


def test_the_minimum_is_the_norms_configs_and_each_model_reads_it(in_tmp_dir, monkeypatch):
    assert harvest_model(in_tmp_dir, "default").min_agents_for_norm == 3
    assert fruit_market_model("fm_default").min_agents_for_norm == 3
    monkeypatch.setattr(SocietyModel, "norms_config", NormsConfig(min_agents_for_norm=2))
    model = harvest_model(in_tmp_dir)
    assert model.min_agents_for_norm == 2 and fruit_market_model().min_agents_for_norm == 2
    agents = learning_agents(model)
    kill(model, agents[:2])
    hold(agents[2:])
    model.day = 7
    model._check_emerged_norms()
    assert NORM in model.emerged_norms


@pytest.mark.parametrize("value", [0, 1.5, True, "3"])
def test_an_impossible_minimum_is_refused(value):
    with pytest.raises(NormsConfigError, match="min_agents_for_norm"):
        NormsConfig(min_agents_for_norm=value)


# --- norm_window_end ---

def test_the_norm_window_ends_at_the_step_living_agents_fall_below_3(in_tmp_dir):
    model = harvest_model(in_tmp_dir)
    agents = learning_agents(model)
    model.step()
    model.step()
    #nobody holds a berry, so nobody can eat or be thrown one: with 0.05 health, two agents die on step 3, and nobody else can yet
    for agent in agents:
        agent.berries = 0
    for agent in agents[:2]:
        agent.health = 0.05
    model.step()
    #within the burn-in: the window never ends before step 4, the first a norm could emerge on
    assert model.day == 3 and len(model.living_agents) == 2 and model.norm_window_end == 4
    episode = model.episode
    while model.episode == episode:
        model.step()
        if model.episode == episode:
            assert model.norm_window_end == 4
    rows = pd.read_csv("data/results/current_run/norms_norm_episodes.csv")
    assert rows.loc[0, "episode"] == episode and rows.loc[0, "norm_window_end"] == 4


def test_after_the_burn_in_the_window_ends_at_the_step_itself(in_tmp_dir):
    model = harvest_model(in_tmp_dir)
    kill(model, learning_agents(model)[:2])
    model.day = 7
    model._check_emerged_norms()
    model.day = 8
    model._check_emerged_norms()
    assert model.norm_window_end == 7


def test_with_enough_agents_alive_the_norm_window_is_the_whole_episode(in_tmp_dir):
    model = harvest_model(in_tmp_dir)
    model.max_days = 7
    for _ in range(14):
        model.step()
    rows = pd.read_csv("data/results/current_run/norms_norm_episodes.csv")
    #health 0.8 lasts 8 days, so all 4 agents live through each 7-day episode
    assert list(rows["episode"]) == [1, 2] and list(rows["norm_window_end"]) == [7, 7]
    assert list(rows["min_agents_for_norm"]) == [3, 3]


def test_a_society_that_starts_below_the_minimum_never_opens_the_window(in_tmp_dir, monkeypatch):
    monkeypatch.setattr(SocietyModel, "norms_config", NormsConfig(min_agents_for_norm=5))
    model = harvest_model(in_tmp_dir)
    hold(learning_agents(model))
    model.day = 7
    model._check_emerged_norms()
    assert model.emerged_norms == {} and model.norm_window_end == 0


def test_fruit_markets_norm_window_is_its_episode(in_tmp_dir):
    model = fruit_market_model()
    for _ in range(8):
        model.step()
    rows = pd.read_csv("data/results/current_run/fm_norms_norm_episodes.csv")
    assert list(rows["norm_window_end"]) == [8]
    assert list(rows.columns[5:]) == [f"behaviours_clipped_{i}" for i in range(4)]


# --- the burn-in and active holding ---

def test_no_norm_emerges_in_the_burn_in_nor_from_its_uses_alone(in_tmp_dir):
    model = harvest_model(in_tmp_dir)
    agents = learning_agents(model)
    #used on step 3 (day 2 as agents act), the last of the burn-in
    hold(agents, day=2)
    for day in (3, 4, 5):
        model.day = day
        model._check_emerged_norms()
    assert model.emerged_norms == {}
    #used again on step 8: a norm from then
    for agent in agents:
        agent.norms_module.update_behaviour_base("IF,x", "eat", 1.0, day=7, episode=1)
    model.day = 8
    model._check_emerged_norms()
    assert model.emerged_norms[NORM]["first_day_held"] == 8 and model.emerged_norms[NORM]["numerosity"] == 2 * len(agents)


def test_a_use_on_the_first_step_after_the_burn_in_counts(in_tmp_dir):
    model = harvest_model(in_tmp_dir)
    hold(learning_agents(model), day=3)
    model.day = 4
    model._check_emerged_norms()
    assert model.emerged_norms[NORM]["first_day_held"] == 4


def test_a_norm_still_held_but_no_longer_used_stops_being_active(in_tmp_dir, monkeypatch):
    monkeypatch.setattr(SocietyModel, "norms_config", NormsConfig(hold_window=3))
    model = harvest_model(in_tmp_dir)
    agents = learning_agents(model)
    hold(agents)
    #used on step 7, so active on steps 7 to 9 and held on all five
    for day in range(7, 12):
        model.day = day
        model._check_emerged_norms()
    norm = model.emerged_norms[NORM]
    assert (norm["days_held"], norm["days_active"], norm["last_day_held"], norm["last_active_day"]) == (5, 3, 11, 9)
    assert norm["steps_held"] == 3 * len(agents) and norm["living_agents"] == len(agents)


@pytest.mark.parametrize("min_uses", [1, 2])
def test_a_runs_norms_match_a_recount_of_every_use(in_tmp_dir, monkeypatch, min_uses):
    """The whole run against the definitions, from a record of who used what on which step (from 1) and who was alive after it"""
    window, burn_in = 2, 3
    #berries alone, so agents are in the same situation again and again and norms emerge with either min_uses
    berries = {**ARTEFACT, "features": [f for f in ARTEFACT["features"] if f["name"] == "berries"]}
    monkeypatch.setattr(SocietyModel, "norms_config", NormsConfig(antecedent=write_artefact(in_tmp_dir, berries), hold_window=window,
                                                                  min_uses=min_uses))
    from tests.conftest import _build
    model = _build("basic", "homogeneous", 12, "utilitarian", True, str(in_tmp_dir / "ckpt") + "/", False, True, "norms", 3, 30, seed=5)
    uses, recount = {}, {}
    for agent in learning_agents(model):
        module = agent.norms_module

        def record(antecedent, action, reward, day, episode, module=module, agent_id=agent.unique_id, original=module.update_behaviour_base):
            name = ",".join([antecedent, module.get_consequent(action)])
            uses.setdefault(name, {}).setdefault(agent_id, []).append(day + 1)
            original(antecedent, action, reward, day, episode)
        monkeypatch.setattr(module, "update_behaviour_base", record)
    original_check = model._check_emerged_norms

    def check():
        original_check()
        step, living = model.day, {agent.unique_id for agent in model.living_agents}
        if step <= burn_in or len(living) < 3:
            return
        for name, by_agent in uses.items():
            holders = [a for a in living if sum(s > burn_in for s in by_agent.get(a, [])) >= min_uses]
            active = [a for a in holders if step - by_agent[a][-1] < window]
            if len(holders) >= 0.9 * len(living):
                norm = recount.setdefault(name, {"first_day_held": step, "days_held": 0, "days_active": 0, "last_active_day": None})
                norm["days_held"] += 1
                norm.update(last_day_held=step, adoption=len(holders), living_agents=len(living),
                            steps_held=sum(any(0 <= s - u < window for u in by_agent[a]) for a in holders for s in range(1, step + 1)))
                if len(active) >= 0.9 * len(living):
                    norm["days_active"] += 1
                    norm["last_active_day"] = step
        assert {name: {key: norm[key] for key in recount[name]} for name, norm in model.emerged_norms.items()} == recount
    monkeypatch.setattr(model, "_check_emerged_norms", check)
    for agent in learning_agents(model):
        #enough health to live the episode out
        agent.health = 3.0
    while model.episode == 1:
        model.step()
    #not trivially: some norm emerged, and some was held on a step it wasn't actively held
    assert recount and any(norm["days_active"] < norm["days_held"] for norm in recount.values())
    with open("data/results/current_run/norms_emerged_norms.json") as file:
        (episode,) = json.load(file).values()
    for name, norm in [item for entry in episode for item in entry.items()]:
        #the fields beside the name say what it says
        assert ",".join(["IF", *norm["antecedent_labels"], "THEN", norm["consequent"]]) == name


# --- the rest of the per-episode norms file ---

def test_the_first_norm_and_first_cooperative_norm_steps(in_tmp_dir):
    model = harvest_model(in_tmp_dir)
    model.day = 20
    model.emerged_norms = {"IF,a,THEN,move": {"first_day_held": 4}, "IF,b,THEN,throw": {"first_day_held": 9},
                           "IF,c,THEN,throw at dead agent": {"first_day_held": 2}, "IF,d,THEN,throw": {"first_day_held": 7}}
    for agent, clipped in zip(sorted(learning_agents(model), key=lambda a: a.unique_id), [0, 3, 1, 0]):
        agent.norms_module.behaviours_clipped = clipped
    assert model._norm_episode_values() == [1, 20, 3, 2, 7, 0, 3, 1, 0]
    #a throw at a dead agent is never cooperative
    model.emerged_norms = {"IF,c,THEN,throw at dead agent": {"first_day_held": 2}}
    assert model._norm_episode_values()[3:5] == [2, None]


def test_an_episode_without_norms_leaves_the_first_steps_empty(in_tmp_dir):
    model = harvest_model(in_tmp_dir)
    model.day = 8
    model._write_norm_episode()
    row = pd.read_csv("data/results/current_run/norms_norm_episodes.csv").iloc[0]
    assert row["norm_window_end"] == 8 and pd.isna(row["first_norm_step"]) and pd.isna(row["first_cooperative_step"])


def test_fruit_markets_cooperative_norms_are_its_offers(in_tmp_dir):
    model = fruit_market_model()
    model.emerged_norms = {"IF,a,THEN,offer demanding": {"first_day_held": 3}, "IF,b,THEN,offer fair": {"first_day_held": 6}}
    assert model._norm_episode_values()[3:5] == [3, 6]


def test_a_norm_episodes_file_is_never_overwritten(in_tmp_dir):
    from src.exceptions import FileExistsException
    harvest_model(in_tmp_dir, "once")
    with pytest.raises(FileExistsException):
        harvest_model(in_tmp_dir, "once")


def test_only_rule_based_norms_write_the_file(in_tmp_dir):
    from tests.conftest import _build
    _build("basic", "homogeneous", 12, "utilitarian", True, str(in_tmp_dir / "ckpt") + "/", False, True, "bayes", 3, 8,
           norms_module_type="bayesian")
    _build("basic", "homogeneous", 12, "utilitarian", True, str(in_tmp_dir / "ckpt") + "/", False, False, "none", 3, 8)
    assert not (in_tmp_dir / "data/results/current_run/bayes_norm_episodes.csv").exists()
    assert not (in_tmp_dir / "data/results/current_run/none_norm_episodes.csv").exists()


# --- Harvest's antecedent from an artefact: living others' well-being and the number of dead others ---

#Harvest's basic observation with 4 agents: health, berries, days left, distance to berry, then the 3 others' days left (7 features). No
#feature reads the others' observation columns, which are in id order: the summaries read the well-being reading
DEAD_OTHERS = {"name": "dead_others", "kind": "scalar", "display": "dead others", "source": {"dead_others": True}, "special": [],
               "boundaries": [1.0, 2.0], "labels": ["dead others 0", "dead others 1", "dead others 2"],
               "vocabulary": ["dead others 0", "dead others 1", "dead others 2"]}
HARVEST_ARTEFACT = {**ARTEFACT, "features": [f for f in ARTEFACT["features"] if f["name"] != "facing"] + [DEAD_OTHERS]}


def artefact_harvest(in_tmp_dir, monkeypatch, **settings):
    monkeypatch.setattr(SocietyModel, "norms_config", NormsConfig(antecedent=write_artefact(in_tmp_dir, HARVEST_ARTEFACT), **settings))
    return harvest_model(in_tmp_dir)


def set_days(agent, days):
    #days left to live is (0.6 berries + health) / 0.1
    agent.berries = 0
    agent.health = round(days * 0.1, 10)
    agent.days_left_to_live = agent.get_days_left_to_live()


def antecedent(agent):
    agent._read_society_well_being()
    return agent._norm_antecedent(agent.observe(), None)


def test_permuting_the_other_agents_gives_the_same_antecedent(in_tmp_dir, monkeypatch):
    model = artefact_harvest(in_tmp_dir, monkeypatch)
    observer, *others = learning_agents(model)
    set_days(observer, 7)
    strings = set()
    for days in [(3, 7, 12), (12, 3, 7), (7, 12, 3)]:
        for agent, value in zip(others, days):
            set_days(agent, value)
        strings.add(antecedent(observer))
    (string,) = strings
    #from the end: Harvest's special distance label has a comma in it (docs/norms_analysis.md, Phase 2, Found, not changed)
    assert string.split(",")[-6:] == ["medium own well-being", "low min other well-being", "medium mean other well-being",
                                     "high max other well-being", "others with low well-being 1", "dead others 0"]


def test_the_summaries_read_only_the_living_others_and_count_the_dead(in_tmp_dir, monkeypatch):
    model = artefact_harvest(in_tmp_dir, monkeypatch)
    observer, *others = learning_agents(model)
    set_days(observer, 7)
    for agent, value in zip(others, (3, 7, 12)):
        set_days(agent, value)
    #the agent with 3 days dies: the observation shows it with 0 days left, but the summaries leave it out
    kill(model, others[:1])
    labels = antecedent(observer).split(",")
    assert labels[-5:] == ["medium min other well-being", "medium mean other well-being", "high max other well-being",
                          "others with low well-being 0", "dead others 1"]


def test_an_agent_that_died_earlier_this_step_counts_as_dead(in_tmp_dir, monkeypatch):
    model = artefact_harvest(in_tmp_dir, monkeypatch)
    observer, dying, *_ = learning_agents(model)
    dying.done = True
    assert antecedent(observer).split(",")[-1] == "dead others 1"


# --- the recipient label (optional) ---

def recipient_label(model, thrower, target):
    thrower._read_society_well_being()
    return thrower._rule_norm_label(thrower.actions.index(f"throw_{target.unique_id}"))


def test_without_the_recipient_label_a_throw_is_throw(in_tmp_dir, monkeypatch):
    model = artefact_harvest(in_tmp_dir, monkeypatch)
    thrower, *others = learning_agents(model)
    assert {recipient_label(model, thrower, other) for other in others} == {"throw"}


def test_agents_tied_for_neediest_are_all_the_neediest(in_tmp_dir, monkeypatch):
    model = artefact_harvest(in_tmp_dir, monkeypatch, recipient_label=True)
    thrower, a, b, c = learning_agents(model)
    for agent, days in [(thrower, 12), (a, 3), (b, 3), (c, 7)]:
        set_days(agent, days)
    assert [recipient_label(model, thrower, other) for other in (a, b, c)] == ["throw to neediest", "throw to neediest", "throw to other"]


def test_agents_in_the_neediest_bucket_are_the_neediest(in_tmp_dir, monkeypatch):
    model = artefact_harvest(in_tmp_dir, monkeypatch, recipient_label=True)
    thrower, a, b, c = learning_agents(model)
    #well-being boundaries 5 and 10: 2 and 4 days are both low, 12 high
    for agent, days in [(thrower, 7), (a, 2), (b, 4), (c, 12)]:
        set_days(agent, days)
    assert [recipient_label(model, thrower, other) for other in (a, b, c)] == ["throw to neediest", "throw to neediest", "throw to other"]


def test_the_neediest_is_among_the_living_others_only(in_tmp_dir, monkeypatch):
    model = artefact_harvest(in_tmp_dir, monkeypatch, recipient_label=True)
    thrower, a, b, c = learning_agents(model)
    for agent, days in [(thrower, 2), (a, 3), (b, 7), (c, 12)]:
        set_days(agent, days)
    #the thrower's own low well-being doesn't count; a dead agent's isn't there, and a throw at it is labelled as such
    kill(model, [a])
    assert [recipient_label(model, thrower, other) for other in (a, b, c)] == ["throw at dead agent", "throw to neediest", "throw to other"]


def test_the_recipient_label_needs_an_artefact_and_harvest(in_tmp_dir, monkeypatch):
    with pytest.raises(NormsConfigError, match="recipient_label"):
        NormsConfig(recipient_label=True)
    monkeypatch.setattr(SocietyModel, "norms_config", NormsConfig(antecedent=write_artefact(in_tmp_dir), recipient_label=True))
    with pytest.raises(NormsConfigError, match="Harvest"):
        fruit_market_model()


def test_the_recipient_labels_throws_are_cooperative():
    from src.harvest.agent import COOPERATIVE_NORM_LABELS
    assert {"throw to neediest", "throw to other"} <= COOPERATIVE_NORM_LABELS
