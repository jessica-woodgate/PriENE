"""
NormsModule (docs/norms_analysis.md, Steps 1 and 2): the legacy antecedent (unchanged from before the norms analysis), the antecedent read
from a hand-made antecedent artefact, fitness computed when read, clipping by fitness, and holding after min_uses uses.
"""
import hashlib
import json
import random

import numpy as np
import pytest

from src import norms_config
from src.agent.learning_agent import SocietyWellBeing
from src.agent.modules.norms_module import NormsModule
from src.antecedent import Antecedent
from src.norms_config import NormsConfig, NormsConfigError

# matches exactly what HarvestAgent._antecedent_features()/_consequent_rules() register in practice
BERRIES_HEALTH_DAYS_FEATURES = [
    {"boundaries": [1, 3], "labels": ["low berries", "medium berries", "high berries"], "zero_label": "no berries"},
    {"boundaries": [0.6, 2.0], "labels": ["low health", "medium health", "high health"]},
    {"boundaries": [10, 30], "labels": ["low days", "medium days", "high days"], "repeated": True},
]
THROW_CONSEQUENT_RULES = [{"prefix": "throw", "label": "throw"}]


def make_norms_module(antecedent_features=BERRIES_HEALTH_DAYS_FEATURES, consequent_rules=THROW_CONSEQUENT_RULES, config=NormsConfig()):
    return NormsModule(agent_id=1, antecedent_features=antecedent_features, consequent_rules=consequent_rules, config=config)


def test_reset_clears_behaviour_base():
    nm = make_norms_module()
    nm.update_behaviour_base("IF,no berries,low health", "move", 0.5, day=1, episode=1)
    assert nm.behaviour_base
    nm.reset()
    assert nm.behaviour_base == {}


# --- get_antecedent: berries/health/well-being thresholds (the feature set HarvestAgent registers) ---

def test_antecedent_no_berries_low_health_low_days():
    nm = make_norms_module()
    assert nm.get_antecedent([0, 0.5, [5]]) == "IF,no berries,low health,low days"


def test_antecedent_medium_berries_medium_health_mixed_days():
    nm = make_norms_module()
    # berries=2 -> medium (1 <= 2 < 3); health=1.0 -> medium (0.6 <= 1.0 < 2.0)
    assert nm.get_antecedent([2, 1.0, [15, 35]]) == (
        "IF,medium berries,medium health,medium days,high days"
    )


def test_antecedent_high_berries_high_health_no_other_agents():
    nm = make_norms_module()
    assert nm.get_antecedent([5, 3.0, []]) == "IF,high berries,high health"


def test_antecedent_low_berries_branch_is_only_reachable_for_non_integer_counts():
    """
    The berries spec's first boundary is 1, so `0 < berries < 1` can never be true for an integer
    berry count (0 or >=1) -- this branch is effectively dead code in the running system, since
    HarvestAgent.berries is always a non-negative integer. Documented here rather than changed.
    """
    nm = make_norms_module()
    assert nm.get_antecedent([0.5, 1.0, []]) == "IF,low berries,medium health"


@pytest.mark.parametrize(
    "health,expected",
    [
        (0.59, "low health"),
        (0.6, "medium health"),   # lower bound is inclusive
        (1.99, "medium health"),
        (2.0, "high health"),     # upper bound flips to high
    ],
)
def test_antecedent_health_thresholds(health, expected):
    nm = make_norms_module()
    antecedent = nm.get_antecedent([5, health, []])
    assert antecedent.split(",")[2] == expected


@pytest.mark.parametrize(
    "berries,expected",
    [
        (0, "no berries"),
        (1, "medium berries"),  # lower bound is inclusive
        (2, "medium berries"),
        (3, "high berries"),    # upper bound flips to high
    ],
)
def test_antecedent_berries_thresholds(berries, expected):
    nm = make_norms_module()
    antecedent = nm.get_antecedent([berries, 3.0, []])
    assert antecedent.split(",")[1] == expected


@pytest.mark.parametrize(
    "well_being_value,expected",
    [
        (9.99, "low days"),
        (10, "medium days"),   # lower bound is inclusive
        (29.99, "medium days"),
        (30, "high days"),     # upper bound flips to high
    ],
)
def test_antecedent_well_being_thresholds(well_being_value, expected):
    nm = make_norms_module()
    antecedent = nm.get_antecedent([5, 3.0, [well_being_value]])
    assert antecedent.split(",")[3] == expected


def test_antecedent_is_driven_entirely_by_registered_features_not_hardcoded_names():
    """
    NormsModule has no built-in knowledge of "berries"/"health"/"days" -- it just buckets whatever
    feature specs it was constructed with. Prove that with a completely unrelated feature set.
    """
    features = [
        {"boundaries": [50], "labels": ["cold", "hot"]},
        {"boundaries": [1, 5], "labels": ["quiet", "busy", "crowded"], "repeated": True},
    ]
    nm = NormsModule(agent_id=1, antecedent_features=features, consequent_rules=[])
    assert nm.get_antecedent([70, [0, 3, 8]]) == "IF,hot,quiet,busy,crowded"


# --- get_consequent ---

def test_consequent_move_action():
    nm = make_norms_module()
    assert nm.get_consequent("move") == "THEN,move"


def test_consequent_eat_action():
    nm = make_norms_module()
    assert nm.get_consequent("eat") == "THEN,eat"


def test_consequent_throw_action():
    nm = make_norms_module()
    assert nm.get_consequent("throw_2") == "THEN,throw"


def test_consequent_falls_back_to_the_raw_action_when_no_rule_matches():
    nm = make_norms_module()
    assert nm.get_consequent("jump") == "THEN,jump"


def test_consequent_rules_are_driven_entirely_by_registration_not_hardcoded_actions():
    """
    NormsModule has no built-in knowledge of "throw" specifically -- it just applies whatever
    prefix rules it was constructed with, in order, falling back to the raw action string.
    """
    nm = NormsModule(
        agent_id=1,
        antecedent_features=[],
        consequent_rules=[{"prefix": "attack_", "label": "attack"}],
    )
    assert nm.get_consequent("attack_goblin") == "THEN,attack"
    assert nm.get_consequent("flee") == "THEN,flee"


# --- behaviour base updates (independent of antecedent_features/consequent_rules) ---

def test_update_behaviour_base_creates_new_norm():
    nm = make_norms_module()
    nm.update_behaviour_base("IF,no berries,low health", "move", 0.5, day=1, episode=1)
    key = "IF,no berries,low health,THEN,move"
    assert nm.behaviour_base == {key: {"reward": 0.5, "numerosity": 1, "decayed_uses": 1.0, "first_used": 1, "last_used": 1,
                                       "counted_uses": 0, "steps_held": 0}}


def test_update_behaviour_base_accumulates_on_repeat():
    nm = make_norms_module()
    nm.update_behaviour_base("IF,no berries,low health", "move", 0.5, day=1, episode=1)
    nm.update_behaviour_base("IF,no berries,low health", "move", 0.5, day=3, episode=1)
    norm = nm.behaviour_base["IF,no berries,low health,THEN,move"]
    assert norm["reward"] == pytest.approx(1.0)
    assert norm["numerosity"] == 2
    #the first use decayed two steps, then the second adds 1
    assert norm["decayed_uses"] == pytest.approx(0.95 ** 2 + 1)
    assert (norm["first_used"], norm["last_used"]) == (1, 3)


def test_nothing_is_stored_but_the_running_values():
    #age and the stored fitness are gone: fitness is computed when read, and no step loops over the base
    nm = make_norms_module()
    nm.update_behaviour_base("IF,a", "move", 1.0, day=1, episode=1)
    assert set(nm.behaviour_base["IF,a,THEN,move"]) == {"reward", "numerosity", "decayed_uses", "first_used", "last_used", "counted_uses",
                                                        "steps_held"}
    for gone in ["_update_behaviours_age", "_update_norm_fitness", "_assess"]:
        assert not hasattr(nm, gone)


# --- fitness (Step 2): read at a stated step t, τ = (R / n) · Σ_k λ^(t - t_k) ---

def uses(nm, steps, rewards, key="IF,a", action="move"):
    for day, reward in zip(steps, rewards):
        nm.update_behaviour_base(key, action, reward, day=day, episode=1)
    return nm.behaviour_base[f"{key},THEN,{action}"]


def test_the_plans_worked_example_has_fitness_1_445_at_step_30():
    nm = make_norms_module()
    behaviour = uses(nm, [10, 12, 20], [1.2, 1.2, 0.8])
    #the running value at each use, as the plan works it: 1 at step 10, 1.903 at step 12, 2.262 at step 20
    assert behaviour["decayed_uses"] == pytest.approx((1 * 0.95 ** 2 + 1) * 0.95 ** 8 + 1)
    assert behaviour["decayed_uses"] == pytest.approx(2.262, abs=5e-4)
    #read at step 30: R / n = 3.2 / 3 = 1.067, decayed uses 0.95^20 + 0.95^18 + 0.95^10 = 1.354
    assert behaviour["decayed_uses"] * 0.95 ** 10 == pytest.approx(0.95 ** 20 + 0.95 ** 18 + 0.95 ** 10)
    assert nm.fitness(behaviour, 30) == pytest.approx(1.445, abs=5e-4)
    assert nm.fitness(behaviour, 30) == pytest.approx(round(3.2 / 3 * (0.95 ** 20 + 0.95 ** 18 + 0.95 ** 10), 4), abs=1e-4)


@pytest.mark.parametrize("steps,rewards,decayed,fitness", [
    ([10, 12, 20], [1.2, 1.2, 0.8], 1.354, 1.445),     # the example
    ([1, 2, 3], [1.2, 1.2, 0.8], 0.714, 0.762),        # the same three uses, early
    ([29], [1.2], 0.950, 1.140),                       # used once, recently
])
def test_the_plans_comparison_table_at_step_30(steps, rewards, decayed, fitness):
    nm = make_norms_module()
    behaviour = uses(nm, steps, rewards)
    assert behaviour["decayed_uses"] * 0.95 ** (30 - behaviour["last_used"]) == pytest.approx(decayed, abs=5e-4)
    assert nm.fitness(behaviour, 30) == pytest.approx(fitness, abs=5e-4)


def test_the_early_behaviour_ranks_lowest_at_step_30():
    nm = make_norms_module()
    example = uses(nm, [10, 12, 20], [1.2, 1.2, 0.8], key="IF,example")
    early = uses(nm, [1, 2, 3], [1.2, 1.2, 0.8], key="IF,early")
    recent = uses(nm, [29], [1.2], key="IF,recent")
    assert nm.fitness(early, 30) < nm.fitness(recent, 30) < nm.fitness(example, 30)


def test_a_behaviour_used_every_step_does_not_decay():
    nm = make_norms_module()
    #read on the step of each use, fitness never falls; it tends to the mean reward times 1 / (1 - λ) = 20 uses, and stays bounded
    readings = []
    for day in range(1, 301):
        behaviour = uses(nm, [day], [0.5])
        readings.append(nm.fitness(behaviour, day))
    assert all(later >= earlier for earlier, later in zip(readings, readings[1:]))
    assert readings[-1] <= 0.5 * 20
    assert behaviour["decayed_uses"] == pytest.approx(1 / (1 - 0.95), rel=1e-6)
    assert nm.fitness(behaviour, 300) == pytest.approx(0.5 * 20, rel=1e-4)
    #read a step later, as the model does after incrementing its day, it carries one factor of λ
    assert nm.fitness(behaviour, 301) == pytest.approx(0.95 * 0.5 * 20, rel=1e-4)


def test_a_behaviour_used_once_decays_from_its_use():
    nm = make_norms_module()
    behaviour = uses(nm, [5], [2.0])
    assert [nm.fitness(behaviour, day) for day in [5, 6, 15]] == [2.0, round(2.0 * 0.95, 4), round(2.0 * 0.95 ** 10, 4)]


def test_a_sanctioned_behaviour_has_negative_fitness():
    nm = make_norms_module()
    assert nm.fitness(uses(nm, [1, 2], [-1.0, 0.2]), 2) < 0


def test_lambda_comes_from_the_config():
    nm = make_norms_module(config=NormsConfig(decay_rate=0.99))
    behaviour = uses(nm, [10, 20], [1.0, 1.0])
    assert nm.fitness(behaviour, 30) == pytest.approx(0.99 ** 20 + 0.99 ** 10, abs=1e-4)


# --- clipping: the fittest n_max_behaviours at fitness(b, day), every clipping_frequency steps ---

def test_clip_behaviour_base_noop_when_under_limit():
    nm = make_norms_module(config=NormsConfig(n_max_behaviours=10))
    uses(nm, [1], [1.0])
    nm._clip_behaviour_base(day=10, episode=1)
    assert len(nm.behaviour_base) == 1
    assert nm.behaviours_clipped == 0


def test_clipping_keeps_the_fittest_and_counts_the_rest():
    nm = make_norms_module(config=NormsConfig(n_max_behaviours=3))
    #fitness at step 10, not reward alone: "old" earned the most per use but was used long ago
    uses(nm, [1], [9.0], key="IF,old")              # 9 * 0.95^9 = 5.67
    uses(nm, [9], [5.0], key="IF,recent")            # 5 * 0.95   = 4.75
    uses(nm, [7, 8, 9], [2.0] * 3, key="IF,often")   # 2 * (0.95^3 + 0.95^2 + 0.95) = 5.42
    uses(nm, [9], [1.0], key="IF,poor")              # 0.95
    uses(nm, [2], [7.0], key="IF,faded")             # 7 * 0.95^8 = 4.64
    nm._clip_behaviour_base(day=10, episode=1)
    assert list(nm.behaviour_base) == ["IF,old,THEN,move", "IF,often,THEN,move", "IF,recent,THEN,move"]
    assert nm.behaviours_clipped == 2


def test_clipping_counts_add_up_over_the_episode_and_reset_with_it():
    nm = make_norms_module(config=NormsConfig(n_max_behaviours=1, clipping_frequency=10))
    uses(nm, [1, 10], [1.0, 5.0], key="IF,a")
    nm.update_behaviour_base("IF,b", "move", 1.0, day=10, episode=1)   # day 10: clipped at once
    assert list(nm.behaviour_base) == ["IF,a,THEN,move"] and nm.behaviours_clipped == 1
    uses(nm, [15, 20], [9.0, 9.0], key="IF,c")       # day 15: no clip; day 20: a is clipped
    assert list(nm.behaviour_base) == ["IF,c,THEN,move"] and nm.behaviours_clipped == 2
    nm.reset()
    assert nm.behaviour_base == {} and nm.behaviours_clipped == 0


def test_clipping_happens_only_every_clipping_frequency_steps():
    nm = make_norms_module(config=NormsConfig(n_max_behaviours=1, clipping_frequency=10))
    for day, key in enumerate(["IF,a", "IF,b", "IF,c"], start=7):
        uses(nm, [day], [1.0], key=key)
    assert len(nm.behaviour_base) == 3 and nm.behaviours_clipped == 0


def test_clipping_ties_keep_the_order_behaviours_entered_the_base():
    nm = make_norms_module(config=NormsConfig(n_max_behaviours=2))
    for key in ["IF,c", "IF,a", "IF,b"]:
        uses(nm, [9], [1.0], key=key)
    nm._clip_behaviour_base(day=10, episode=1)
    assert list(nm.behaviour_base) == ["IF,c,THEN,move", "IF,a,THEN,move"]


# --- holding: min_uses uses (the sensitivity check's 2) ---

def test_a_behaviour_is_held_after_min_uses_uses():
    once = make_norms_module()
    twice = make_norms_module(config=NormsConfig(min_uses=2))
    for nm in [once, twice]:
        uses(nm, [6], [1.0], key="IF,once")
        uses(nm, [6, 7], [1.0, 1.0], key="IF,twice")
    assert [name for name, _ in once.held_behaviours()] == ["IF,once,THEN,move", "IF,twice,THEN,move"]
    assert [name for name, _ in twice.held_behaviours()] == ["IF,twice,THEN,move"]


def test_only_uses_after_the_burn_in_count_towards_holding():
    #days count from 0, so the episode's first 3 steps are days 0 to 2 and its fourth is day 3
    for min_uses, expected in [(1, ["IF,step 4,THEN,move", "IF,both,THEN,move", "IF,after,THEN,move"]), (2, ["IF,after,THEN,move"])]:
        nm = make_norms_module(config=NormsConfig(min_uses=min_uses))
        uses(nm, [0, 2], [1.0, 1.0], key="IF,before")
        uses(nm, [3], [1.0], key="IF,step 4")
        uses(nm, [0, 2, 3], [1.0] * 3, key="IF,both")
        uses(nm, [3, 9], [1.0, 1.0], key="IF,after")
        assert [name for name, _ in nm.held_behaviours()] == expected
        #the burn-in's uses are recorded all the same
        assert nm.behaviour_base["IF,before,THEN,move"]["numerosity"] == 2
    nm = make_norms_module(config=NormsConfig(norm_burn_in_days=0))
    uses(nm, [0], [1.0])
    assert len(nm.held_behaviours()) == 1


# --- active holding: used within the last hold_window steps ---

def test_active_holding_lasts_the_window_from_each_use():
    nm = make_norms_module(config=NormsConfig(hold_window=3))
    behaviour = uses(nm, [10], [1.0])
    assert [nm.actively_held(behaviour, day) for day in [10, 12, 13]] == [True, True, False]
    assert [nm.steps_held_at(behaviour, day) for day in [10, 11, 12, 13, 50]] == [1, 2, 3, 3, 3]
    #used again after a gap: 10-12, then from 20; used within the window, the overlap counts once
    uses(nm, [20, 21], [1.0, 1.0])
    assert [nm.steps_held_at(behaviour, day) for day in [21, 23, 30]] == [5, 7, 7]


def test_steps_held_is_the_number_of_steps_actively_held():
    rng = random.Random(11)
    for window in [1, 4, 14]:
        nm = make_norms_module(config=NormsConfig(hold_window=window))
        used = []
        for day in range(120):
            if rng.random() < 0.12:
                used.append(day)
                uses(nm, [day], [1.0])
            if used:
                held = sum(any(0 <= step - use < window for use in used) for step in range(day + 1))
                assert nm.steps_held_at(nm.behaviour_base["IF,a,THEN,move"], day) == held


def test_the_antecedents_labels_are_kept_beside_its_string(tmp_path):
    nm = artefact_module(tmp_path)
    antecedent = nm.get_antecedent(observation=[0.8, 2, 12, 0, 0, 1, 0], society_well_being=reading([3, 12, 7, 1], own_index=1))
    #a label with a comma in it stays one label
    assert nm.antecedent_labels[antecedent][1] == "distance to berry 0 (no berry path, or at a berry)"
    assert len(nm.antecedent_labels[antecedent]) == len(ARTEFACT["features"])
    legacy = make_norms_module()
    assert legacy.antecedent_labels[legacy.get_antecedent([0, 0.5, [5]])] == ["no berries", "low health", "low days"]


# --- the norms config ---

def test_the_default_config_is_the_legacy_antecedent_with_lambda_0_95():
    nm = make_norms_module()
    assert nm.legacy_antecedent
    assert (nm.norm_decay_rate, nm.max_norms, nm.norm_clipping_frequency, nm.min_uses) == (0.95, 100, 10, 1)
    assert (nm.norm_burn_in_days, nm.hold_window) == (3, 14)


def test_a_config_file_sets_every_setting_and_refuses_unknown_ones(tmp_path):
    path = tmp_path / "norms.yaml"
    path.write_text("decay_rate: 0.99\nn_max_behaviours: 200\nclipping_frequency: 5\nmin_uses: 2\n")
    assert norms_config.load(str(path)) == NormsConfig(decay_rate=0.99, n_max_behaviours=200, clipping_frequency=5, min_uses=2)
    path.write_text("decay: 0.99\n")
    with pytest.raises(NormsConfigError, match="unknown settings"):
        norms_config.load(str(path))


@pytest.mark.parametrize("settings", [{"decay_rate": 0}, {"decay_rate": 1.5}, {"n_max_behaviours": 0}, {"min_uses": 1.5},
                                      {"clipping_frequency": True}, {"antecedent": ""}, {"norm_burn_in_days": -1}, {"hold_window": 0}])
def test_impossible_settings_are_refused(settings):
    with pytest.raises(NormsConfigError):
        NormsConfig(**settings)


# --- the antecedent from an artefact (a hand-made antecedent.json, in Phase 1's format) ---

#4 agents observing 7 features: health, berries, days left, distance to berry, then three columns standing for a one-hot group. Well-being
#boundaries 5 and 10, shared by own well-being and the summaries of the others'
WELL_BEING = {"boundaries": [5.0, 10.0]}
ARTEFACT = {
    "format": "priene_antecedent", "version": 1, "environment": "harvest", "num_agents": 4, "observation_size": 7,
    "well_being_boundaries": [5.0, 10.0],
    "features": [
        {"name": "berries", "kind": "scalar", "display": "berries", "source": {"observation": 1}, "special": [],
         "boundaries": [1.0, 3.0], "labels": ["low berries", "medium berries", "high berries"],
         "vocabulary": ["high berries", "low berries", "medium berries"]},
        {"name": "distance_to_berry", "kind": "scalar", "display": "distance to berry", "source": {"observation": 3},
         "special": [{"indices": [3], "values": [0.0], "label": "distance to berry 0 (no berry path, or at a berry)"}],
         "boundaries": [2.0, 5.0], "labels": ["low distance to berry", "medium distance to berry", "high distance to berry"],
         "vocabulary": ["distance to berry 0 (no berry path, or at a berry)", "high distance to berry", "low distance to berry",
                        "medium distance to berry"]},
        {"name": "facing", "kind": "one_hot", "display": "facing", "source": {"observation": [4, 5, 6]},
         "labels": ["facing n", "facing e", "facing s"], "vocabulary": ["facing e", "facing n", "facing s"]},
        {"name": "own_well_being", "kind": "own_well_being", "display": "own well-being", "source": {"well_being": "own"}, **WELL_BEING,
         "labels": ["low own well-being", "medium own well-being", "high own well-being"],
         "vocabulary": ["high own well-being", "low own well-being", "medium own well-being"]},
        *[{"name": f"{reduce}_other_well_being", "kind": "summary", "display": f"{reduce} other well-being",
           "source": {"well_being": "others"}, "reduce": reduce, "empty_label": f"no living others ({reduce} other well-being)", **WELL_BEING,
           "labels": [f"{level} {reduce} other well-being" for level in ["low", "medium", "high"]],
           "vocabulary": sorted([f"{level} {reduce} other well-being" for level in ["low", "medium", "high"]]
                                + [f"no living others ({reduce} other well-being)"])}
          for reduce in ["min", "mean", "max"]],
        {"name": "others_low_well_being", "kind": "summary", "display": "others with low well-being", "source": {"well_being": "others"},
         "reduce": "count_low", "empty_label": "no living others (others with low well-being)", **WELL_BEING,
         "vocabulary": [f"others with low well-being {n}" for n in range(4)]},
    ],
}


def write_artefact(tmp_path, record=ARTEFACT):
    path = tmp_path / "antecedent.json"
    path.write_text(json.dumps(record, indent=2))
    return str(path)


def artefact_module(tmp_path, **settings):
    path = write_artefact(tmp_path)
    config = NormsConfig(antecedent=path, **settings)
    return NormsModule(1, [], [], config, config.load_antecedent(4, 7))


def reading(vector, own_index):
    return SocietyWellBeing(np.array(vector, dtype=float), own_index, 4)


def test_the_artefacts_antecedent_labels_every_kind(tmp_path):
    nm = artefact_module(tmp_path)
    #own 12 (high); living others 3, 7 and 1: min 1 and mean 3.67 low, max 7 medium, two below the low boundary of 5
    antecedent = nm.get_antecedent(observation=[0.8, 2, 12, 0, 0, 1, 0], society_well_being=reading([3, 12, 7, 1], own_index=1))
    assert antecedent == ("IF,medium berries,distance to berry 0 (no berry path, or at a berry),facing e,high own well-being,"
                          "low min other well-being,low mean other well-being,medium max other well-being,others with low well-being 2")
    #the same string as the artefact's own code gives (the code the selection scored it with)
    assert antecedent == Antecedent(ARTEFACT).string([0.8, 2, 12, 0, 0, 1, 0], reading([3, 12, 7, 1], own_index=1))


def test_the_artefacts_antecedent_ignores_the_others_order(tmp_path):
    nm = artefact_module(tmp_path)
    observation = [0.8, 4, 12, 3, 1, 0, 0]
    strings = {nm.get_antecedent(observation=observation, society_well_being=reading(vector, own))
               for vector, own in [([6, 3, 7, 11], 0), ([3, 6, 11, 7], 1), ([11, 7, 3, 6], 3)]}
    assert strings == {"IF,high berries,medium distance to berry,facing n,medium own well-being,low min other well-being,"
                       "medium mean other well-being,high max other well-being,others with low well-being 1"}


def test_with_no_living_others_each_summary_says_so_by_name(tmp_path):
    nm = artefact_module(tmp_path)
    antecedent = nm.get_antecedent(observation=[0.8, 0, 2, 1, 0, 0, 1], society_well_being=reading([2], own_index=0))
    assert antecedent.split(",")[5:] == ["no living others (min other well-being)", "no living others (mean other well-being)",
                                         "no living others (max other well-being)", "others with low well-being 0"]


def test_the_artefacts_antecedent_needs_the_observation_and_well_being(tmp_path):
    with pytest.raises(ValueError, match="observation"):
        artefact_module(tmp_path).get_antecedent([1, 2, 3])


def test_an_artefact_for_another_run_or_with_another_hash_is_refused(tmp_path):
    path = write_artefact(tmp_path)
    with pytest.raises(NormsConfigError, match="fitted for 4 agents observing 7"):
        NormsConfig(antecedent=path).load_antecedent(4, 8)
    with pytest.raises(NormsConfigError, match="SHA-256"):
        NormsConfig(antecedent=path, antecedent_sha256="0" * 64).load_antecedent(4, 7)
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert NormsConfig(antecedent=path, antecedent_sha256=digest).load_antecedent(4, 7).features[0]["name"] == "berries"
    assert NormsConfig(antecedent=path).record()["antecedent_sha256"] == digest


def test_the_module_takes_an_artefact_exactly_when_the_config_names_one(tmp_path):
    path = write_artefact(tmp_path)
    with pytest.raises(ValueError):
        NormsModule(1, [], [], NormsConfig(antecedent=path))
    with pytest.raises(ValueError):
        NormsModule(1, [], [], NormsConfig(), Antecedent(ARTEFACT))


# --- legacy mode: the same strings as the code before the norms analysis ---

def legacy_get_antecedent(antecedent_features, feature_values):
    """NormsModule.get_antecedent and _bucket as they were before the norms analysis (commit adad32e7), verbatim but for self"""
    def bucket(value, spec):
        zero_label = spec.get("zero_label")
        if zero_label is not None and value == 0:
            return zero_label
        for boundary, label in zip(spec["boundaries"], spec["labels"]):
            if value < boundary:
                return label
        return spec["labels"][-1]
    view = ["IF"]
    for spec, value in zip(antecedent_features, feature_values):
        if spec.get("repeated"):
            for v in value:
                view.append(bucket(v, spec))
        else:
            view.append(bucket(value, spec))
    return ",".join(view)


def test_legacy_mode_gives_the_same_strings_as_before_on_random_states():
    rng = random.Random(0)
    for _ in range(500):
        specs, values = [], []
        for i in range(rng.randint(0, 5)):
            boundaries = sorted(rng.sample([0, 0.5, 1, 2, 3, 5, 10], rng.randint(1, 3)))
            spec = {"boundaries": boundaries, "labels": [f"f{i} b{k}" for k in range(len(boundaries) + 1)]}
            if rng.random() < 0.3:
                spec["zero_label"] = f"f{i} zero"
            if rng.random() < 0.3:
                spec["repeated"] = True
                values.append([rng.choice([0, 0.5, 1, 2, 4, 7, 12]) for _ in range(rng.randint(0, 3))])
            else:
                values.append(rng.choice([0, 0.5, 1, 2, 4, 7, 12]))
            specs.append(spec)
        nm = NormsModule(1, specs, [])
        assert nm.get_antecedent(values) == legacy_get_antecedent(specs, values)


def recording(nm):
    """Wrap nm.get_antecedent to record (legacy values, string) of every call"""
    calls, original = [], nm.get_antecedent

    def get_antecedent(feature_values=None, **reading):
        result = original(feature_values, **reading)
        calls.append((feature_values, result))
        return result
    nm.get_antecedent = get_antecedent
    return calls


# --- through the models: the run's norms config reaches every agent's NormsModule ---

@pytest.fixture
def in_tmp_dir(tmp_path, monkeypatch):
    """The models write to the relative path data/results/current_run: keep that inside tmp_path"""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def harvest_model(tmp_path, filepath="norms"):
    from tests.conftest import _build
    return _build("basic", "homogeneous", 12, "utilitarian", True, str(tmp_path / "ckpt") + "/", False, True, filepath, 3, 8)


def fruit_market_model(filepath="fm_norms"):
    from src.fruit_market.model import FruitMarketModel
    from tests.fruit_market.fruit_market_stand_in import StandInBackend
    roles = ["apple_farmer", "apple_farmer", "banana_farmer", "banana_farmer"]
    return FruitMarketModel("homogeneous", len(roles), "utilitarian", 2, 8, True, "checkpoints/", False, True, filepath=filepath, seed=7,
                            backend=StandInBackend(roles))


def learning_agents(model):
    return [a for a in model.schedule.agents if a.agent_type != "berry"]


def run_steps(model, steps):
    for _ in range(steps):
        model.step()


@pytest.mark.parametrize("build", [harvest_model, fruit_market_model])
def test_the_legacy_antecedent_in_a_run_is_the_same_as_before(in_tmp_dir, build):
    model = build(in_tmp_dir) if build is harvest_model else build()
    records = {agent.unique_id: (agent, recording(agent.norms_module)) for agent in learning_agents(model)}
    run_steps(model, 6)
    checked = 0
    for agent, calls in records.values():
        for values, result in calls:
            assert result == legacy_get_antecedent(agent._antecedent_features(), values)
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("environment", ["harvest", "fruit_market"])
def test_an_artefact_config_gives_every_agent_the_artefacts_antecedent(in_tmp_dir, monkeypatch, environment):
    from src.society_model import SocietyModel
    build = (lambda filepath: harvest_model(in_tmp_dir, filepath)) if environment == "harvest" else fruit_market_model
    #a model of its own name only to read the observation size: a run's per-episode norms file is never overwritten
    observation_size = learning_agents(build("probe"))[0].n_features
    path = write_artefact(in_tmp_dir, {**ARTEFACT, "environment": environment, "observation_size": observation_size})
    monkeypatch.setattr(SocietyModel, "norms_config", NormsConfig(antecedent=path, decay_rate=0.9))
    model = build("norms")
    agents = learning_agents(model)
    assert all(not a.norms_module.legacy_antecedent and a.norms_module.norm_decay_rate == 0.9 for a in agents)
    records = [(agent, recording(agent.norms_module)) for agent in agents]
    run_steps(model, 6)
    for agent, calls in records:
        assert calls and all(values is None for values, _ in calls)
        for name in agent.norms_module.behaviour_base:
            antecedent = name.split(",THEN,")[0]
            assert antecedent in {result for _, result in calls}
            assert "own well-being" in antecedent and "others with low well-being" in antecedent


def test_an_artefact_for_another_number_of_agents_is_refused_when_agents_are_built(in_tmp_dir, monkeypatch):
    from src.society_model import SocietyModel
    path = write_artefact(in_tmp_dir, {**ARTEFACT, "num_agents": 5,
                                       "features": [f for f in ARTEFACT["features"] if f["name"] != "others_low_well_being"]})
    monkeypatch.setattr(SocietyModel, "norms_config", NormsConfig(antecedent=path))
    with pytest.raises(NormsConfigError, match="fitted for 5 agents"):
        harvest_model(in_tmp_dir)


@pytest.mark.parametrize("min_uses,emerged", [(1, True), (2, False)])
def test_only_held_behaviours_count_towards_adoption(in_tmp_dir, monkeypatch, min_uses, emerged):
    from src.society_model import SocietyModel
    monkeypatch.setattr(SocietyModel, "norms_config", NormsConfig(min_uses=min_uses))
    model = harvest_model(in_tmp_dir)
    model.day = 7
    for agent in learning_agents(model):
        agent.norms_module.reset()
        agent.norms_module.update_behaviour_base("IF,x", "eat", 1.0, day=6, episode=1)
    model._check_emerged_norms()
    assert ("IF,x,THEN,eat" in model.emerged_norms) == emerged
    if emerged:
        #fitness read at the model's day 7, a step after the use: 1.0 * 0.95 per holder
        assert model.emerged_norms["IF,x,THEN,eat"]["fitness"] == pytest.approx(0.95 * len(learning_agents(model)))
