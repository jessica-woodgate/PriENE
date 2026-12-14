"""
Fruit Market's antecedent schema (docs/norms_analysis.md, Step 1A): which of its observation's features (features.FEATURE_NAMES) can be in
the norms' antecedent, and what kind each is, by name (indices come from features.FEATURE_INDEX). Everything else about choosing the
antecedent is shared (src/antecedent.py, src/data_analysis/antecedent_selection.py).

The observation's others' well-being (scaled and clipped) is not a candidate: own well-being and the summaries of the others' come from the
ethics vector, unscaled (src/antecedent.py; docs/norms_analysis.md, Well-being scale). Nobody dies, so the number of dead others isn't one.
"""
from .features import FEATURE_INDEX, FEATURE_NAMES

ENVIRONMENT = "fruit_market"
SCALARS = ["hunger", "hungry_time", "stamina", "own_fruit", "other_fruit", "offer_own", "offer_other", "compatible_offers_nearby",
           "hungry_players_nearby"]
BINARY = ["role", "ready_to_shoot", "on_river", "river_ahead", "held"]
#features.observation: role is 1 for an apple farmer
BINARY_LABELS = {"role": ["banana farmer", "apple farmer"], "ready_to_shoot": ["not ready to shoot", "ready to shoot"],
                 "on_river": ["not on river", "on river"], "river_ahead": ["no river ahead", "river ahead"], "held": ["not held", "held"]}
ONE_HOT = {"facing": ["facing_n", "facing_e", "facing_s", "facing_w"]}
#each target's [distance, forward, right] (features._target_features)
TARGETS = ["own_tree", "other_tree", "partner"]
#features._target_features: [1, 0, 0] when no target is in sight, [0, 0, 0] at it
TARGET_SPECIAL_VALUES = [[[1.0, 0.0, 0.0], "{feature}: none"], [[0.0, 0.0, 0.0], "{feature}: at it"]]


def schema(num_agents, observation_size):
    """The schema for a run with num_agents players (their observation has observation_size features)"""
    if observation_size != len(FEATURE_NAMES) + num_agents - 1:
        raise ValueError(f"a Fruit Market observation of {observation_size} features, where {num_agents} players have "
                         f"{len(FEATURE_NAMES) + num_agents - 1}")
    return {
        "environment": ENVIRONMENT,
        "scalars": {name: FEATURE_INDEX[name] for name in SCALARS},
        "binary": {name: FEATURE_INDEX[name] for name in BINARY},
        "binary_labels": BINARY_LABELS,
        "one_hot": {name: {column: FEATURE_INDEX[column] for column in columns} for name, columns in ONE_HOT.items()},
        "targets": {name: [FEATURE_INDEX[f"{name}_{part}"] for part in ("distance", "forward", "right")] for name in TARGETS},
        "target_special_values": TARGET_SPECIAL_VALUES,
        "well_being": True,
        "dead_others": False,
        #the observation has no own well-being; each other player's follows FEATURE_NAMES, in index order, scaled and clipped to [-1, 1]
        "observation_well_being": {"own": None, "others": list(range(len(FEATURE_NAMES), observation_size)), "clip": 1.0},
    }
