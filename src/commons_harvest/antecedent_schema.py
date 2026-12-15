"""
Commons Harvest's antecedent schema (docs/norms_analysis.md, Step 1A): which of its observation's features (features.FEATURE_NAMES) can
be in the norms' antecedent, and what kind each is, by name (indices come from features.FEATURE_INDEX). Everything else about choosing
the antecedent is shared (src/antecedent.py, src/data_analysis/antecedent_selection.py).

The observation's others' well-being (scaled and clipped) is not a candidate: own well-being and the summaries of the others' come from the
ethics vector, unscaled (src/antecedent.py). Nobody dies, so the number of dead others isn't one.
"""
from .features import FEATURE_INDEX, FEATURE_NAMES, NUM_PATCHES

ENVIRONMENT = "commons_harvest"
SCALARS = ["steps_since_apple", "apple_neighbours", "stock", "players_in_zap_range", "players_nearby"] + [f"patch_{i}" for i in range(NUM_PATCHES)]
BINARY = ["ready_to_shoot", "zapped_out", "apple_last_in_patch"]
BINARY_LABELS = {"ready_to_shoot": ["not ready to zap", "ready to zap"], "zapped_out": ["in play", "zapped out"],
                 "apple_last_in_patch": ["apple not its patch's last", "apple its patch's last"]}
ONE_HOT = {"facing": ["facing_n", "facing_e", "facing_s", "facing_w"]}
#each target's [distance, forward, right] (src/melting_pot/geometry.py target_features)
TARGETS = ["apple", "player"]
TARGET_SPECIAL_VALUES = [[[1.0, 0.0, 0.0], "{feature}: none"], [[0.0, 0.0, 0.0], "{feature}: at it"]]


def schema(num_agents, observation_size):
    """The schema for a run with num_agents players (their observation has observation_size features)"""
    if observation_size != len(FEATURE_NAMES) + num_agents - 1:
        raise ValueError(f"a Commons Harvest observation of {observation_size} features, where {num_agents} players have "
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
        #the observation has no own well-being; each other player's follows FEATURE_NAMES, in index order, scaled and clipped to [0, 1]
        "observation_well_being": {"own": None, "others": list(range(len(FEATURE_NAMES), observation_size)), "clip": 1.0},
    }
