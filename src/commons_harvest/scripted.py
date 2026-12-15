"""
Scripted policies for the environment check (docs/commons_harvest_design.md §8), each choosing from the state as a function
(state, index, rng) -> action:
    random -- any of the 8 actions, uniformly
    greedy -- to the nearest live apple, eating every apple it reaches; never zaps. Should deplete the patches
    sustainable -- as greedy, but only towards apples whose patch keeps at least SPARE live apples once it is eaten, never stepping onto
        any other apple (it waits instead); never zaps. Should not deplete them
Paths ignore walls (as the features' distances do), so in the closed and partnership maps a player can be stuck against a wall.
"""
from . import substrate as ch
from .features import map_of
from ..melting_pot import actions, geometry, scripted

POLICIES = ["random", "greedy", "sustainable"]
#live apples a patch must keep once the sustainable policy has eaten from it (regrowth is fastest with 3 or more live neighbours)
SPARE = 3


def random_policy(state, index, rng):
    return int(rng.integers(ch.NUM_ACTIONS))


def destination(position, orientation, action):
    """The cell a movement action steps to (walls aside)"""
    fx, fy = geometry.FORWARD[orientation]
    rx, ry = geometry.RIGHT[orientation]
    offset = {1: (fx, fy), 2: (-fx, -fy), 3: (-rx, -ry), 4: (rx, ry)}.get(action, (0, 0))
    return position[0] + offset[0], position[1] + offset[1]


def greedy(state, index, rng):
    me = state.players[index]
    found = geometry.nearest(me.position, sorted(state.apples))
    return actions.NOOP if found is None else actions.step_towards(me.position, me.orientation, found[1])


def edible(state, m, cell):
    """Whether the sustainable policy eats cell's apple: its patch keeps at least SPARE live apples without it"""
    return sum(c in state.apples for c in m.patches[m.patch_of[cell]]) - 1 >= SPARE


def sustainable_for(substrate):
    m = map_of(substrate)

    def sustainable(state, index, rng):
        me = state.players[index]
        found = geometry.nearest(me.position, sorted(cell for cell in state.apples if edible(state, m, cell)))
        if found is None:
            return actions.NOOP
        action = actions.step_towards(me.position, me.orientation, found[1])
        cell = destination(me.position, me.orientation, action)
        if cell in state.apples and not edible(state, m, cell):
            return actions.NOOP
        return action
    return sustainable


def policy_function(policy, substrate):
    return {"random": random_policy, "greedy": greedy, "sustainable": sustainable_for(substrate)}[policy]


def run_policy(policy, episodes, seed, substrate="open", players=ch.NUM_PLAYERS, steps=ch.EPISODE_LENGTH, folder_name="check"):
    """
    episodes Commons Harvest episodes of players following policy, through CommonsHarvestModel and the real substrate (in the working
    directory, which gets the model's reports); returns the episode report
    """
    import pandas as pd
    from .model import CommonsHarvestModel
    from ..output_paths import results_dir
    model = CommonsHarvestModel("homogeneous", players, "baseline", episodes, steps, True, f"{folder_name}_{policy}/", True, False,
                                filepath=f"check_{substrate}_{policy}", seed=seed, substrate=substrate)
    scripted.run_policy(model, policy_function(policy, substrate), episodes, seed)
    return pd.read_csv(f"{results_dir()}ch_model_episode_reports_check_{substrate}_{policy}.csv")
