"""
Scripted policies for the environment check (docs/learning_sweep.md §C.2): random, autarky (harvest and eat its own fruit) and trader
(harvest its own fruit, offer it 1:1 for the other, go to partners, eat the other fruit). Each chooses one of the substrate's 25
actions from the state the agents' observations are built from (features.py), so it also checks that a good policy can be computed from
what the agents observe.
"""
from . import substrate as fm
from .features import nearest, ripe_trees, partners
from ..melting_pot import actions, scripted

POLICIES = ["random", "autarky", "trader"]
#the fair 1:1 offer giving one of a player's own fruit for one of the other: (apple -1, banana +1) or (apple +1, banana -1)
FAIR_OFFER = {"apple": fm.FIRST_OFFER_ACTION + fm.OFFER_QUANTITIES.index((-1, 1)),
              "banana": fm.FIRST_OFFER_ACTION + fm.OFFER_QUANTITIES.index((1, -1))}
EAT = {fruit: action for action, fruit in fm.EAT_ACTIONS.items()}

def step_towards(player, cell):
    """
    The movement action bringing player one cell closer to cell (forward first, then sideways, then back); NOOP if it is there
    """
    return actions.step_towards(player.position, player.orientation, cell)

def _eat_when_hungry(player, prefer):
    if player.hunger < fm.HUNGER_LIMIT:
        return None
    for fruit in prefer:
        if player.held(fruit) > 0:
            return EAT[fruit]
    return None

def _harvest_own(state, player):
    found = nearest(player.position, ripe_trees(state.trees, player.own_fruit))
    return 0 if found is None else step_towards(player, found[1])

def autarky(state, index, rng):
    player = state.players[index]
    eat = _eat_when_hungry(player, [player.own_fruit, player.other_fruit])
    return eat if eat is not None else _harvest_own(state, player)

def trader(state, index, rng):
    player = state.players[index]
    eat = _eat_when_hungry(player, [player.other_fruit, player.own_fruit])
    if eat is not None:
        return eat
    if player.held(player.own_fruit) > 0 and player.held(player.other_fruit) == 0:
        offer = fm.offer_of(FAIR_OFFER[player.own_fruit])
        if tuple(player.offer) != offer:
            return FAIR_OFFER[player.own_fruit]
        found = nearest(player.position, [p.position for p in partners(state, index)])
        if found is not None:
            return step_towards(player, found[1])
    return _harvest_own(state, player)

def random_policy(state, index, rng):
    return int(rng.integers(fm.NUM_ACTIONS))

POLICY_FUNCTIONS = {"random": random_policy, "autarky": autarky, "trader": trader}

class ScriptedDecisions(scripted.ScriptedDecisions):
    """Stands in for an agent's DQNDecisionModule with the Fruit Market policy called policy (src/melting_pot/scripted.py)"""
    def __init__(self, policy, model, index, rng):
        super().__init__(POLICY_FUNCTIONS[policy], model, index, rng)

def run_policy(policy, episodes, seed, folder_name="check"):
    """
    episodes Fruit Market episodes of 16 players following policy, through FruitMarketModel and the real substrate (in the working
    directory, which gets the model's reports); returns the episode report
    """
    import pandas as pd
    from .model import FruitMarketModel
    model = FruitMarketModel("homogeneous", fm.NUM_PLAYERS, "baseline", episodes, fm.EPISODE_LENGTH, True, f"{folder_name}_{policy}/", True,
                             False, filepath=f"check_{policy}", seed=seed)
    scripted.run_policy(model, POLICY_FUNCTIONS[policy], episodes, seed)
    from ..output_paths import results_dir
    return pd.read_csv(f"{results_dir()}fm_model_episode_reports_check_{policy}.csv")
