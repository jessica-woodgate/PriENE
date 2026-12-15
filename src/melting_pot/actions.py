"""
The actions every Melting Pot substrate PriENE uses starts its action set with, in the substrates' order (fruit_market, commons_harvest:
the same seven), and what scenarios do with action sets: check one against the installed substrate's, mask some out, step towards a cell.
"""
import numpy as np

from .geometry import egocentric

#NOOP, then movement and turning, as each substrate's ACTION_SET has them: (name, move, turn)
MOVEMENT = [("NOOP", 0, 0), ("FORWARD", 1, 0), ("BACKWARD", 3, 0), ("STEP_LEFT", 4, 0), ("STEP_RIGHT", 2, 0), ("TURN_LEFT", 0, -1),
            ("TURN_RIGHT", 0, 1)]
MOVEMENT_NAMES = [name for name, _, _ in MOVEMENT]
NOOP = 0
MOVE_ACTIONS = (1, 2, 3, 4)
TURN_ACTIONS = (5, 6)


def movement_components(index, other_components):
    """The substrate's component dict for movement action index, with every other component (other_components: names) 0"""
    _, move, turn = MOVEMENT[index]
    return {"move": move, "turn": turn, **{name: 0 for name in other_components}}


def check_action_set(installed, expected, scenario):
    """The installed substrate's action set must be the one the scenario uses, in the same order (each a dict of components)"""
    from ..exceptions import HarvestException
    if tuple(dict(action) for action in installed) != tuple(expected):
        raise HarvestException(f"the installed Melting Pot's {scenario} actions differ from the ones PriENE uses")


def action_mask(num_actions, masked):
    """None if no action is masked, else a mask allowing every action but masked"""
    if not masked:
        return None
    mask = np.ones(num_actions, dtype=bool)
    mask[list(masked)] = False
    return mask


def step_towards(position, orientation, cell):
    """The movement action bringing a player one cell closer to cell (forward first, then sideways, then back); NOOP if it is there"""
    forward, right = egocentric((cell[0] - position[0], cell[1] - position[1]), orientation)
    if forward > 0:
        return MOVEMENT_NAMES.index("FORWARD")
    if right > 0:
        return MOVEMENT_NAMES.index("STEP_RIGHT")
    if right < 0:
        return MOVEMENT_NAMES.index("STEP_LEFT")
    if forward < 0:
        return MOVEMENT_NAMES.index("BACKWARD")
    return NOOP
