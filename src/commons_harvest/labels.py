"""
Norm labels (docs/commons_harvest_design.md §6): what each step's primitive action did, as a higher-level behaviour, for the norms modules
only; agents never choose labels. Eating a patch's last apple and zapping a player are uncooperative (the first leaves the patch unable to
regrow, the second takes a player out of the game); a cooperative norm is a learned prohibition of either. No action is cooperative in
itself (restraint is not acting), so COOPERATIVE_NORM_LABELS is empty.
"""
from . import substrate as ch
from .features import map_of, last_in_patch
from ..melting_pot import geometry

NORM_LABELS = ["wait", "zapped out", "move", "turn", "approach apple", "eat apple", "eat last apple", "zap miss", "zap player"]
NORM_LABEL_INDEX = {label: i for i, label in enumerate(NORM_LABELS)}
COOPERATIVE_NORM_LABELS = frozenset()
UNCOOPERATIVE_NORM_LABELS = frozenset({"eat last apple", "zap player"})


def ate_last_apple(substrate, before, after, index):
    """Whether player index ate its patch's last live apple this step (the apple where it stands after the step)"""
    if after.eaten(index) <= 0:
        return False
    cell = after.players[index].position
    m = map_of(substrate)
    return cell in m.patch_of and cell in before.apples and last_in_patch(m, before.apples, cell)


def approached_apple(before, after, index):
    """Whether player index's move shortened its path to the nearest live apple, or its turn faced that apple more directly"""
    start, end = before.players[index], after.players[index]
    found = geometry.nearest(start.position, sorted(before.apples))
    if found is None or found[0] == 0:
        return False
    if end.position != start.position:
        return geometry.manhattan(end.position, found[1]) < found[0]
    if end.orientation != start.orientation:
        return geometry.facing_cosine(end.position, end.orientation, found[1]) > geometry.facing_cosine(start.position, start.orientation, found[1])
    return False


def norm_label(substrate, action, before, after, index):
    """The label of player index's step, from the state before it and after it"""
    if before.players[index].zapped_out:
        return "zapped out"
    if after.eaten(index) > 0:
        return "eat last apple" if ate_last_apple(substrate, before, after, index) else "eat apple"
    if action == ch.ZAP_ACTION:
        return "zap player" if after.zapped_by(index) else "zap miss"
    if action in ch.MOVE_ACTIONS or action in ch.TURN_ACTIONS:
        if approached_apple(before, after, index):
            return "approach apple"
        return "move" if action in ch.MOVE_ACTIONS else "turn"
    return "wait"
