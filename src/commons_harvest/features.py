"""
Scalar observations for Commons Harvest agents (docs/commons_harvest_design.md §4), computed from a CommonsHarvestState. Directions are
egocentric, (forward, right) as the player faces. With the view observation, the apples, players and patches seen are only those in the
player's view (the avatar's 5 cells to each side, 9 ahead and 1 behind); a patch with no cell in view shows 0.
"""
from . import substrate as ch
from .well_being import scaled
from ..melting_pot import geometry

OBSERVATION_MODES = ["global", "view"]
NUM_PATCHES = 6
#steps since the player last ate, over this many, clipped to 1
HUNGRY_TIME_SCALE = 100
#players within this many cells (Euclidean) count as nearby
NEARBY_RADIUS = 3
#live apples within the regrowth radius past which regrowth is no faster (REGROWTH_PROBABILITIES' last entry)
DENSE = 3

FEATURE_NAMES = (["facing_n", "facing_e", "facing_s", "facing_w", "ready_to_shoot", "zapped_out", "steps_since_apple",
                  "apple_distance", "apple_forward", "apple_right", "apple_neighbours", "apple_last_in_patch"]
                 + [f"patch_{i}" for i in range(NUM_PATCHES)]
                 + ["stock", "player_distance", "player_forward", "player_right", "players_in_zap_range", "players_nearby"])
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def observation_size(num_players):
    return len(FEATURE_NAMES) + num_players - 1


class Map:
    """A substrate's apple cells and patches, and each cell's patch and regrowth neighbourhood, worked out once"""
    def __init__(self, substrate):
        self.substrate = substrate
        self.cells = ch.apple_cells(substrate)
        self.patches = ch.patches(substrate)
        self.patch_of = {cell: p for p, patch in enumerate(self.patches) for cell in patch}
        self.neighbourhood = {cell: ch.neighbours(cell, self.cells) for cell in self.cells}
        self.zapper = ch.ZAPPER[substrate]


_MAPS = {}


def map_of(substrate):
    if substrate not in _MAPS:
        _MAPS[substrate] = Map(substrate)
    return _MAPS[substrate]


def live_neighbours(m, apples, cell):
    return sum(1 for c in m.neighbourhood[cell] if c in apples)


def last_in_patch(m, apples, cell):
    """Whether cell's apple is its patch's last live one (eating it leaves the patch unable to regrow)"""
    return all(c == cell or c not in apples for c in m.patches[m.patch_of[cell]])


def in_zap_range(m, player, other):
    """Whether other stands in player's beam: up to beamLength ahead, within beamRadius to each side (walls aren't considered)"""
    forward, right = geometry.egocentric((other.position[0] - player.position[0], other.position[1] - player.position[1]), player.orientation)
    return 1 <= forward <= m.zapper["beamLength"] and abs(right) <= m.zapper["beamRadius"]


def in_play(state, index):
    """The other players in the game (not zapped out)"""
    return [p for p in state.players if p.index != index and not p.zapped_out]


def observation(state, index, others_well_being, steps_since_apple, substrate, view_limited=False, well_being_mode="wealth"):
    """
    Player index's observation: FEATURE_NAMES, then each other player's well-being in index order (scaled.)
    steps_since_apple -- steps since the player last ate (since the episode began if it hasn't)
    """
    m = map_of(substrate)
    me = state.players[index]
    view = ch.VIEW if view_limited else None

    def seen(cell):
        return view is None or geometry.in_view(me.position, me.orientation, cell, view)
    facing = [0.0] * 4
    facing[me.orientation] = 1.0
    apples = [cell for cell in m.cells if cell in state.apples and seen(cell)]
    target = geometry.target_features(me.position, me.orientation, apples, ch.MAX_DISTANCE)
    found = geometry.nearest(me.position, apples)
    neighbours = min(live_neighbours(m, state.apples, found[1]), DENSE) / DENSE if found else 0.0
    last = float(last_in_patch(m, state.apples, found[1])) if found else 0.0
    patch_values = []
    for patch in m.patches:
        visible = [cell for cell in patch if seen(cell)]
        patch_values.append(sum(cell in state.apples for cell in visible) / len(visible) if visible else 0.0)
    visible_cells = [cell for cell in m.cells if seen(cell)]
    stock = sum(cell in state.apples for cell in visible_cells) / len(visible_cells) if visible_cells else 0.0
    others = [p for p in in_play(state, index) if seen(p.position)]
    player = geometry.target_features(me.position, me.orientation, [p.position for p in others], ch.MAX_DISTANCE)
    denominator = max(len(state.players) - 1, 1)
    in_range = sum(in_zap_range(m, me, p) for p in others) / denominator
    nearby = sum(geometry.within_radius(me.position, p.position, NEARBY_RADIUS) for p in others) / denominator
    features = (facing + [me.ready_to_shoot, float(me.zapped_out > 0), min(steps_since_apple / HUNGRY_TIME_SCALE, 1.0)]
                + target + [neighbours, last] + patch_values + [stock] + player + [in_range, nearby])
    return features + [scaled(well_being_mode, w) for w in others_well_being]
