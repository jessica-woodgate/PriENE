"""
The Commons Harvest substrate itself: Melting Pot's commons_harvest__open, __closed or __partnership, built exactly as Melting Pot builds
it (src/melting_pot/backend.py), with Melting Pot's own LocationObserver on each avatar for POSITION and ORIENTATION. Its state is read
from Melting Pot's own observations and events, with no Lua of PriENE's and no constant changed (docs/commons_harvest_design.md §2):
    apples -- WORLD.RGB: a live apple's cell has pixels of the apple's red, which no other sprite has. A zap beam covers a whole cell for
        the step it is fired, so a cell all beam yellow keeps the state it had, except that an apple a rewarded player stands on was eaten
    zaps -- Melting Pot's "zap" events (source, target; 1-based there)
    zapped out -- a zapped player is out for the Zapper's framesTillRespawn steps, counted here from its zap event
"""
import numpy as np

from . import substrate as ch
from .state import PlayerState, CommonsHarvestState, Zap
from ..melting_pot import backend as shared
from ..melting_pot import guard

SCENARIO = "commons_harvest"
INDIVIDUAL_OBSERVATIONS = ["READY_TO_SHOOT", "POSITION", "ORIENTATION"]
GLOBAL_OBSERVATIONS = ["WORLD.RGB"]
INSTALL_HINT = guard.install_hint(SCENARIO)


def apple_tiles(world, cells):
    """Each cell's pixels in WORLD.RGB, as (cells, SPRITE_SIZE * SPRITE_SIZE, 3)"""
    s = ch.SPRITE_SIZE
    return np.stack([world[y * s:(y + 1) * s, x * s:(x + 1) * s].reshape(-1, 3) for x, y in cells])


def read_apples(world, cells, previous, eaten_at):
    """
    The live apples in WORLD.RGB (world): cells showing the apple's red; a cell all beam yellow keeps its previous state (previous:
    the live apples before the step), unless a player was rewarded on it (eaten_at: the cells of players rewarded this step)
    """
    tiles = apple_tiles(world, cells)
    red = (tiles == ch.APPLE_RED).all(axis=2).any(axis=1)
    covered = (tiles == ch.BEAM_YELLOW).all(axis=2).all(axis=1)
    live = set()
    for cell, is_red, is_covered in zip(cells, red, covered):
        if is_red or (is_covered and cell in previous and cell not in eaten_at):
            live.add(cell)
    return live


def parse_zap(values):
    fields = shared.parse_event(values)
    return Zap(shared.number(fields, "source") - 1, shared.number(fields, "target") - 1)


class CommonsHarvestBackend(shared.SubstrateBackend):
    """
    Runs one Commons Harvest substrate for CommonsHarvestModel; reset and step return a CommonsHarvestState. backend_class(substrate)
    gives the class for a substrate
    """
    SCENARIO = SCENARIO
    ACTION_COMPONENTS = ch.ACTION_COMPONENTS
    INDIVIDUAL_OBSERVATIONS = INDIVIDUAL_OBSERVATIONS
    GLOBAL_OBSERVATIONS = GLOBAL_OBSERVATIONS
    SUBSTRATE = None

    def __init__(self, roles):
        super().__init__(roles)
        self.cells = ch.apple_cells(self.SUBSTRATE)
        self.respawn = ch.ZAPPER[self.SUBSTRATE]["framesTillRespawn"]
        self.start_episode()

    @classmethod
    def settings(cls, config, settings, roles):
        shared.add_location_observers(settings)

    def start_episode(self):
        self.apples = set(self.cells)
        self.out = [0] * len(self.roles)

    def state(self, timestep, events):
        rewards = [float(reward) for reward in timestep.reward]
        positions = [tuple(int(v) for v in np.asarray(obs["POSITION"])) for obs in timestep.observation]
        zaps = [parse_zap(values) for name, values in events if name == "zap"]
        self.out = [max(steps - 1, 0) for steps in self.out]
        for zap in zaps:
            self.out[zap.target] = self.respawn
        eaten_at = {position for position, reward in zip(positions, rewards) if reward > 0}
        self.apples = read_apples(np.asarray(timestep.observation[0]["WORLD.RGB"]), self.cells, self.apples, eaten_at)
        players = [PlayerState(i, positions[i], int(np.asarray(obs["ORIENTATION"]).item()), float(obs["READY_TO_SHOOT"]), self.out[i])
                   for i, obs in enumerate(timestep.observation)]
        return CommonsHarvestState(players, set(self.apples), zaps, rewards)


_CLASSES = {}


def backend_class(substrate):
    """The backend class for one of ch.SUBSTRATES ("open", "closed", "partnership")"""
    if substrate not in _CLASSES:
        _CLASSES[substrate] = type(f"CommonsHarvestBackend_{substrate}", (CommonsHarvestBackend,),
                                   {"SUBSTRATE_NAME": ch.SUBSTRATES[substrate], "SUBSTRATE": substrate})
    return _CLASSES[substrate]
