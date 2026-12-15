"""
The Fruit Market substrate itself: Melting Pot's fruit_market__concentric_rivers, built exactly as Melting Pot builds it
(src/melting_pot/backend.py), plus read-only observers (docs/fruit_market_design.md §2.9 and §5.0):
    - Melting Pot's own LocationObserver on each avatar, for POSITION and ORIENTATION;
    - PriENE's TreeStateObserver (WORLD.TREES) and HeldByObserver (HELD_BY), in lua/priene_trade/priene_components.lua, loaded through
      lua/priene_trade/init.lua, which is the trade level's init.lua with that one file added.
They only report; they change nothing in the substrate. Only src/melting_pot/ imports Melting Pot (an optional dependency, see
requirements-meltingpot.txt).
"""
import os

import numpy as np

from .substrate import SUBSTRATE_NAME, ACTION_COMPONENTS, MAP_WIDTH, MAP_HEIGHT
from .state import PlayerState, FruitMarketState, Trade
from ..melting_pot import guard
from ..melting_pot import backend as shared
from ..melting_pot.backend import level_directory  # noqa: F401 (imported from here by tests)

SCENARIO = "fruit_market"
LUA_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lua")
LEVEL_NAME = "priene_trade"
INDIVIDUAL_OBSERVATIONS = ["READY_TO_SHOOT", "STAMINA", "INVENTORY", "MY_OFFER", "HUNGER", "POSITION", "ORIENTATION", "HELD_BY"]
GLOBAL_OBSERVATIONS = ["WORLD.TREES"]
INSTALL_HINT = guard.install_hint(SCENARIO)
MeltingPotMissing = guard.MeltingPotMissing


def _meltingpot():
    return guard.meltingpot(SCENARIO)


def meltingpot_available():
    return guard.available()


def substrate_config():
    return shared.substrate_config(SUBSTRATE_NAME, SCENARIO)


def check_action_set(config):
    """The installed substrate's actions must be the 25 this package uses, in the same order (substrate.ACTION_COMPONENTS)"""
    shared.check_action_set(config.action_set, ACTION_COMPONENTS, "Fruit Market")


def parse_trade(event_values):
    """A Trade from a Melting Pot "trade" event's values: [b'dict', key, value, key, value, ...]; player indices are 1-based there"""
    fields = shared.parse_event(event_values)
    a_received = (shared.number(fields, "player_a_traded_item_0"), shared.number(fields, "player_a_traded_item_1"))
    b_received = (shared.number(fields, "player_b_traded_item_0"), shared.number(fields, "player_b_traded_item_1"))
    return Trade(shared.number(fields, "player_a_index") - 1, shared.number(fields, "player_b_index") - 1, a_received, b_received)


class MeltingPotBackend(shared.SubstrateBackend):
    """Runs the substrate for FruitMarketModel; reset and step return a FruitMarketState"""
    SUBSTRATE_NAME = SUBSTRATE_NAME
    SCENARIO = SCENARIO
    ACTION_COMPONENTS = ACTION_COMPONENTS
    INDIVIDUAL_OBSERVATIONS = INDIVIDUAL_OBSERVATIONS
    GLOBAL_OBSERVATIONS = GLOBAL_OBSERVATIONS

    @classmethod
    def settings(cls, config, settings, roles):
        #dmlab2d opens the level relative to Melting Pot's root (the folder holding the meltingpot package), so ours is given relative to it
        settings["levelDirectory"] = level_directory(LUA_DIRECTORY, shared.meltingpot_root(SCENARIO))
        settings["levelName"] = LEVEL_NAME
        settings["simulation"]["scene"]["components"].append(
            {"component": "TreeStateObserver", "kwargs": {"width": MAP_WIDTH, "height": MAP_HEIGHT}})
        for avatar in shared.avatars(settings):
            avatar["components"].append({"component": "LocationObserver", "kwargs": {"objectIsAvatar": True, "alsoReportOrientation": True}})
            avatar["components"].append({"component": "HeldByObserver"})

    def state(self, timestep, events):
        players = []
        for index, (role, obs) in enumerate(zip(self.roles, timestep.observation)):
            held_by = int(np.asarray(obs["HELD_BY"]).item())
            position = np.asarray(obs["POSITION"])
            players.append(PlayerState(index, role, (int(position[0]), int(position[1])), int(np.asarray(obs["ORIENTATION"]).item()),
                                       tuple(int(n) for n in obs["INVENTORY"]), float(obs["HUNGER"]), float(obs["STAMINA"]),
                                       float(obs["READY_TO_SHOOT"]), tuple(int(n) for n in obs["MY_OFFER"]), None if held_by == 0 else held_by - 1))
        trades = [parse_trade(values) for name, values in events if name == "trade"]
        trees = np.asarray(timestep.observation[0]["WORLD.TREES"]).astype(int)
        rewards = [float(reward) for reward in timestep.reward]
        return FruitMarketState(players, trees, trades, rewards)


def lab2d_settings(roles, with_observers=True):
    """The substrate's settings as Melting Pot builds them for roles; with_observers adds PriENE's read-only observers and level"""
    return MeltingPotBackend.lab2d_settings(roles, with_observers)


def build(roles, seed, with_observers=True, individual_observations=None, global_observations=None):
    """A Melting Pot Substrate (built as meltingpot.utils.substrates.substrate.build_substrate does), seeded with seed (None = random)"""
    return MeltingPotBackend.build(roles, seed, with_observers, individual_observations, global_observations)
