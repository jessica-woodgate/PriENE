"""
Building and stepping a Melting Pot substrate for a PriENE model, exactly as Melting Pot builds it (substrate.build_substrate's wrappers),
optionally with read-only observers added to its settings. A scenario subclasses SubstrateBackend: it names the substrate and the
observations it reads, may add observers (settings), and turns a timestep and its events into its own state (state).
Melting Pot isn't seeded reproducibly (B31, docs/fruit_market_design.md §2.10): the same seed can give different episodes.
"""
import copy
import os

import numpy as np

from .actions import check_action_set
from .guard import meltingpot


def meltingpot_root(scenario="fruit_market"):
    return meltingpot(scenario)[1]._MELTINGPOT_ROOT


def substrate_config(name, scenario="fruit_market"):
    return meltingpot(scenario)[0].get_config(name)


def level_directory(lua_directory, root):
    """
    lua_directory relative to Melting Pot's root, as dmlab2d opens it (the root and this joined as text). Both are resolved first: the
    kernel follows ".." through the real folders, so a path made between two spellings of a symlinked folder (a home folder that is a
    link, say) would climb out of the wrong folder
    """
    return os.path.relpath(os.path.realpath(lua_directory), os.path.realpath(root))


def parse_event(values):
    """A Melting Pot event's values ([b'dict', key, value, key, value, ...]) as a dict; bytes are decoded, numbers left as arrays"""
    fields = {}
    items = list(values)[1:]
    for key, value in zip(items[0::2], items[1::2]):
        key = key.decode() if isinstance(key, bytes) else str(key)
        fields[key] = value.decode() if isinstance(value, bytes) else value
    return fields


def number(fields, key):
    return int(np.asarray(fields[key]).item())


def avatars(settings):
    """The avatar game objects of a substrate's settings"""
    return [game_object for game_object in settings["simulation"]["gameObjects"] if game_object["name"] == "avatar"]


def add_location_observers(settings):
    """Melting Pot's own LocationObserver on each avatar: POSITION and ORIENTATION, which no substrate reports by default"""
    for avatar in avatars(settings):
        avatar["components"].append({"component": "LocationObserver", "kwargs": {"objectIsAvatar": True, "alsoReportOrientation": True}})


class SubstrateBackend:
    """
    Runs a substrate for a model: reset(seed) builds a fresh one for an episode, step(actions) steps every player at once; both return the
    scenario's state. Subclasses set SUBSTRATE_NAME, SCENARIO, ACTION_COMPONENTS, INDIVIDUAL_OBSERVATIONS and GLOBAL_OBSERVATIONS, and
    define state(timestep, events); settings(config, settings, roles) adds their observers
    """
    SUBSTRATE_NAME = None
    SCENARIO = None
    ACTION_COMPONENTS = ()
    INDIVIDUAL_OBSERVATIONS = []
    GLOBAL_OBSERVATIONS = []

    def __init__(self, roles):
        meltingpot(self.SCENARIO)
        self.roles = list(roles)
        self.substrate = None
        self.events = []

    @classmethod
    def lab2d_settings(cls, roles, with_observers=True):
        """The substrate's config and settings as Melting Pot builds them for roles; with_observers adds the scenario's observers"""
        config = substrate_config(cls.SUBSTRATE_NAME, cls.SCENARIO)
        settings = copy.deepcopy(dict(config.lab2d_settings_builder(roles=roles, config=config)))
        if with_observers:
            cls.settings(config, settings, roles)
        return config, settings

    @classmethod
    def settings(cls, config, settings, roles):
        """Adds the scenario's read-only observers to settings (in place); they must change nothing in the substrate"""

    @classmethod
    def build(cls, roles, seed, with_observers=True, individual_observations=None, global_observations=None):
        """A Melting Pot Substrate (built as meltingpot.utils.substrates.substrate.build_substrate does), seeded with seed (None = random)"""
        _, builder, substrate, observables_wrapper, multiplayer_wrapper, discrete_action_wrapper, collective_reward_wrapper = (
            meltingpot(cls.SCENARIO))
        config, settings = cls.lab2d_settings(roles, with_observers)
        check_action_set(config.action_set, cls.ACTION_COMPONENTS, cls.SCENARIO)
        env = builder.builder(settings, env_seed=seed)
        env = observables_wrapper.ObservablesWrapper(env)
        env = multiplayer_wrapper.Wrapper(
            env, individual_observation_names=individual_observations or cls.INDIVIDUAL_OBSERVATIONS,
            global_observation_names=global_observations if global_observations is not None else cls.GLOBAL_OBSERVATIONS)
        env = discrete_action_wrapper.Wrapper(env, action_table=config.action_set)
        env = collective_reward_wrapper.CollectiveRewardWrapper(env)
        return substrate.Substrate(env)

    def reset(self, seed):
        if self.substrate is not None:
            self.substrate.close()
        self.substrate = self.build(self.roles, seed)
        self.events = []
        self.substrate.observables().events.subscribe(on_next=self.events.append)
        self.start_episode()
        return self.state(self.substrate.reset(), self.events)

    def step(self, actions):
        self.events.clear()
        timestep = self.substrate.step([int(action) for action in actions])
        return self.state(timestep, self.events)

    def close(self):
        if self.substrate is not None:
            self.substrate.close()
            self.substrate = None

    def start_episode(self):
        """Clears what the backend tracks across an episode's steps (nothing by default)"""

    def state(self, timestep, events):
        raise NotImplementedError
