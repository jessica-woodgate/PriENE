"""
Exploration length E: the episodes epsilon takes to fall from epsilon_start to epsilon_min, epsilon = epsilon_start * exp(-decay *
(episode - 1)). A sweep sets E; the training config holds the decay it gives (to 3 significant figures).
"""
import math
from .sampling import significant


def exploration_decay(config, episodes):
    """The epsilon_decay at which epsilon falls from epsilon_start to epsilon_min in episodes episodes (to 3 significant figures)"""
    return significant(math.log(config.epsilon_start / config.epsilon_min) / episodes)


def floor_episode(config):
    """The episode at which epsilon reaches its floor, epsilon_start * exp(-epsilon_decay * (episode - 1)) = epsilon_min"""
    return 1 + math.ceil(math.log(config.epsilon_start / config.epsilon_min) / config.epsilon_decay)


def exploration_episodes(config):
    """
    The exploration_episodes a config's epsilon_decay was set from. epsilon_decay is kept to 3 significant figures, so several nearby
    numbers of episodes give it: a round one (1000, not 999) if one within 2 of the exact value does, otherwise the floor episode less one
    (4606 for today's 0.001)
    """
    exact = math.log(config.epsilon_start / config.epsilon_min) / config.epsilon_decay
    matching = [e for e in range(max(1, math.floor(exact) - 2), math.ceil(exact) + 3) if exploration_decay(config, e) == config.epsilon_decay]
    for unit in (1000, 100, 10):
        rounded = [e for e in matching if e % unit == 0]
        if rounded:
            return rounded[0]
    return floor_episode(config) - 1
