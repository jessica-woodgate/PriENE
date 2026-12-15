"""
Melting Pot is an optional dependency (requirements-meltingpot.txt): it is imported here only, when a substrate is built, and a scenario
that needs it without it installed prints how to install it instead of failing.
"""
from ..exceptions import HarvestException

REQUIREMENTS = "requirements-meltingpot.txt"


def install_hint(scenario):
    return (f"The {scenario} scenario needs Melting Pot, which isn't installed. Install it with\n"
            f"    pip install --no-deps -r {REQUIREMENTS}")


class MeltingPotMissing(HarvestException):
    def __init__(self, scenario="fruit_market"):
        super().__init__(install_hint(scenario))


def meltingpot(scenario="fruit_market"):
    """Melting Pot's modules a substrate is built from: (substrate configs, builder, substrate, observables_wrapper, multiplayer_wrapper,
    discrete_action_wrapper, collective_reward_wrapper); MeltingPotMissing if it isn't installed"""
    try:
        from meltingpot.configs import substrates as substrate_configs
        from meltingpot.utils.substrates import builder, substrate
        from meltingpot.utils.substrates.wrappers import (observables_wrapper, multiplayer_wrapper, discrete_action_wrapper,
                                                          collective_reward_wrapper)
    except ImportError as error:
        raise MeltingPotMissing(scenario) from error
    return substrate_configs, builder, substrate, observables_wrapper, multiplayer_wrapper, discrete_action_wrapper, collective_reward_wrapper


def available():
    try:
        meltingpot()
    except MeltingPotMissing:
        return False
    return True
