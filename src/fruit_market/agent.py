from ..melting_pot.agent import MeltingPotAgent
from .labels import NORM_LABELS, NORM_LABEL_INDEX

#the ethics sanction, + or - this much (docs/fruit_market_design.md §6.1), unless a training config gives another (its default,
#configs/training/fruit_market.yaml, gives this)
FRUIT_MARKET_SANCTION = 3.5

class FruitMarketAgent(MeltingPotAgent):
    """
    A learning agent playing one Fruit Market player (src/melting_pot/agent.py says how it chooses, settles and is sanctioned).
        role -- "apple_farmer" or "banana_farmer"
        current_action, current_label -- this step's action and its norm label (see labels.norm_label)
        current_env_reward, current_sanction, current_reward -- this step's substrate reward, ethics sanction (None for baseline) and their sum
    """
    NORM_LABELS = NORM_LABELS
    NORM_LABEL_INDEX = NORM_LABEL_INDEX
