from ..melting_pot.agent import MeltingPotAgent
from .labels import NORM_LABELS, NORM_LABEL_INDEX


class CommonsHarvestAgent(MeltingPotAgent):
    """
    A learning agent playing one Commons Harvest player (src/melting_pot/agent.py says how it chooses, settles and is sanctioned). A
    zapped-out player still chooses and learns each step (its actions do nothing until it is back), with its zapped_out feature set.
    """
    NORM_LABELS = NORM_LABELS
    NORM_LABEL_INDEX = NORM_LABEL_INDEX
