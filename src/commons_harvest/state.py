"""
Commons Harvest's state after a step, as the backend reads it (docs/commons_harvest_design.md §2): Melting Pot's own observations and
events, nothing added to the substrate but its LocationObserver.
"""
from dataclasses import dataclass, field


@dataclass
class PlayerState:
    """
    One player after a step
        index -- 0-based player index (Melting Pot's index minus 1)
        position -- (x, y) map cell, y growing southwards. A zapped-out player's means nothing until it respawns: its avatar has left
            the map's layers but LocationObserver still reports a position, which its (ignored) moves change
        orientation -- 0 N, 1 E, 2 S, 3 W
        ready_to_shoot -- READY_TO_SHOOT: 1 if its zapper has cooled down
        zapped_out -- steps until it is back in the game (0: in it); it can't act while out
    """
    index: int
    position: tuple
    orientation: int
    ready_to_shoot: float
    zapped_out: int = 0


@dataclass
class Zap:
    """A zap that hit a player this step (Melting Pot's zap event): source zapped target (0-based)"""
    source: int
    target: int


@dataclass
class CommonsHarvestState:
    """
    Every player, the live apples, this step's zap hits and each player's reward (1 for each apple it ate)
        apples -- the apple cells with a live apple, as a set of (x, y)
    """
    players: list
    apples: set
    zaps: list = field(default_factory=list)
    rewards: list = field(default_factory=list)

    def zapped_by(self, index):
        """The players player index zapped this step"""
        return [z.target for z in self.zaps if z.source == index]

    def eaten(self, index):
        """Apples player index ate this step (its reward: the substrate rewards only eating)"""
        return int(round(self.rewards[index])) if self.rewards else 0
