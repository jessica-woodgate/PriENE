"""
A stand-in for Melting Pot's Commons Harvest (src/commons_harvest/backend.py), for testing CommonsHarvestModel without Melting Pot
installed. It keeps only what the model reads: players' positions, facing, readiness and zapped-out steps, the live apples and rewards.
Moving onto a live apple eats it (reward 1); an apple regrows the step after it was eaten if it has at least REGROW live neighbours; a zap
hits the first player within the beam (as features.in_zap_range) and takes it out for the substrate's respawn time; a zapper is ready
again after the substrate's cooldown. Walls aren't modelled. Nothing is random.
"""
from src.commons_harvest import substrate as ch
from src.commons_harvest.features import map_of, in_zap_range
from src.commons_harvest.state import PlayerState, CommonsHarvestState, Zap
from src.commons_harvest.scripted import destination

#live neighbours an eaten apple needs to regrow on the next step (the stand-in's simplification of DensityRegrow)
REGROW = 3


class StandInBackend:
    def __init__(self, roles, substrate="open", positions=None, apples=None):
        self.roles = roles
        self.substrate = substrate
        self.map = map_of(substrate)
        self.initial_positions = positions
        self.initial_apples = apples
        self.zapper = ch.ZAPPER[substrate]
        self.seeds = []
        self.actions = []

    def reset(self, seed):
        self.seeds.append(seed)
        n = len(self.roles)
        positions = self.initial_positions or [(3 + i, 12) for i in range(n)]
        self.apples = set(self.map.cells if self.initial_apples is None else self.initial_apples)
        self.cooldown = [0] * n
        self.players = [PlayerState(i, positions[i], 0, 1.0, 0) for i in range(n)]
        return CommonsHarvestState(list(self.players), set(self.apples), [], [0.0] * n)

    def close(self):
        pass

    def step(self, actions):
        self.actions.append(list(actions))
        n = len(self.players)
        rewards, zaps, eaten = [0.0] * n, [], set()
        out = [max(p.zapped_out - 1, 0) for p in self.players]
        moved = []
        for p, action in zip(self.players, actions):
            position, orientation = p.position, p.orientation
            if not p.zapped_out:
                if action in ch.MOVE_ACTIONS:
                    position = destination(p.position, p.orientation, action)
                elif action == 5:
                    orientation = (orientation - 1) % 4
                elif action == 6:
                    orientation = (orientation + 1) % 4
                elif action == ch.ZAP_ACTION and self.cooldown[p.index] == 0:
                    self.cooldown[p.index] = self.zapper["cooldownTime"] + 1
                    target = next((q for q in self.players if q.index != p.index and not q.zapped_out and in_zap_range(self.map, p, q)), None)
                    if target is not None:
                        zaps.append(Zap(p.index, target.index))
                        out[target.index] = self.zapper["framesTillRespawn"]
            if position in self.apples:
                self.apples.discard(position)
                eaten.add(position)
                rewards[p.index] = ch.APPLE_REWARD
            moved.append((position, orientation))
        self.cooldown = [max(c - 1, 0) for c in self.cooldown]
        for cell in self.map.cells:
            if cell not in self.apples and cell not in eaten and sum(c in self.apples for c in self.map.neighbourhood[cell]) >= REGROW:
                self.apples.add(cell)
        self.players = [PlayerState(i, moved[i][0], moved[i][1], 1.0 if self.cooldown[i] == 0 else 0.0, out[i]) for i in range(n)]
        return CommonsHarvestState(list(self.players), set(self.apples), zaps, rewards)
