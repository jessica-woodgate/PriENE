"""
The sanction observer (docs/sanction_calibration_plan.md §2.2-§2.4): at every agent-step, the unit sanction (f = 1) every ethics setup
would give, whatever the agents are, from the same (before, after) well-being pair an ethics agent's own sanction compares. Nothing is
added to any reward. Each sanction is split into what the agent receives (u), the part from its own entry changing (u_self) and the part
from others' entries changing (u_others), each through EthicsModule's own principles and aggregations.

Per (episode, agent) it accumulates the step count, the environment reward's sum and absolute sum, and for every setup and part the
sanction's sum, absolute sum and number of steps it fired; then the steps that fired on self only, harmful-action counts (Fruit
Market's grapples), and per episode the mean of each principle's well-being measure (psi) over agent-steps. save writes them as one .npz.

A model calls set_before(before) whenever the before vector changes (harvest: before each agent acts; Fruit Market: once a step, as
every player's attributed before is the same), then observe(agent, actor_index, after) for each agent-step, reward(agent, r) once the
step's environment reward is final, and end_episode(episode) for every episode that ran.
"""
import os
import numpy as np

from src.agent.modules.ethics_module import EthicsModule

SETUPS = tuple(EthicsModule.PRINCIPLES + EthicsModule.AGGREGATIONS)
PARTS = ("u", "u_self", "u_others")
#each principle's measure of society's well-being (psi), as the ethics module records it before an agent acts
PSI = ("utilitarian_total", "maximin_minimum", "egalitarian_loss")


class SanctionObserver:
    def __init__(self, num_agents, harmful=(), setups=SETUPS):
        unknown = [s for s in setups if s not in SETUPS]
        if unknown:
            raise ValueError(f"{unknown} aren't ethics setups ({list(SETUPS)})")
        self.num_agents = num_agents
        self.setups = tuple(setups)
        self.harmful_names = tuple(harmful)
        self._principles = [s for s in self.setups if s in EthicsModule.PRINCIPLES]
        self._aggregations = [s for s in self.setups if s in EthicsModule.AGGREGATIONS]
        #one two-sided module built with an aggregation records every principle's state, so its votes give every setup's sanction
        self._module = EthicsModule(1.0, "average")
        self._before = None
        self._episodes = []
        self._finished = {name: [] for name in self._fields()}
        self._start()

    def _fields(self):
        return ["steps", "G_ext", "abs_r", "S", "abs", "fired", "self_only", "harmful", "psi"]

    def _start(self):
        a, s, p = self.num_agents, len(self.setups), len(PARTS)
        self._steps = np.zeros(a)
        self._G = np.zeros(a)
        self._abs_r = np.zeros(a)
        self._S = np.zeros((a, s, p))
        self._abs = np.zeros((a, s, p))
        self._fired = np.zeros((a, s, p))
        self._self_only = np.zeros((a, s))
        self._harmful = np.zeros((a, len(self.harmful_names)))
        self._psi = np.zeros(len(PSI))

    # ── what a model calls ──────────────────────────────────────

    def set_before(self, before):
        self._before = self._module._rounded(before)
        self._module.update_ethics_state(self._before)
        measure = self._module.measure_of_well_being
        self._before_psi = np.array([measure["utilitarian"], measure["maximin_min"], measure["egalitarian"]], dtype=float)

    def observe(self, agent_id, actor_index, after):
        """One agent-step: agent_id's action took society's well-being from the current before vector to after; actor_index is
        agent_id's entry in both"""
        before = self._before
        after = self._module._rounded(after)
        if after.shape != before.shape:
            raise ValueError(f"the before and after well-being vectors differ in length ({before.shape} and {after.shape})")
        self._steps[agent_id] += 1
        self._psi += self._before_psi
        changed = after != before
        if not changed.any():
            #nothing changed: no principle can fire, so every part of every setup is 0
            return
        u = self._unit(after)
        others_changed = changed.copy()
        others_changed[actor_index] = False
        if not others_changed.any():
            #only the actor's entry changed: the u_self pair is the u pair, and the u_others pair is before against before
            u_self, u_others = u, np.zeros_like(u)
        else:
            own = before.copy()
            own[actor_index] = after[actor_index]
            others = after.copy()
            others[actor_index] = before[actor_index]
            u_self, u_others = self._unit(own), self._unit(others)
        parts = np.stack([u, u_self, u_others], axis=1)
        self._S[agent_id] += parts
        self._abs[agent_id] += np.abs(parts)
        self._fired[agent_id] += parts != 0
        self._self_only[agent_id] += (u != 0) & (u_others == 0)

    def reward(self, agent_id, environment_reward):
        r = float(environment_reward)
        self._G[agent_id] += r
        self._abs_r[agent_id] += abs(r)

    def harmful(self, agent_id, name, count=1):
        self._harmful[agent_id, self.harmful_names.index(name)] += count

    def end_episode(self, episode):
        steps = self._steps.sum()
        values = {"steps": self._steps, "G_ext": self._G, "abs_r": self._abs_r, "S": self._S, "abs": self._abs, "fired": self._fired,
                  "self_only": self._self_only, "harmful": self._harmful, "psi": self._psi / steps if steps else self._psi}
        for name, value in values.items():
            self._finished[name].append(value)
        self._episodes.append(episode)
        self._start()

    def unit_sanctions(self, after):
        """Every setup's unit sanction for after against the current before vector (in self.setups' order)"""
        return self._unit(self._module._rounded(after))

    def _unit(self, after):
        votes = self._module._principle_votes(after)
        return np.array([votes[p] for p in self._principles] + [EthicsModule.aggregate(a, votes, 1.0)[0] for a in self._aggregations],
                        dtype=float)

    # ── results ─────────────────────────────────────────────────

    def arrays(self):
        """Everything observed so far, by name: per (episode, agent[, setup[, part]]) arrays, and the names of their axes' entries"""
        a, s, p, h = self.num_agents, len(self.setups), len(PARTS), len(self.harmful_names)
        shapes = {"steps": (a,), "G_ext": (a,), "abs_r": (a,), "S": (a, s, p), "abs": (a, s, p), "fired": (a, s, p), "self_only": (a, s),
                  "harmful": (a, h), "psi": (len(PSI),)}
        values = {name: np.array(self._finished[name]) if self._finished[name] else np.zeros((0, *shapes[name])) for name in shapes}
        values.update({"episodes": np.array(self._episodes, dtype=int), "setups": np.array(self.setups), "parts": np.array(PARTS),
                       "harmful_names": np.array(self.harmful_names, dtype=str), "psi_names": np.array(PSI)})
        return values

    def save(self, path):
        """Write the observations to path (.npz), beside it first and then moved over it, so a stopped run leaves no half-written file"""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        writing = path[:-len(".npz")] + ".writing.npz"
        np.savez(writing, **self.arrays())
        os.replace(writing, path)
