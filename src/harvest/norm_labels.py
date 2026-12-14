"""
Harvest's rule-based norm label classes (docs/norms_analysis.md, Step 1, Throw labels), in a module of their own that imports nothing, so
the analysis (src/data_analysis/environments/harvest.py) reads the same sets as the model without loading the agents (and TensorFlow).
A norm is classified by its consequent, compared exactly with these sets, never by searching its text.
"""

#a throw to a living agent, whichever label it has; a throw at a dead agent ("throw at dead agent") never helps anyone, so it is not
COOPERATIVE_NORM_LABELS = frozenset({"throw", "throw to neediest", "throw to other"})

#the throw consequents of norms files written before the single throw label (Phase 3 of the norms analysis): "throw," then the receiver
#compared with the thrower, then, in scenarios with groups, the receiver's group. A throw at a dead agent ("throw,dead agent", with or
#without a group) is not cooperative, as now. Listed exactly, so earlier runs (e.g. harvest_final's) are classified as the model would
_LEGACY_RECEIVERS = ["better off agent", "worse off agent", "equally off agent"]
_LEGACY_GROUPS = ["same group", "better off group", "worse off group", "equally off group"]
LEGACY_COOPERATIVE_NORM_LABELS = frozenset([f"throw,{receiver}" for receiver in _LEGACY_RECEIVERS]
                                           + [f"throw,{receiver},{group}" for receiver in _LEGACY_RECEIVERS for group in _LEGACY_GROUPS])
