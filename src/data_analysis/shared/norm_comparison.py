"""
Which norms the societies have in common, from norms.csv (norms.norms_across_seeds): the Jaccard similarity of their norm sets, and the tree
that merges their norms' antecedents. Described, never tested. Shared by every environment: a tree's levels, labels and order come from the
antecedent artefact the runs used, and an environment's NORM_DISPLAY only says what to print for them (environments/harvest.py).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data_analysis.shared.norms import NeedClassifier

#a norm belongs to a society's set if it emerged in at least this many training seeds, and is in the tree if it also emerged in at least this
#share of the episodes (the median over the seeds) in some society
MIN_SEEDS = 3
MIN_SHARE = 0.1


def jaccard(norms, societies):
    """Societies x societies: the norms two societies both have, over those either has; missing if neither has any. norms: norms.csv's rows of
    one condition"""
    kept = norms[norms["seeds"] >= MIN_SEEDS]
    sets = {society: set(kept[kept["society"] == society]["norm"]) for society in societies}
    values = [[len(sets[a] & sets[b]) / len(sets[a] | sets[b]) if sets[a] | sets[b] else np.nan for b in societies] for a in societies]
    return pd.DataFrame(values, index=societies, columns=societies)


def ordered_labels(spec):
    """An artefact feature's labels in its own order: its special values', its buckets' (lowest first) or its comparison's (below, same,
    above), then the label for no living others. Its vocabulary has the same labels alphabetically"""
    labels = [special["label"] for special in spec.get("special", [])] + list(spec.get("labels") or spec.get("comparison_labels") or [])
    labels += [spec["empty_label"]] if spec.get("empty_label") else []
    return labels + [label for label in spec["vocabulary"] if label not in labels]


@dataclass
class NormTree:
    """headings, widths: one per antecedent feature; rows: each norm's printed labels and its consequent; actions: {consequent: (what is
    printed, whether it is a throw)}; shares: rows x societies, the median share of episodes the norm emerged in (missing: it never did)"""
    headings: list
    widths: list
    rows: list
    actions: dict
    shares: np.ndarray

    def branches(self):
        """The nodes to draw: (level, row, label, the rows its children start at), a label shown once for the rows it spans"""
        for row, path in enumerate(self.rows):
            for level in range(len(self.headings)):
                key = path[:level + 1]
                if row and self.rows[row - 1][:level + 1] == key:
                    continue
                span = [i for i, other in enumerate(self.rows) if other[:level + 1] == key]
                yield level, row, path[level], [i for i in span if i == span[0] or self.rows[i - 1][:level + 2] != self.rows[i][:level + 2]]


def _known(mapping, key, what):
    if key not in mapping:
        raise ValueError(f"{what} {key!r} isn't in the environment's NORM_DISPLAY, which has {sorted(mapping)}: add how to print it")
    return mapping[key]


def norm_tree(norms, record, display, societies):
    """
    The NormTree of one condition's norms (norms.csv's rows): one level per feature of the artefact (record), in its order, then the action
    display -- the environment's NORM_DISPLAY. A norm that isn't written with the artefact's labels, or a feature, label or action that
    display doesn't know, is an error
    """
    kept = norms[(norms["seeds"] >= MIN_SEEDS) & (norms["median_share"] >= MIN_SHARE)]["norm"].unique()
    features = [_known(display["features"], spec["name"], "the antecedent feature") for spec in record["features"]]
    orders = [ordered_labels(spec) for spec in record["features"]]
    for order, (_, _, printed) in zip(orders, features):
        for label in order:
            _known(printed, label, "the antecedent label")
    actions = {consequent: (text, throw) for consequent, text, throw in display["actions"]}
    consequents, reader, parsed = norms.set_index("norm")["consequent"].to_dict(), NeedClassifier(record, []), {}
    for name in kept:
        labels = reader.labels(name)
        if labels is None:
            raise ValueError(f"the norm {name!r} isn't written with the artefact's labels {orders}: is it the artefact the runs used?")
        _known(actions, consequents[name], "the action")
        parsed[name] = labels
    position = {consequent: i for i, consequent in enumerate(actions)}
    names = sorted(kept, key=lambda name: ([order.index(label) for order, label in zip(orders, parsed[name])], position[consequents[name]]))
    rows = [(*(printed[label] for (_, _, printed), label in zip(features, parsed[name])), consequents[name]) for name in names]
    shares = norms.pivot(index="norm", columns="society", values="median_share").reindex(index=names, columns=societies).to_numpy(dtype=float)
    return NormTree([heading for heading, _, _ in features], [width for _, width, _ in features], rows, actions, shares)
