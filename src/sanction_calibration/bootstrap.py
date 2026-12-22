"""
The hierarchical bootstrap (docs/sanction_calibration.md §4.5): each resample draws training seeds with replacement, then episode
indices with replacement. A resample is a pair of count matrices (resamples × seeds, resamples × episodes), so every resampled sum of a
society's table is one einsum over its rows.

Paired (harvest): every society uses the same episode counts, as every society faces the same episode streams of the test seed. Unpaired
(Fruit Market, whose substrate isn't reproducible from its seed): each society draws its own. The random society has no training seed,
so only its episodes are resampled.
"""
import numpy as np


def counts(rng, resamples, n):
    """Counts of each of n items in resamples draws of n with replacement (resamples × n)"""
    return rng.multinomial(n, np.full(n, 1.0 / n), size=resamples)


class Resamples:
    """
    The count matrices for every society, drawn once (so every statistic and rule sees the same resamples): seed counts per society
    with seeds, episode counts shared (paired) or per society (unpaired)
    """
    def __init__(self, societies, resamples, seed, paired):
        rng = np.random.default_rng(seed)
        self.resamples = resamples
        episodes = {s.X.shape[1] for s in societies.values()}
        if paired and len(episodes) != 1:
            raise ValueError(f"paired resampling needs every society to have the same number of episodes, not {sorted(episodes)}")
        shared = counts(rng, resamples, episodes.pop()) if paired else None
        self.seed_counts, self.episode_counts = {}, {}
        #in name order, but the baseline society last: it was drawn there when it was called selfish, and keeping its place keeps the
        #calibrations' artefacts (calibration/<env>.json) reproducible
        for name in sorted(societies, key=lambda name: (name == "baseline", name)):
            s = societies[name]
            self.seed_counts[name] = counts(rng, resamples, s.X.shape[0]) if s.seeds else np.ones((resamples, s.X.shape[0]))
            self.episode_counts[name] = shared if paired else counts(rng, resamples, s.X.shape[1])

    def sums(self, society, chunk=500):
        """Each resample's column sums of the society's table (resamples × columns) and its number of rows (resamples)"""
        seeds, episodes = self.seed_counts[society.name], self.episode_counts[society.name]
        out = np.empty((self.resamples, society.X.shape[2]))
        for start in range(0, self.resamples, chunk):
            end = start + chunk
            out[start:end] = np.einsum("bs,be,seq->bq", seeds[start:end], episodes[start:end], society.X, optimize=True)
        weights = seeds.sum(axis=1) * episodes.sum(axis=1)
        return out, weights.astype(float)


class Resampled:
    """A society's resampled statistics, as Society gives its point estimates (each an array over resamples)"""
    def __init__(self, society, resamples):
        self.society = society
        self._sums, self._rows = resamples.sums(society)

    def total(self, name):
        return self._sums[:, self.society.columns[name]]

    def mean(self, name):
        return self.total(name) / self._rows

    def per_step(self, name):
        steps = self.total("steps")
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(steps > 0, self.total(name) / np.where(steps > 0, steps, 1), np.nan)
