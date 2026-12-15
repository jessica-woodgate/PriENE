"""
The Commons Harvest backend against the real substrates (skipped without Melting Pot): the substrate facts PriENE copies
(src/commons_harvest/substrate.py) are the installed ones, PriENE adds only Melting Pot's own LocationObserver, apples are read exactly
(they vanish only when eaten), zapped players are out for the Zapper's respawn time, and a model runs on the real substrate.
"""
import numpy as np
import pytest

meltingpot = pytest.importorskip("meltingpot")
pytest.importorskip("dmlab2d")

from src.commons_harvest import substrate as ch
from src.commons_harvest.backend import backend_class


def avatar_component(settings, name):
    avatar = next(o for o in settings["simulation"]["gameObjects"] if o["name"] == "avatar")
    return next(c for c in avatar["components"] if c["component"] == name).get("kwargs", {})


@pytest.mark.parametrize("substrate", list(ch.SUBSTRATES))
def test_the_installed_substrates_are_the_ones_priene_copies(substrate):
    import importlib
    module = importlib.import_module(f"meltingpot.configs.substrates.{ch.SUBSTRATES[substrate]}")
    assert module.ASCII_MAP.strip("\n") == ch.MAPS[substrate].strip("\n")
    assert tuple(module.REGROWTH_PROBABILITIES) == ch.REGROWTH_PROBABILITIES[substrate]
    assert module.APPLE_RESPAWN_RADIUS == ch.APPLE_RESPAWN_RADIUS
    backend = backend_class(substrate)
    config, settings = backend.lab2d_settings(["default"] * ch.NUM_PLAYERS, with_observers=False)
    assert tuple(config.default_player_roles) == (ch.ROLE,) * ch.NUM_PLAYERS
    assert tuple(dict(a) for a in config.action_set) == ch.ACTION_COMPONENTS
    zapper = avatar_component(settings, "Zapper")
    assert {k: zapper[k] for k in ch.ZAPPER[substrate]} == ch.ZAPPER[substrate]
    view = avatar_component(settings, "Avatar")["view"]
    assert (view["left"], view["forward"], view["backward"]) == ch.VIEW and view["right"] == ch.VIEW_SIDE
    ending = next(c for c in settings["simulation"]["scene"]["components"] if c["component"] == "StochasticIntervalEpisodeEnding")
    assert ending["kwargs"]["minimumFramesPerEpisode"] == ch.EPISODE_LENGTH


def test_priene_adds_only_location_observers_to_the_settings():
    backend = backend_class("open")
    _, original = backend.lab2d_settings(["default"] * 3, with_observers=False)
    _, observed = backend.lab2d_settings(["default"] * 3)
    original_avatars = [o for o in original["simulation"]["gameObjects"] if o["name"] == "avatar"]
    observed_avatars = [o for o in observed["simulation"]["gameObjects"] if o["name"] == "avatar"]
    for before, after in zip(original_avatars, observed_avatars):
        assert after["components"][:-1] == before["components"]
        assert after["components"][-1]["component"] == "LocationObserver"
    assert [o for o in observed["simulation"]["gameObjects"] if o["name"] != "avatar"] == \
           [o for o in original["simulation"]["gameObjects"] if o["name"] != "avatar"]
    assert observed["simulation"]["scene"] == original["simulation"]["scene"]
    assert {k: v for k, v in observed.items() if k != "simulation"} == {k: v for k, v in original.items() if k != "simulation"}


@pytest.mark.parametrize("substrate", ["open", "closed"])
def test_apples_are_read_exactly_and_zapped_players_are_out_for_the_respawn_time(substrate):
    backend = backend_class(substrate)(["default"] * ch.NUM_PLAYERS)
    state = backend.reset(1)
    assert state.apples == set(ch.apple_cells(substrate))
    rng = np.random.default_rng(0)
    unexplained, zaps = 0, 0
    respawn = ch.ZAPPER[substrate]["framesTillRespawn"]
    for _ in range(300):
        actions = rng.integers(0, ch.NUM_ACTIONS, size=ch.NUM_PLAYERS)
        actions[rng.random(ch.NUM_PLAYERS) < 0.4] = ch.ZAP_ACTION
        before, state = state, backend.step(actions.tolist())
        unexplained += max(0, len(before.apples - state.apples) - sum(state.eaten(i) for i in range(ch.NUM_PLAYERS)))
        for zap in state.zaps:
            zaps += 1
            assert state.players[zap.target].zapped_out == respawn
    backend.close()
    assert unexplained == 0 and zaps > 0


def test_a_zapped_player_respawns_when_its_count_runs_out():
    backend = backend_class("open")(["default"] * ch.NUM_PLAYERS)
    state = backend.reset(2)
    rng = np.random.default_rng(1)
    history = []
    for _ in range(200):
        state = backend.step([ch.ZAP_ACTION if rng.random() < 0.5 else int(rng.integers(ch.NUM_ACTIONS)) for _ in range(ch.NUM_PLAYERS)])
        history.append(state)
    backend.close()
    checked = 0
    for k, s in enumerate(history[:-10]):
        for zap in s.zaps:
            later = [h.players[zap.target] for h in history[k:k + 7]]
            if any(h.zaps and any(z.target == zap.target for z in h.zaps) for h in history[k + 1:k + 7]):
                continue
            #out for framesTillRespawn steps (4 on the open map), then back on a spawn point
            assert [p.zapped_out for p in later[:5]] == [4, 3, 2, 1, 0]
            assert later[4].position[1] >= 14 or later[5].position[1] >= 14
            checked += 1
    assert checked > 0


def test_a_model_runs_on_the_real_substrate(tmp_path, monkeypatch):
    import pandas as pd
    from src.commons_harvest.model import CommonsHarvestModel
    monkeypatch.chdir(tmp_path)
    model = CommonsHarvestModel("homogeneous", 4, "maximin", 1, 30, True, "checkpoints/", True, False, filepath="smoke", seed=3)
    for _ in range(30):
        model.step()
    model.backend.close()
    report = pd.read_csv("data/results/current_run/ch_model_episode_reports_smoke.csv")
    assert list(report.columns) == CommonsHarvestModel.EPISODE_REPORT_FIELDS and len(report) == 1
    assert report["end_step"].iloc[0] == 30 and report["peace"].iloc[0] <= 4
