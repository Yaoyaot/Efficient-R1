import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from efficient_r1.algorithms.prediction import (
    discounted_returns, run_prediction, update_mc, update_td, value_rmse,
)
from efficient_r1.envs.random_walk import Episode, bellman_values, sample_episode
from efficient_r1.utils.config import load_config


PROJECT = Path(__file__).resolve().parents[2]
CONFIG = PROJECT / "configs/random_walk.yaml"


def test_bellman_reference_and_discount():
    np.testing.assert_allclose(bellman_values(), np.arange(1, 6) / 6, atol=1e-14)
    np.testing.assert_array_equal(bellman_values(0), [0, 0, 0, 0, 0.5])
    v = np.pad(bellman_values(0.9), 1)
    expected = 0.45 * (v[:-2] + v[2:])
    expected[-1] += 0.5
    np.testing.assert_allclose(v[1:-1], expected)


def test_boundaries_and_reproducible_walk():
    first, second = np.random.default_rng(42), np.random.default_rng(42)
    exits = set()
    for _ in range(20):
        episode = sample_episode(first)
        np.testing.assert_array_equal(episode.states, sample_episode(second).states)
        assert episode.states[0] == 3 and episode.states.dtype == np.int64
        assert len(episode.states) == len(episode.rewards) + 1
        assert np.all(episode.rewards[:-1] == 0)
        assert episode.rewards[-1] == float(episode.states[-1] == 6)
        exits.add(episode.states[-1])
    assert exits == {0, 6}


@pytest.mark.parametrize("states", [[], [3], [2, 0], [1, 0, 1, 0], [3, 2], [5.0, 6.0]])
def test_reject_invalid_path(states):
    with pytest.raises(ValueError):
        Episode(states)


def test_first_success_propagates_to_different_states():
    episode = Episode([3, 4, 5, 6])
    initial = np.array([0, .5, .5, .5, .5, .5, 0])
    mc, td0, traced = (initial.copy() for _ in range(3))
    update_mc(mc, episode, alpha=.1, gamma=1)
    update_td(td0, episode, alpha=.1, gamma=1)
    update_td(traced, episode, alpha=.1, gamma=1, trace_decay=.8)
    np.testing.assert_allclose(mc, [0, .5, .5, .55, .55, .55, 0])
    np.testing.assert_allclose(td0, [0, .5, .5, .5, .5, .55, 0])
    np.testing.assert_allclose(traced, [0, .5, .5, .532, .54, .55, 0])


def test_repeated_visits_and_trace_reset():
    episode = Episode([3, 4, 3, 4, 5, 6])
    mc, traced = np.zeros(7), np.zeros(7)
    update_mc(mc, episode, alpha=.1, gamma=1)
    np.testing.assert_allclose(mc[3:6], [.19, .19, .1])
    update_td(traced, episode, alpha=.1, gamma=1, trace_decay=.5)
    # C was visited both 4 and 2 transitions before the final update.
    np.testing.assert_allclose(traced[3:6], [.03125, .0625, .1])
    traced[1] = .5
    update_td(traced, Episode([1, 0]), alpha=.1, gamma=1, trace_decay=.5)
    np.testing.assert_allclose(traced, [0, .45, 0, .03125, .0625, .1, 0])


def test_discount_affects_returns_bootstrap_and_trace():
    episode = Episode([4, 5, 6])
    np.testing.assert_allclose(discounted_returns(episode.rewards, .5), [.5, 1])
    values = np.array([0, 0, 0, 0, .2, .8, 0])
    # First delta = .2, final delta = .2, previous eligibility = .5 * .8.
    update_td(values, episode, alpha=.5, gamma=.5, trace_decay=.8)
    np.testing.assert_allclose(values[4:6], [.34, .9])


def test_same_paths_and_rmse_for_single_or_combined_run():
    config = load_config(CONFIG, ["algorithm.name=compare", "train.episodes=20"])
    truth, curves = run_prediction(config)
    assert set(curves) == {"mc", "td0", "td_lambda"}
    for method, curve in curves.items():
        config["algorithm"]["name"] = method
        _, individual = run_prediction(config)
        np.testing.assert_array_equal(curve, individual[method])
        assert curve.shape == (21, 5)
        assert value_rmse(curve, truth)[0] == pytest.approx(np.sqrt(1 / 18))
    config["algorithm"].update(name="compare", trace_decay=0)
    _, curves = run_prediction(config)
    np.testing.assert_array_equal(curves["td0"], curves["td_lambda"])


@pytest.mark.parametrize("options", [{"alpha": 0}, {"gamma": 1.01}, {"trace_decay": -.1}])
def test_invalid_parameters_leave_table_intact(options):
    params = {"alpha": .1, "gamma": 1, **options}
    values = np.zeros(7)
    with pytest.raises(ValueError):
        update_td(values, Episode([5, 6]), **params)
    assert not values.any()


def test_cli_records_per_seed_trajectories(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "efficient_r1.cli", "predict", "--config", str(CONFIG),
         "--set", "algorithm.name=compare", "--set", "train.episodes=3", "--seeds", "42", "123", "2026"],
        env=dict(os.environ, PYTHONPATH=str(PROJECT / "src"), CUDA_VISIBLE_DEVICES=""),
        cwd=tmp_path, text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    seeds = []
    for run in (tmp_path / "artifacts/runs").iterdir():
        record = json.loads((run / "summary.json").read_text())
        assert record["seed"] == load_config(run / "resolved.yaml")["train"]["seed"]
        seeds.append(record["seed"])
        with (run / "prediction.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 12
        final = {row["method"]: float(row["rmse"]) for row in rows if row["episode"] == "3"}
        assert final == record["final_rmse"]
    assert sorted(seeds) == [42, 123, 2026]
