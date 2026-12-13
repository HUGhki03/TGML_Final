"""Checks for configuration, recording integrity, and NWB windowing."""

import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest


def test_config_relative_to_checkout_and_smoke_merge(monkeypatch, tmp_path):
    from tgml.config import load_config, project_root

    monkeypatch.chdir(tmp_path)
    root = Path(__file__).resolve().parents[1]
    assert project_root() == root
    full = load_config()
    smoke = load_config(smoke=True)
    assert smoke["model"]["steps"] == 300
    assert smoke["model"]["arms"] == full["model"]["arms"]
    assert smoke["label_budget"]["n_labels"] == [12, 720]
    assert "smoke" not in smoke
    assert full["model"]["steps"] == 650
    assert full["calibration"]["max_steps"] == 3000
    assert smoke["calibration"]["max_steps"] == 300


def test_download_preserves_existing_file_on_hash_mismatch(tmp_path):
    root = Path(__file__).resolve().parents[1]
    path = tmp_path / "Mouse32-140822.nwb"
    path.write_bytes(b"bad checksum")
    # Absolute src path: the subprocess runs from tmp_path, and a relative
    # PYTHONPATH (or a hidden editable-install .pth on iCloud) would not resolve.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(root / "src"), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    result = subprocess.run(
        [sys.executable, str(root / "scripts/download_data.py"), "--out", str(tmp_path)],
        capture_output=True, text=True, cwd=tmp_path, env=env,
    )
    assert result.returncode == 1
    assert "sha256" in (result.stdout + result.stderr).lower()
    assert path.read_bytes() == b"bad checksum"


def test_load_counts(session):
    assert session.counts.shape == (9176, 49)
    assert session.rem_counts.shape == (12825, 49)
    for counts in (session.counts, session.rem_counts):
        assert counts.dtype == np.int64
        assert np.all(counts >= 0)
    assert np.count_nonzero(session.unit_group == "adn") == 31
    assert np.count_nonzero(session.unit_group == "other") == 18
    assert session.theta.shape == session.ahv.shape == session.t.shape == (9176,)
    assert session.theta.dtype == np.float64
    assert np.all((0 <= session.theta) & (session.theta < 2 * np.pi))
    assert session.rem_t.shape == (12825,)
    assert np.all(np.diff(session.t) > 0)
    assert np.all(np.diff(session.rem_t) > 0)


def test_load_wake_grid_matches_session_windows(session):
    from tgml.config import load_config, project_root
    from tgml.data import load_wake_grid

    data = load_config()["data"]
    counts, starts = load_wake_grid(str(project_root() / data["nwb_path"]), 0.2)
    assert counts.shape == (9794, 49)
    assert np.issubdtype(counts.dtype, np.integer)
    np.testing.assert_array_equal(starts, session.wake_start + 0.2 * np.arange(9794))
    valid = np.isin(starts, session.t)
    np.testing.assert_array_equal(starts[valid], session.t)
    np.testing.assert_array_equal(counts[valid], session.counts)
    assert np.any(counts[~valid] > 0)


def test_tracking_gaps_and_half_open_windows(tmp_path):
    from tgml.data import load_session

    path = tmp_path / "tiny.nwb"
    start = 10.125
    with h5py.File(path, "w") as f:
        epochs = f.create_group("intervals/epochs")
        epochs["start_time"] = [0.0, start]
        epochs["stop_time"] = [2.0, start + 0.85]
        epochs["tags"] = [b"sleep", b"foraging", b"wake"]
        epochs["tags_index"] = [1, 3]
        rem = f.create_group("intervals/rem")
        rem["start_time"] = [20.25, 30.0]
        rem["stop_time"] = [20.625, 30.5]
        ry = f.create_group("acquisition/CompassDirection/ry")
        ticks = np.array([0, 1, 2, 6, 12, 16, 17, 18, 24, 25, 26])
        ry["timestamps"] = start + ticks / 32
        ry["data"] = np.deg2rad([350, 0, 10, 0, 80, 10, 0, 350, 0, 0, 0])
        units = f.create_group("units")
        units["location"] = [b"thalamus", b"adn"]
        units["spike_times"] = [
            start + 0.5, start, start + 0.25, 20.5, 20.25, 30.25,
            start + 0.75, start + 0.125, 30.0, 30.5,
        ]
        units["spike_times_index"] = [6, 10]

    session = load_session(str(path), bin_s=0.25)
    assert (session.wake_start, session.wake_stop) == (start, start + 0.85)
    np.testing.assert_array_equal(session.unit_group, ["other", "adn"])
    np.testing.assert_array_equal(session.t, start + np.array([0.0, 0.5]))
    np.testing.assert_array_equal(session.counts, [[1, 1], [1, 0]])
    np.testing.assert_allclose(np.exp(1j * session.theta), 1.0, atol=1e-14)
    np.testing.assert_allclose(session.ahv, np.deg2rad([320, -320]))
    np.testing.assert_array_equal(session.rem_t, [20.25, 30, 30.25])
    np.testing.assert_array_equal(session.rem_counts, [[1, 0], [0, 1], [1, 0]])
    sparse = load_session(str(path), bin_s=0.25, min_samples=1)
    assert sparse.t[1] == start + 0.25
    assert np.isnan(sparse.ahv[1])


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("sqrt_center", [[-2, 0, 0], [4, 1, 0], [2, 0, 0]]),
        ("zscore", [[-1, 0, 0], [2, 2, 0], [1, 0, 0]]),
    ],
)
def test_preprocess_uses_train_rows_only(mode, expected):
    from tgml.data import preprocess

    counts = np.array([[1, 0, 4], [49, 1, 4], [25, 0, 4]])
    train = np.array([0, 2])
    transformed = preprocess(counts, train, mode=mode, var_floor=0.25)
    assert transformed.dtype == np.float64
    np.testing.assert_allclose(transformed, expected)
    counts[1] = 900
    changed = preprocess(counts, train, mode=mode, var_floor=0.25)
    np.testing.assert_array_equal(changed[train], transformed[train])
