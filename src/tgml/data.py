"""Window spike trains and head-direction tracking from the project NWB session."""

from dataclasses import dataclass

import h5py
import numpy as np


@dataclass
class Session:
    """Binned wake and REM activity in the original NWB unit order.

    Attributes
    ----------
    counts, rem_counts : ndarray
        Integer spike counts of shape (n_wake, n_units) and (n_rem, n_units).
    theta, ahv : ndarray
        Wake circular mean in radians and signed angular velocity in rad/s,
        each of shape (n_wake,). Velocity is NaN without a valid frame pair.
    t, rem_t : ndarray
        Window starts in session seconds, of shape (n_wake,) and (n_rem,).
    unit_group : ndarray
        Anatomical group ("adn" or "other") for each of the n_units columns.
    wake_start, wake_stop : float
        Recorded bounds of the full wake epoch, in session seconds.
    """

    counts: np.ndarray
    theta: np.ndarray
    t: np.ndarray
    ahv: np.ndarray
    unit_group: np.ndarray
    rem_counts: np.ndarray
    rem_t: np.ndarray
    wake_start: float
    wake_stop: float


def _wake_interval(epochs: h5py.Group) -> tuple[float, float]:
    tags = epochs["tags"].asstr()[:]
    matches = np.flatnonzero(tags == "wake")
    if "tags_index" in epochs:
        # Ragged tags_index holds cumulative end offsets within the flat tags.
        tag_ends = epochs["tags_index"][:]
        matches = np.unique(np.searchsorted(tag_ends, matches, side="right"))
    if matches.size != 1:
        raise ValueError("the session must have exactly one wake epoch")
    i = matches.item()
    return float(epochs["start_time"][i]), float(epochs["stop_time"][i])


def _edges(start: float, stop: float, bin_s: float) -> np.ndarray:
    # Allow for roundoff when a nominally integral interval is stored in seconds.
    n = int(np.floor((stop - start) / bin_s + 1e-9))
    return start + bin_s * np.arange(n + 1)


def _spike_trains(units: h5py.Group) -> list[np.ndarray]:
    ends = units["spike_times_index"][:].astype(np.int64)
    times = units["spike_times"][:]
    return [np.sort(times[a:b]) for a, b in zip(np.r_[0, ends[:-1]], ends)]


def _counts(spikes: list[np.ndarray], edges: np.ndarray) -> np.ndarray:
    counts = np.empty((len(edges) - 1, len(spikes)), dtype=np.int64)
    for u, times in enumerate(spikes):
        counts[:, u] = np.diff(np.searchsorted(times, edges))
    return counts


def load_wake_grid(nwb_path: str, bin_s: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Bin every unit on the wake clock, including bins with missing tracking.

    Parameters
    ----------
    nwb_path : str
        Path to the session NWB file.
    bin_s : float
        Width of each half-open bin in seconds.

    Returns
    -------
    counts : (n_grid, n_units) ndarray
        Integer spike counts in the original NWB unit order.
    starts : (n_grid,) ndarray
        Complete window starts in session seconds, anchored at wake onset.
    """
    if not np.isfinite(bin_s) or bin_s <= 0:
        raise ValueError("bin_s must be finite and positive")
    with h5py.File(nwb_path, "r") as f:
        edges = _edges(*_wake_interval(f["intervals/epochs"]), bin_s)
        spikes = _spike_trains(f["units"])
    return _counts(spikes, edges), edges[:-1]


def _tracking_windows(
    times: np.ndarray, angles: np.ndarray, edges: np.ndarray, min_samples: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(edges) - 1
    bins = np.searchsorted(edges, times, side="right") - 1
    inside = (bins >= 0) & (bins < n) & np.isfinite(angles)
    bins, samples = bins[inside], angles[inside]
    keep = np.bincount(bins, minlength=n) >= min_samples
    sin_sum = np.bincount(bins, weights=np.sin(samples), minlength=n)
    cos_sum = np.bincount(bins, weights=np.cos(samples), minlength=n)
    tau = 2 * np.pi
    theta = np.arctan2(sin_sum[keep], cos_sum[keep]) % tau
    theta[theta == tau] = 0.0  # A tiny negative angle can round up to 2 pi.

    # A pair crossing a bin edge belongs to the bin containing its midpoint.
    dt = np.diff(times)
    mid_bin = np.searchsorted(edges, times[:-1] + dt / 2, side="right") - 1
    delta = (np.diff(angles) + np.pi) % tau - np.pi
    max_dt = 2 * np.median(dt) if dt.size else 0.0
    good = ((dt > 0) & (dt < max_dt) & np.isfinite(delta)
            & (mid_bin >= 0) & (mid_bin < n))
    pairs = np.bincount(mid_bin[good], minlength=n)
    total = np.bincount(mid_bin[good], weights=delta[good] / dt[good], minlength=n)
    ahv = np.divide(total, pairs, where=pairs > 0, out=np.full(n, np.nan))
    return keep, theta, ahv[keep]


def load_session(nwb_path: str, bin_s: float = 0.2, min_samples: int = 3) -> Session:
    """Load spike counts in full, half-open windows aligned to each epoch.

    Parameters
    ----------
    nwb_path : str
        Path to the session NWB file.
    bin_s : float
        Width of each wake and REM window, in seconds.
    min_samples : int
        Minimum number of finite tracking samples for retaining a wake window.

    Returns
    -------
    Session
        Wake and REM windows, with matching unit columns in both matrices.
    """
    if not np.isfinite(bin_s) or bin_s <= 0 or min_samples < 1:
        raise ValueError("bin_s and min_samples must be positive")
    with h5py.File(nwb_path, "r") as f:
        units = f["units"]
        spikes = _spike_trains(units)
        locations = units["location"].asstr()[:]
        if not np.all(np.isin(locations, ["adn", "thalamus"])):
            raise ValueError("expected unit locations 'adn' and 'thalamus'")
        unit_group = np.where(locations == "adn", "adn", "other")
        wake_start, wake_stop = _wake_interval(f["intervals/epochs"])
        wake_edges = _edges(wake_start, wake_stop, bin_s)
        ry = f["acquisition/CompassDirection/ry"]
        keep, theta, ahv = _tracking_windows(
            ry["timestamps"][:].astype(np.float64), ry["data"][:].astype(np.float64),
            wake_edges, min_samples,
        )
        rem = f["intervals/rem"]
        rem_edges = [
            _edges(a, b, bin_s)
            for a, b in zip(rem["start_time"][:], rem["stop_time"][:])
        ]

    if rem_edges:
        rem_counts = np.concatenate([_counts(spikes, e) for e in rem_edges])
        rem_t = np.concatenate([e[:-1] for e in rem_edges])
    else:
        rem_counts = np.empty((0, len(spikes)), dtype=np.int64)
        rem_t = np.empty(0)
    return Session(
        counts=_counts(spikes, wake_edges)[keep],
        theta=theta,
        t=wake_edges[:-1][keep],
        ahv=ahv,
        unit_group=unit_group,
        rem_counts=rem_counts,
        rem_t=rem_t,
        wake_start=wake_start,
        wake_stop=wake_stop,
    )


def preprocess(
    counts: np.ndarray, train_idx: np.ndarray, mode: str = "sqrt_center",
    var_floor: float = 0.01,
) -> np.ndarray:
    """Transform all rows using the mean and variance of the training rows.

    Parameters
    ----------
    counts : ndarray
        Nonnegative (n_windows, n_units) spike counts.
    train_idx : ndarray
        (n_train,) indices of the rows used to estimate per-unit statistics.
    mode : str
        "sqrt_center" subtracts the training mean of square-root counts.
        "zscore" also divides by the floored training standard deviation.
    var_floor : float
        Positive lower bound on the variance of square-root counts in zscore mode.

    Returns
    -------
    ndarray
        Transformed (n_windows, n_units) float64 array.
    """
    if mode not in ("sqrt_center", "zscore"):
        raise ValueError(f"unknown preprocessing mode: {mode!r}")
    counts = np.asarray(counts)
    if counts.ndim != 2 or np.any(counts < 0):
        raise ValueError("counts must be a nonnegative window-by-unit matrix")
    x = np.sqrt(counts, dtype=np.float64)
    train = x[train_idx]
    if train.ndim != 2 or not len(train):
        raise ValueError("train_idx must select at least one training row")
    x -= train.mean(axis=0)
    if mode == "zscore":
        if not np.isfinite(var_floor) or var_floor <= 0:
            raise ValueError("var_floor must be finite and positive")
        x /= np.sqrt(np.maximum(train.var(axis=0), var_floor))
    return x
