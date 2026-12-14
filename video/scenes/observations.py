"""Read the paired C3 interval and H4 scatter directly, without display fits."""
from __future__ import annotations

import json
from typing import Sequence

import numpy as np

from video.timing import ROOT

FULL = ROOT / "results/full"


def scatter(source: dict, doses: Sequence[int]) -> dict[str, np.ndarray]:
    """Match archived GRAE fits by fold and actual seed across all doses.

    Returns
    -------
    dict
        fit_keys (fits, 2) gives fold and seed, fit_errors (doses, fits, 2)
        gives tracked and delayed circular errors in degrees, and following
        (doses, fits) is the archived decision on the matched test windows.
    """
    seeds = source["provenance"]["seeds"]
    keys = sorted((int(fold), seed) for fold, group in seeds.items() for seed in group)
    names = ["baseline", *(f"decoy_{k}" for k in doses[1:])]
    fits = {name: {} for name in names}
    for row in source["fits"]:
        name = row["operation"]
        if row["model"] != "grae" or name not in fits:
            continue
        key = row["fold"], row["seed"]
        if key in fits[name]:
            raise ValueError(f"duplicate GRAE fit for {name}, {key}")
        fits[name][key] = row
    errors = np.empty((len(names), len(keys), 2))
    following = np.empty(errors.shape[:2], dtype=bool)
    for i, name in enumerate(names):
        rows = fits[name]
        if not keys or len(rows) != len(keys) or rows.keys() != set(keys):
            raise ValueError(f"Unexpected GRAE fit identities for {name}")
        for j, key in enumerate(keys):
            row = rows[key]
            x, y = row["matched_real_mae_deg"], row["decoy_mae_deg"]
            if not np.isfinite([x, y]).all() or row["follows_decoy"] is not (y < x):
                raise ValueError(f"Invalid follows_decoy for {name}, {key}")
            errors[i, j] = x, y
            following[i, j] = row["follows_decoy"]
        dose, = [d for d in source["doses"] if d["operation"] == name]
        if dose["k"] != doses[i] or not np.isclose(
                following[i].mean(), dose["grae_share_following"], atol=1e-12, rtol=0):
            raise ValueError(f"GRAE dose or following share disagrees for {name}")
    return dict(fit_keys=np.array(keys), fit_errors=errors, following=following)


def observations(doses: Sequence[int], first_budget: int) -> dict[str, np.ndarray]:
    """Load the paired C3 (estimate, low, high) in degrees and H4 fit arrays."""
    h3 = json.loads((FULL / "h3_budget.json").read_text())
    h4 = json.loads((FULL / "h4_titration.json").read_text())
    if (h3["provenance"]["smoke"] or h4["provenance"]["smoke"]
            or h3["provenance"]["nwb_sha256"] != h4["provenance"]["nwb_sha256"]):
        raise ValueError("C3 and H4 must come from the same full session")
    c3 = h3["C3"]
    benefit = np.array([c3[k] for k in ("diff", "lo", "hi")])
    if (c3["n_labels"] != first_budget or not np.isfinite(benefit).all()
            or not benefit[1] <= benefit[0] <= benefit[2]):
        raise ValueError("Invalid paired interval for the first label budget")
    return dict(benefit=benefit, **scatter(h4, doses))
