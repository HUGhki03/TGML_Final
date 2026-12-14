"""Verify the archived video inputs without constructing or fitting any models.

The display archive holds dense training snapshots and paired decoy windows
that cannot be recovered from the published summary tables alone. Its manifest
records both the archive hash and the input hashes from its original creation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "video/cache"
FULL = ROOT / "results/full"
PREDICTIONS = FULL / "h2_predictions.npz"


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_cache() -> dict:
    """Check the snapshot archive and the frozen sources of the displayed data."""
    archive = CACHE / "data.npz"
    manifest = CACHE / "data.json"
    if not archive.is_file() or not manifest.is_file():
        raise ValueError("Restore video/cache/data.npz and data.json from the display archive")
    record = json.loads(manifest.read_text())
    if _digest(archive) != record.get("sha256"):
        raise ValueError("video/cache/data.npz does not match its manifest")
    sources = [
        PREDICTIONS, FULL / "numbers.tex", FULL / "h2_gaps.json", FULL / "h5_symmetry.json",
        FULL / "h3_budget.json", FULL / "h4_titration.json", ROOT / "configs/frozen.yaml",
        ROOT / "feasibility_probe/probe_results.json",
    ]
    for path in sources:
        name = path.relative_to(ROOT).as_posix()
        if _digest(path) != record["inputs"].get(name):
            raise ValueError(f"{name} differs from the source of the archived display data")
    return record


def arm_codes(data: dict) -> np.ndarray:
    """Read the four natural-coverage codes in the clip's held-out row order.

    Returns
    -------
    np.ndarray
        Shape (4, windows, 2), in AE, GRAE, supervised, hybrid order.
    """
    with np.load(PREDICTIONS, allow_pickle=False) as predictions:
        if not (np.array_equal(predictions["f0_theta"], data["theta0"])
                and np.array_equal(predictions["f0_test_idx"], data["test_idx"])):
            raise ValueError("The archived code and the input bars use different test rows")
        codes = np.stack([predictions[f"f0_s0_natural_{arm}_code"]
                          for arm in ("ae", "grae", "sup", "hybrid")])
    if codes.shape != (4, len(data["theta0"]), 2) or not np.isfinite(codes).all():
        raise ValueError("Expected four complete, finite held-out 2-D codes")
    return codes


if __name__ == "__main__":
    info = verify_cache()
    print(f"Verified the display archive and frozen results for {info['test_windows']} "
          "held-out windows. No models fitted.")
