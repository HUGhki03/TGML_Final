"""Expand the storyboard's placeholders without converting rounded strings."""
import json
from pathlib import Path
import re

from video.timing import ROOT


def macros(path: Path) -> dict[str, str]:
    """Read the report's named definitions, preserving sign and precision."""
    return dict(re.findall(r"^\\@namedef\{rv@([^}]+)\}\{([^{}]*)\}$",
                           path.read_text(encoding="utf-8"), re.MULTILINE))


def resolve(item: str, values: dict[str, str], meta: dict) -> str:
    """Expand one on-screen line, failing closed on unknown placeholders."""
    def replace(match: re.Match) -> str:
        name = match[1]
        try:
            if name.startswith("meta."):
                return str(meta[name[5:]])
            return values[name]
        except KeyError as exc:
            raise ValueError(f"Unknown video placeholder {{{name}}}") from exc

    result = re.sub(r"\{([^{}]+)\}", replace, item)
    if "{" in result or "}" in result:
        raise ValueError(f"Malformed video placeholder in {item}")
    return result


def storyboard_values() -> dict[str, str]:
    """Resolve report values and the one explicitly identified pilot comparison."""
    values = macros(ROOT / "results/full/numbers.tex")
    # The angle head in numbers.tex is a different readout. Match GRAE's
    # natural-coverage kNN row using the registered source of report Table 2.
    table = json.loads((ROOT / "results/full/h2_table2.json").read_text())
    supervised, = [row["knn"] for row in table["rows"]
                   if row["coverage"] == "natural" and row["model"] == "sup"]
    probe = json.loads((ROOT / "feasibility_probe/probe_results.json").read_text())
    pilot = probe["G_topology"]["circular_coordinate_dreimac"]["density_filtered_cloud"]
    values.update(
        supervisedKnn=f"{supervised:.1f}",
        pilot=f"{pilot['test_block_sector_balanced_mae_deg']:.1f}",
        margin=f"{float(values['cfg-stats-margin_deg']):g}",
        guard=f"{float(values['cfg-splits-guard_s']):g}",
        lagMinutes=f"{float(values['cfg-nuisance-decoy_lag_s']) / 60:g}",
    )
    return values
