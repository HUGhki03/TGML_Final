"""Generate the report's LaTeX number macros from a single experiment run."""

import argparse
import csv
from collections import Counter
from collections.abc import Iterator
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import NamedTemporaryFile

from tgml.config import load_config, project_root


CURVATURE_MODELS = {
    "ae": "Ae", "grae": "Grae", "sup": "Sup", "hybrid": "Hyb",
    "poisson_grae": "Pois", "surrogate_grae": "Surr",
}


ALIASES = {
    "phateT": "cfg-phate-t",
    "steps": "cfg-model-steps",
    "nShuffles": "cfg-topology-n_shuffles",
    "nBoot": "cfg-stats-n_boot",
    "margin": "cfg-stats-margin_deg",
    "GMfoldMin": "h2_gaps-grae-G_M-fold_range-0",
    "GMfoldMax": "h2_gaps-grae-G_M-fold_range-1",
    "aeGI": "h2_gaps-ae-G_I-diff",
    "aeGO": "h2_gaps-ae-G_O-diff",
    **{
        prefix + suffix: f"{source}-{key}"
        for prefix, source, suffixes in (
            ("Cthree", "h3_budget-C3", ("", "Lo", "Hi")),
            ("Cfour", "h4_titration-C4", ("", "Lo", "Hi")),
            ("xGM", "x1_poisson_tuning_control-grae_gaps_deg-asymmetric_poisson-G_M",
             ("", "lo", "hi")),
        )
        for suffix, key in zip(suffixes, ("diff", "lo", "hi"), strict=True)
    },
    **{
        gap.replace("_", "") + suffix: f"h2_gaps-grae-{gap}-{key}"
        for gap in ("G_I", "G_O", "G_M")
        for suffix, key in (("", "diff"), ("lo", "lo"), ("hi", "hi"),
                            ("class", "classification"))
    },
}

_ESCAPES = str.maketrans({
    **{c: "\\" + c for c in "#$%&_{}"},
    "\\": r"\textbackslash{}", "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}", "<": r"\textless{}", ">": r"\textgreater{}",
})


def _number(key: str, value: int | float) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "n/a"
    if key == "p" or key.startswith("p_"):
        return "$<$0.001" if value < 0.001 else f"{value:.3f}"
    if (key.endswith("_frac") or "share" in key) and 0 <= value <= 1:
        return f"{100 * value:.1f}"
    if isinstance(value, int):
        result = f"{value:,}".replace(",", "{,}")
    elif abs(value) >= 1:
        result = f"{value:.1f}"
    else:
        result = f"{value:.3g}"
    return result.replace("-", "$-$")


def flatten(name: str, value: object, key: str = "") -> Iterator[tuple[str, str]]:
    """Yield macro names and formatted values below a JSON or config node."""
    if isinstance(value, dict):
        for child, item in value.items():
            if child != "provenance":
                yield from flatten(f"{name}-{child}", item, str(child))
    elif isinstance(value, list):
        if len(value) <= 20:
            for index, item in enumerate(value):
                yield from flatten(f"{name}-{index}", item, str(index))
    elif isinstance(value, bool):
        yield name, str(value).lower()
    elif isinstance(value, (int, float)):
        try:
            formatted = _number(key, value)
        except OverflowError:
            # A float-formatted leaf can exceed the float range of its TeX format.
            return
        yield name, formatted
    elif isinstance(value, str) and len(value) <= 40 and "\n" not in value and "\r" not in value:
        yield name, value.translate(_ESCAPES)


_DUPLICATE = object()


def _read_result(path: Path) -> object:
    def record(pairs: list[tuple[str, object]]) -> dict:
        # A plain dict silently discards duplicate keys, including H2 fold IDs.
        fields = {}
        for key, value in pairs:
            fields[key] = _DUPLICATE if key in fields else value
        return fields

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=record)


def _mapping(data: dict, *path: str) -> dict:
    for key in path:
        data = data.get(key)
        if not isinstance(data, dict):
            return {}
    return data


def _records(data: dict, key: str) -> Iterator[dict]:
    rows = data.get(key)
    if isinstance(rows, list):
        yield from (row for row in rows if isinstance(row, dict))


def _record(data: dict, rows: str, **keys: object) -> dict:
    """Find a table row by its scientific identifiers, independent of export order."""
    return next((row for row in _records(data, rows)
                 if all(row.get(k) == v for k, v in keys.items())), {})


def _complete_folds(counts: Counter[str], expected: set[str], source: str, width: float) -> bool:
    missing = expected - counts.keys()
    duplicated = {fold for fold, count in counts.items() if count > 1}
    unexpected = counts.keys() - expected
    problems = [f"{label} folds {', '.join(sorted(ids))}"
                for label, ids in (("missing", missing), ("duplicated", duplicated),
                                   ("unexpected", unexpected)) if ids]
    if problems:
        print(f"Warning: {source}.json at {width:g} s: {'; '.join(problems)}", file=sys.stderr)
    return not problems


def _fold_rows(data: dict, source: str, width: float, expected: set[str]) -> list[dict]:
    rows = [row for row in _records(data.get(source, {}), "rows")
            if row.get("bin_s") == width and type(row.get("fold")) is int]
    counts = Counter(str(row["fold"]) for row in rows)
    return rows if _complete_folds(counts, expected, source, width) else []


def _numeric(value: object, location: str) -> int | float | None:
    """Validate a numeric alias input before formatting or arithmetic."""
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return value
        except OverflowError:
            pass
    print(f"Warning: {location} requires a finite number", file=sys.stderr)
    return None


def _direct_aliases(data: dict, macros: dict, config: dict) -> dict:
    values = {}
    for alias, path in ALIASES.items():
        source, *keys = path.split("-")
        filename = "frozen.yaml" if source == "cfg" else f"{source}.json"
        value = config if source == "cfg" else data.get(source)
        for key in keys:
            if isinstance(value, list) and key.isdecimal() and int(key) < len(value):
                value = value[int(key)]
            else:
                value = value.get(key) if isinstance(value, dict) else None
        location = f"{filename} {'.'.join(keys)}"
        if keys[-1] == "classification":
            valid = isinstance(value, str)
            if not valid:
                print(f"Warning: {location} requires a classification", file=sys.stderr)
        else:
            valid = _numeric(value, location) is not None
        values[alias] = macros.get(path) if valid else None
        if valid and source == "h2_gaps" and (
            keys[-1] in {"diff", "lo", "hi"} or "-fold_range-" in path
        ):
            values[alias] = f"{value:.1f}".replace("-", "$-$")
    return values


def _fold_lag_max(lag: dict, folds: set[str], n_seeds: int) -> float | None:
    by_fold = _mapping(lag, "by_fold")
    peaks = []
    for fold in folds | by_fold.keys():
        train = _mapping(by_fold, fold, "sampled_train_by_seed")
        if len(train) != n_seeds:
            return None
        records = [("test", _mapping(by_fold, fold, "test"))]
        records.extend((f"sampled_train_by_seed.{seed}", _mapping(train, seed))
                       for seed in train)
        for key, record in records:
            value = _numeric(record.get("max_abs"),
                             f"h4_titration.json nuisance.lag_corr.by_fold.{fold}.{key}.max_abs")
            if value is None:
                return None
            peaks.append(value)
    return max(peaks, default=None)


def _curvature_aliases(source: dict) -> dict[str, str | None]:
    """Expose descriptive curvature summaries for all fits and matched unit turns."""
    values: dict[str, str | None] = {}

    def add(alias, path, places=2):
        *parents, key = path.split(".")
        location = f"x2_curvature.json {path}"
        value = _numeric(_mapping(source, *parents).get(key), location)
        if places == 0 and value is not None and type(value) is not int:
            print(f"Warning: {location} requires an integer", file=sys.stderr)
            value = None
        if value is None:
            values[alias] = None
        else:
            text = str(value) if places == 0 else f"{value:.{places}f}"
            values[alias] = text.replace("-", "$-$")
        return value

    def spread(alias, path, places=2):
        for suffix, field in (("", "mean"), ("Min", "min"), ("Max", "max")):
            add(alias + suffix, f"{path}.{field}", places)

    primary = add("curvK", "harmonics.primary", 0)
    if not source:
        return values
    sensitivity = add("curvKsens", "harmonics.sensitivity", 0)
    q = "isoperimetric_quotient"
    unit_q = "isoperimetric_quotient_unit_turning"
    turns = "total_abs_curvature"
    arms = ("ae", "grae", "sup", "hybrid")
    if primary is not None:
        natural = f"summary.K{primary}.natural"
        paired = f"paired.K{primary}.natural"
        add("curvFits", f"{natural}.grae.n_fits", 0)
        for model, suffix in CURVATURE_MODELS.items():
            path = f"{natural}.{model}"
            spread("curvQ" + suffix, f"{path}.{unit_q}")
            add("curvQall" + suffix, f"{path}.{q}.mean")
            spread("curvT" + suffix, f"{path}.{turns}")
            add("curvUnit" + suffix, f"{path}.n_unit_turning", 0)
            add("curvNullQ" + suffix, f"{path}.noise_floor.{q}.min")
            add("curvNullT" + suffix, f"{path}.noise_floor.{turns}.max")
            if model in arms:
                add("curvGapQ" + suffix, f"{path}.noise_gap.{q}.min")
                add("curvGapT" + suffix, f"{path}.noise_gap.{turns}.min")
                add("curvBelow" + suffix, f"{path}.noise_gap.{q}.n_below", 0)
            if model in ("grae", "poisson_grae", "surrogate_grae"):
                add("curvScat" + suffix, f"{path}.rms_residual_rel.mean")

        ordering = f"{natural}.grae.ordering_gap_deg"
        add("curvGOunitMax", f"{ordering}.unit_turning.max", 1)
        add("curvGOloopMin", f"{ordering}.other_turning.min", 1)
        add("curvGOloopMax", f"{ordering}.other_turning.max", 1)
        add("curvGOloopN", f"{ordering}.other_turning.n_fits", 0)
        add("curvDScatSurrPoisPos",
            f"{paired}.surrogate_grae_minus_poisson_grae.rms_residual_rel.n_positive", 0)
        for pair, suffix in (
            ("hybrid_minus_grae", "HybGrae"),
            ("sup_minus_grae", "SupGrae"),
            ("poisson_grae_minus_grae", "PoisGrae"),
            ("surrogate_grae_minus_poisson_grae", "SurrPois"),
            ("surrogate_grae_minus_grae", "SurrGrae"),
        ):
            path = f"{paired}.{pair}"
            spread("curvDQ" + suffix, f"{path}.{q}")
            add(f"curvDQ{suffix}Pos", f"{path}.{q}.n_positive", 0)
            if pair != "surrogate_grae_minus_grae":
                spread("curvDQU" + suffix, f"{path}.{unit_q}")
                add(f"curvDQU{suffix}Pos", f"{path}.{unit_q}.n_positive", 0)
                add(f"curvDQU{suffix}N", f"{path}.{unit_q}.n_fits", 0)

        scarce = f"paired.K{primary}.13to1.hybrid_minus_grae"
        add("curvDQUHybGraeScarce", f"{scarce}.{unit_q}.mean")
        add("curvDQUHybGraeScarcePos", f"{scarce}.{unit_q}.n_positive", 0)
        add("curvDQUHybGraeScarceN", f"{scarce}.{unit_q}.n_fits", 0)
        add("curvDQHybGraeScarcePos", f"{scarce}.{q}.n_positive", 0)
        add("curvUnitGraeScarce", f"summary.K{primary}.13to1.grae.n_unit_turning", 0)

    if sensitivity is not None and f"K{sensitivity}" in _mapping(source, "summary"):
        for model, suffix in CURVATURE_MODELS.items():
            path = f"summary.K{sensitivity}.natural.{model}"
            add(f"curvQ{suffix}Sens", f"{path}.{unit_q}.mean")
            add(f"curvT{suffix}Sens", f"{path}.{turns}.mean")
            if model in arms:
                add(f"curvGapQ{suffix}Sens", f"{path}.noise_gap.{q}.min")
        add("curvDQUHybGraeSens", f"paired.K{sensitivity}.natural.hybrid_minus_grae.{unit_q}.mean")

    add("neuralK", "neural_ring.harmonics_max", 0)
    add("neuralFits", "neural_ring.recorded.summary.natural.n_fits", 0)
    for population, alias in (("recorded", "neuralT"), ("symmetrized", "neuralTSym")):
        spread(alias, f"neural_ring.{population}.summary.natural.{turns}", 1)
    return values


def _prose_aliases(data: dict, macros: dict, config: dict, full: bool) -> dict[str, str]:
    # make_tables imports _number for its percentage and p-value formatting.
    from make_tables import NA, _fmt

    width = config["data"]["bin_s"]
    folds = range(config["splits"]["n_blocks"]) if full else config["folds"]
    expected = set(map(str, folds))  # JSON object keys in H2's by_fold are strings.
    audit = _fold_rows(data, "h1_table1", width, expected)
    ring = _fold_rows(data, "h1_residuals", width, expected)
    metric_gap = _mapping(data, "h2_gaps", "grae", "G_M")
    by_fold = _mapping(metric_gap, "by_fold")
    counts = Counter({fold: 2 if value is _DUPLICATE else 1 for fold, value in by_fold.items()
                      if value is _DUPLICATE or _numeric(
                          value, f"h2_gaps.json grae.G_M.by_fold.{fold}") is not None})
    complete = _complete_folds(counts, expected, "h2_gaps", width)
    values = _direct_aliases(data, macros, config)
    if not complete:
        values["GMfoldMin"] = values["GMfoldMax"] = NA
    for source, rows, fields in (
        ("h1_table1", audit, (
            ("hdShare", "supra_poisson_share_frac", "pct"),
            ("sqrtShare", "sqrt_total_share_frac", "pct"), ("loopFp", "p_filtered", "p"),
            ("dreiRigid", "dreimac_rigid_mae_deg", "deg"),
            ("dreiMono", "dreimac_monotone_mae_deg", "deg"),
            ("loopF", "loop_ratio_filtered", "ratio"), ("loopFnull", "null_max_filtered", "ratio"),
            ("loopU", "loop_ratio_unfiltered", "ratio"), ("loopUnull", "null_max_unfiltered", "ratio"),
        )),
        ("h1_residuals", ring, (("ringRigid", "ring_rigid_mae_deg", "deg"),
                                ("ringMono", "ring_monotone_mae_deg", "deg"))),
    ):
        for alias, key, kind in fields:
            raw = [_numeric(r.get(key), f"{source}.json fold {r['fold']} {key}") for r in rows]
            if raw and None not in raw:
                average = mean(raw)
                values[alias] = f"{average:.2f}" if kind == "ratio" else _fmt(average, kind)
            else:
                values[alias] = NA

    natural_bayes = _record(data.get("h2_table2", {}), "rows", coverage="natural", model="bayes")
    values["bayes"] = _fmt(_numeric(natural_bayes.get("head"), "h2_table2.json natural.bayes.head"))
    natural_grae = _record(data.get("h2_table2", {}), "rows", coverage="natural", model="grae")
    values["graeKnn"] = _fmt(_numeric(natural_grae.get("knn"), "h2_table2.json natural.grae.knn"))
    holm = data.get("contrasts_holm", {})
    for alias, key in (("CtwoHolm", "C2"), ("CthreeHolm", "C3")):
        values[alias] = _fmt(_numeric(holm.get(key), f"contrasts_holm.json {key}"), "p")

    budget = data.get("h3_budget", {})
    for alias, labels, model, readout in (
        ("hybHeadTwelve", 12, "hybrid", "head"), ("supHeadTwelve", 12, "sup", "head"),
        ("bayesTwelve", 12, "bayes", "direct"), ("graeRigidTwelve", 12, "grae", "rigid"),
        ("graeRigidFull", config["splits"]["n_train"], "grae", "rigid"),
        ("hybHeadFull", config["splits"]["n_train"], "hybrid", "head"),
        ("supHeadFull", config["splits"]["n_train"], "sup", "head"),
    ):
        score = _record(budget, "scores", n_labels=labels, model=model, readout=readout)
        values[alias] = _fmt(_numeric(score.get("sb_mae_deg"),
                                      f"h3_budget.json {labels}.{model}.{readout}.sb_mae_deg"))

    for prefix, model, readout in (("hyb", "hybrid", "head"), ("sup", "sup", "head"),
                                   ("bayes", "bayes", "direct"), ("graeRigid", "grae", "rigid")):
        row = _record(data, "budget_csv", n_labels="12", model=model, readout=readout)
        fields = [("Unlab", "unlabeled_sector_mae_deg")]
        if readout == "head":
            fields.append(("Lab", "labeled_sector_mae_deg"))
        for suffix, field in fields:
            try:
                value = float(row[field])
            except (KeyError, ValueError, TypeError):
                value = None
            location = f"h3_budget.csv 12.{model}.{readout}.{field}"
            values[prefix + suffix + "Twelve"] = _fmt(_numeric(value, location))

    titration = data.get("h4_titration", {})
    for alias, operation, key in (
        ("Buntuned", "untuned", "B_deg"), ("BdecoySixteen", "decoy_16", "B_deg"),
        ("BdecoyTwentyFour", "decoy_24", "B_deg"), ("BdecoyThirtyOne", "decoy_31", "B_deg"),
        ("Bscrambled", "scrambled", "B_deg"), ("BscrambledLo", "scrambled", "B_lo_deg"),
        ("BscrambledHi", "scrambled", "B_hi_deg"),
    ):
        dose = _record(titration, "doses", operation=operation)
        values[alias] = _fmt(_numeric(dose.get(key), f"h4_titration.json {operation}.{key}"))
    decoy = _record(titration, "doses", operation="decoy_31")
    share = _numeric(decoy.get("grae_share_following"), "h4_titration.json decoy_31.grae_share_following")
    values["followThirtyOne"] = _fmt(share, "pct").removesuffix(".0")

    lag = _mapping(titration, "nuisance", "lag_corr")
    session = _numeric(_mapping(lag, "session_wide").get("max_abs"),
                       "h4_titration.json nuisance.lag_corr.session_wide.max_abs")
    values["lagRsession"] = f"{session:.2g}" if session is not None else NA
    peak = _fold_lag_max(lag, expected, config["seeds"]["n_seeds"])
    values["lagRfoldMax"] = f"{peak:.2f}" if peak is not None else NA

    winding = data.get("h2_code_diagnostics", {})
    for alias, model in (("windAE", "ae"), ("windGRAE", "grae")):
        row = _record(winding, "summary", coverage="natural", model=model)
        share = _numeric(row.get("unit_winding_share"),
                         f"h2_code_diagnostics.json natural.{model}.unit_winding_share")
        values[alias] = f"{100 * share:.0f}" if share is not None else NA

    zscore = data.get("h4_untuned_zscore", {})
    delta = _mapping(zscore, "results", "zscore", "delta")
    for suffix, key in (("", "diff"), ("lo", "lo"), ("hi", "hi")):
        value = _numeric(delta.get(key), f"h4_untuned_zscore.json results.zscore.delta.{key}")
        values["zUntunedDB" + suffix] = f"{value:.2g}".replace("-", "$-$") if value is not None else NA
    share = _numeric(_mapping(zscore, "untuned_session_variance_share").get("zscore"),
                     "h4_untuned_zscore.json untuned_session_variance_share.zscore")
    values["zUntunedShare"] = _fmt(share, "pct")

    symmetry = data.get("h5_symmetry", {})
    fisher = _mapping(symmetry, "fisher_speed", "grae_by_coverage", "natural")
    location = "h5_symmetry.json fisher_speed.grae_by_coverage.natural"
    fits = _numeric(fisher.get("n_fits"), f"{location}.n_fits")
    values["fisherFits"] = str(fits) if type(fits) is int else NA
    for suffix, key in (("", "mean"), ("Min", "min"), ("Max", "max")):
        rho = _numeric(_mapping(fisher, "spearman_rho").get(key), f"{location}.spearman_rho.{key}")
        values["fisherRho" + suffix] = f"{rho:.2f}".replace("-", "$-$") if rho is not None else NA
    surrogate = _mapping(symmetry, "grae_metric_gap_deg", "natural", "surrogate")
    for suffix, key in (("", "diff"), ("lo", "lo"), ("hi", "hi")):
        value = _numeric(surrogate.get(key), f"h5_symmetry.json grae_metric_gap_deg.natural.surrogate.{key}")
        values["surGM" + suffix] = f"{value:.2f}".replace("-", "$-$") if value is not None else NA
    for suffix, key in (("", "estimate"), ("Lo", "lo"), ("Hi", "hi")):
        value = _numeric(_mapping(symmetry, "gamma").get(key), f"h5_symmetry.json gamma.{key}")
        values["gamma" + suffix] = _fmt(value, "decimal")
    for alias, model, readout in (("aeScarceKnn", "ae", "knn"), ("bayesScarce", "bayes", "direct")):
        penalty = _record(symmetry, "scarce_quadrant_penalties", model=model, readout=readout)
        values[alias] = _fmt(_numeric(penalty.get("diff"), f"h5_symmetry.json {model}.{readout}.diff"))

    values.update(_curvature_aliases(_mapping(data, "x2_curvature")))
    if full:
        calibration = _mapping(data, "calibration_fold1", "C1")
        lo, hi = (_numeric(calibration.get(k), f"calibration/h2_fold1/h2_gaps.json C1.{k}")
                  for k in ("lo", "hi"))
        values["marginHW"] = f"{(hi - lo) / 2:.2f}" if lo is not None and hi is not None else NA

    missing = [name for name, value in values.items() if value in (None, NA, "n/a")]
    if missing:
        print("Warning: missing source for " + ", ".join(missing), file=sys.stderr)
    return {name: value for name, value in values.items() if name not in missing}


def main() -> None:
    """Write sorted definitions atomically and optionally list them on stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=("smoke", "full"), required=True)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    results = project_root() / "results"
    directory = results / args.run
    if not directory.is_dir():
        print(f"Warning: missing results directory {directory}", file=sys.stderr)
        return
    config = load_config(smoke=args.run == "smoke")
    macros = dict(flatten("cfg", config))
    data = {}
    files = sorted(directory.glob("*.json"))
    freeze = results / "calibration" / "freeze.json"
    if freeze.is_file():
        files.append(freeze)
    for path in files:
        result = _read_result(path)
        macros.update(flatten(path.stem, result))
        if isinstance(result, dict):
            data[path.stem] = result
    calibration = results / "calibration" / "h2_fold1" / "h2_gaps.json"
    if args.run == "full" and calibration.is_file():
        result = _read_result(calibration)
        if isinstance(result, dict):
            data["calibration_fold1"] = result
    budget_csv = directory / "h3_budget.csv"
    if budget_csv.is_file():
        with budget_csv.open(encoding="utf-8", newline="") as source:
            data["budget_csv"] = list(csv.DictReader(source))
    macros.update(_prose_aliases(data, macros, config, full=args.run == "full"))

    entries = sorted(macros.items())
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                           delete=False, delete_on_close=False) as output:
        try:
            output.write("% Generated by report/make_numbers.py.\n")
            for name, value in entries:
                output.write(r"\@namedef{rv@%s}{%s}" % (name, value) + "\n")
            output.close()
            os.replace(output.name, directory / "numbers.tex")
        finally:
            Path(output.name).unlink(missing_ok=True)
    if args.list:
        for name, value in entries:
            print(name, value, sep="\t")


if __name__ == "__main__":
    main()
