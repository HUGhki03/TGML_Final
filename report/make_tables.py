"""Typeset compact report tables from a single run's exported JSON summaries."""

import argparse
import json
import math
import os
from operator import gt, lt
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from make_numbers import CURVATURE_MODELS, _mapping, _number
from tgml.config import load_config, project_root


NA = "--"
DEG = r"$^\circ$"
RULE = r"\midrule"
ARMS = ("ae", "grae", "sup", "hybrid")
MODELS = {
    "ae": "AE", "grae": "GRAE", "sup": "Supervised AE", "hybrid": "Hybrid",
    "pca": "PCA-2", "phate": "PHATE-2", "ridge": "Ridge (31-D)",
    "bayes": "Bayes (31-D)", "shifted": "Time-shifted labels", "chance": "Chance",
    "sup_iw": "Supervised AE (IW)",
}
READOUTS = ("rigid", "monotone", "knn", "affine", "head")
MODEL_HEADER = ("Model", "R0 rigid", "R1 monotone", "R2 kNN", "Affine", "Head", "Recon. MSE")
GAPS = ("G_I", "G_O", "G_M")
C3_DEFINITION = "Sup. $-$ hybrid head, 12"
SOURCES = ("h1_table1", "h2_table2", "h2_gaps", "contrasts", "contrasts_holm",
           "h3_budget", "h4_titration", "h5_symmetry", "s1_sensitivity",
           "x1_poisson_tuning_control")


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _fmt(value, kind="deg"):
    if not _finite(value):
        return NA
    if kind == "p":
        return _number("p", value)
    if kind == "pct" and 0 <= value <= 1:
        return _number("share", value)
    if kind == "pct":
        value *= 100  # A supra-Poisson share can legitimately exceed one.
    places = 3 if kind == "decimal" else 1
    return f"{value:.{places}f}".replace("-", "$-$")


def _range(lo, hi, kind="deg"):
    if not all(map(_finite, (lo, hi))):
        return NA
    return f"{_fmt(lo, kind)}--{_fmt(hi, kind)}"


def _ci(record, keys=("diff", "lo", "hi"), kind="deg"):
    value, lo, hi = (record.get(k) for k in keys)
    if value is None and lo is None and hi is None:
        return NA
    return f"{_fmt(value, kind)} [{_fmt(lo, kind)}, {_fmt(hi, kind)}]"


def _row(*cells):
    return " & ".join(cells) + r" \\"


def _span(n, label):
    return rf"\multicolumn{{{n}}}{{@{{}}l@{{}}}}{{{label}}}"


def _table(columns, lines, setup=""):
    return "\n".join([r"\begingroup\footnotesize\setlength{\tabcolsep}{2.5pt}%",
                      setup + rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}\toprule",
                      *lines, r"\bottomrule", r"\end{tabular}\endgroup%", ""])


def _summary(rows, key, kind="deg", spread=False):
    values = [r.get(key) for r in rows]
    if not values or not all(map(_finite, values)):
        return NA
    result = _fmt(mean(values), kind)
    if spread and len(values) > 1:
        result += f" ({_range(min(values), max(values), kind)})"
    return result


def _at_width(data, width):
    return [r for r in data.get("rows", []) if r.get("bin_s") == width]


def _loop_cell(rows, key):
    # The loop and its null are computed once on the wake cloud at each width.
    ratio = _summary(rows, f"loop_ratio_{key}", "decimal")
    null = _summary(rows, f"null_max_{key}", "decimal")
    p = _summary(rows, f"p_{key}", "p")
    return f"{ratio} ({null}, {p})"


def _audit(data, width):
    audit = _at_width(data, width)
    lines = [_row("Quantity", "Estimate"), RULE,
             _row(r"HD share of supra-Poisson variance (\%), mean (fold range)",
                  _summary(audit, "supra_poisson_share_frac", "pct", spread=True)),
             _row(r"HD share of square-root-count variance (\%)",
                  _summary(audit, "sqrt_total_share_frac", "pct"))]
    for key in ("filtered", "unfiltered"):
        lines.append(_row(f"Loop ratio, {key} (null maximum, $p$)", _loop_cell(audit, key)))
    lines.append(_row(f"Circular coordinate (DREiMac), rigid / monotone MAE ({DEG})",
                      " / ".join(_summary(audit, f"dreimac_{r}_mae_deg")
                                 for r in ("rigid", "monotone"))))
    return _table("lr", lines)


def _model_row(index, coverage, model, labels=MODELS):
    row = index.get((coverage, model), {})
    return _row(labels[model], *(_fmt(row.get(k)) for k in READOUTS),
                _fmt(row.get("recon_mse"), "decimal"))


def _models(index):
    labels = {**MODELS, "sup": "Sup. AE", "shifted": "Shifted labels"}
    lines = [_row("Model", "R0", "R1", "R2", "Aff.", "Head", "MSE")]
    for group in (ARMS, ("pca", "phate"), ("ridge", "bayes", "shifted", "chance")):
        lines += [RULE, *(_model_row(index, "natural", model, labels) for model in group)]
    return _table("lrrrrrr", lines)


def _fold_range(record):
    bounds = record.get("fold_range")
    if not bounds or len(bounds) != 2:
        return NA
    if len(record.get("by_fold", {})) == 1:
        return _fmt(bounds[0])
    return _range(*bounds)


def _seed_range(scores):
    if not scores or not all(map(_finite, scores.values())):
        return NA
    values = scores.values()
    if len(values) == 1:
        return _fmt(min(values))
    return _range(min(values), max(values))


def _contrast_reading(p, margin, stability, *conditions):
    """Read a directional contrast, including the two required components of C2."""
    estimates = [record.get("diff") for record, direction in conditions]
    in_direction = all(map(_finite, estimates)) and all(
        direction(record["diff"], margin) for record, direction in conditions)
    # To falsify a prediction below the margin, even the lower bound must exceed it.
    # For a prediction above the margin, the upper bound must fall below it.
    bounds = [(record.get("lo" if direction is lt else "hi"), direction)
              for record, direction in conditions]
    if _finite(p) and p < .05 and in_direction:
        reading = "supported"
    elif any(_finite(bound) and direction(margin, bound) for bound, direction in bounds):
        reading = "falsified"
    elif _finite(p) and all(map(_finite, estimates)) and all(_finite(b) for b, _ in bounds):
        reading = "unresolved"
    else:
        reading = NA
    return reading + "; unstable" if stability.get("unstable") else reading


def _contrasts(data, margin):
    gaps = data["h2_gaps"]
    raw, holm = data["contrasts"], data["contrasts_holm"]
    lines = [_row("Quantity", "Definition", rf"Estimate [95\% CI] ({DEG})",
                  f"Fold range ({DEG})", f"Seed range ({DEG})", "$p$ raw", "$p$ Holm", "Reading"), RULE]

    def add(label, definition, record, spread, seeds, p, adjusted, reading):
        lines.append(_row(label, definition, _ci(record), _fold_range(spread),
                          _seed_range(seeds), _fmt(p, "p"), _fmt(adjusted, "p"), reading))

    for model in ("grae", "ae"):
        if model == "ae":
            lines.append(RULE)
        for gap, definition in zip(GAPS, (r"R2 $-$ sup. R2", r"R1 $-$ R2", r"R0 $-$ R1")):
            record = gaps.get(model, {}).get(gap, {})
            label = f"{model.upper()} $G_{gap[-1]}$"
            reading = record.get("classification") or NA
            if record.get("unstable"):
                reading += ", unstable"
            p = adjusted = None
            if model == "grae" and gap == "G_I":
                label += " (C1)"
                p, adjusted = raw.get("C1"), holm.get("C1")
                c1 = gaps.get("C1", {})
                reading += "; C1 " + _contrast_reading(adjusted, margin, c1, (c1, lt))
            add(label, definition, record, record, record.get("by_seed_index"), p, adjusted, reading)
        if model == "grae":
            c2 = gaps.get("C2", {})
            c3 = data["h3_budget"].get("C3", {})
            c4 = data["h4_titration"].get("C4", {})
            records = (
                ("C2", rf"$G_O<{margin:g},\,G_M>{margin:g}$", {}, c2,
                 [(c2.get("G_O", {}), lt), (c2.get("G_M", {}), gt)]),
                ("C3", C3_DEFINITION, c3, c3, [(c3, gt)]),
                ("C4", r"$B_{\rm decoy}-B_{\rm scr}$, $\rho=1$", c4, c4.get("spread", {}),
                 [(c4, gt)]),
            )
            for label, definition, record, spread, conditions in records:
                adjusted = holm.get(label)
                seeds = None if label == "C2" else spread.get("by_seed")
                add(label, definition, record, spread, seeds, raw.get(label), adjusted,
                    _contrast_reading(adjusted, margin, spread, *conditions))
    return _table("llrrrrrl", lines)


def _coverage(index, symmetry, control):
    lines = [_row(*MODEL_HEADER)]
    for key, title in (("balanced", "Balanced"), ("13to1", "13:1")):
        lines += [RULE, _row(_span(7, f"{title} coverage, MAE ({DEG}) and reconstruction MSE"))]
        models = (*ARMS, "bayes") if key == "balanced" else (*ARMS, "sup_iw", "bayes")
        lines += [_model_row(index, key, model) for model in (*models, "shifted")]
    penalties = {(r.get("model"), r.get("readout")): r.get("diff")
                 for r in symmetry.get("scarce_quadrant_penalties", [])}
    lines += [RULE, _row(_span(7, f"Scarce-quadrant penalty, 13:1 minus balanced ({DEG})"))]
    for model, label in MODELS.items():
        values = [_fmt(penalties.get((model, r))) for r in READOUTS]
        if (model, "direct") in penalties:
            values[-1] = _fmt(penalties[model, "direct"])
        lines.append(_row(label, *values, NA))
    lines += [RULE, _row(_span(7, r"Density exponent $\gamma$ [95\% CI]\quad " +
                               _ci(symmetry.get("gamma", {}), ("estimate", "lo", "hi"), "decimal")))]
    coverages = (("natural", "Natural"), ("balanced", "Balanced"), ("13to1", "13:1"))
    fisher = symmetry.get("fisher_speed", {}).get("grae_by_coverage", {})
    for coverage, label in coverages:
        record = fisher.get(coverage, {})
        rho = record.get("spearman_rho", {})
        count = record.get("n_fits")
        estimate = NA
        if all(_finite(rho.get(key)) for key in ("mean", "min", "max")):
            fit_label = "fit" if count == 1 else "fits"
            estimate = (f"{rho['mean']:.2f} ({rho['min']:.2f}--{rho['max']:.2f}, "
                        f"{count} {fit_label})")
        lines.append(_row(_span(7, rf"Arc-length share vs Fisher speed, GRAE, {label.lower()}: "
                                   rf"Spearman $r_s$ {estimate}")))
    lines += [_row(_span(7, rf"GRAE metric gap ({DEG}), paired estimates [95\% CI]")),
              _row("Coverage", _span(2, "Recorded"), _span(2, "Symmetrized"),
                   _span(2, "Recorded $-$ symmetrized"))]
    for coverage, label in coverages:
        gaps = symmetry.get("grae_metric_gap_deg", {}).get(coverage, {})
        lines.append(_row(label, *(_span(2, _ci(gaps.get(key, {})))
                                   for key in ("real", "surrogate", "real_minus_surrogate"))))
    poisson = control.get("grae_gaps_deg", {}).get("asymmetric_poisson", {})
    lines.append(_row(_span(7, "Natural, own tuning with Poisson noise (post hoc): $G_M$ "
                            + _ci(poisson.get("G_M", {})))))
    return _table("lrrrrrr", lines)


def _curvature_range(record, places=2):
    values = [record.get(key) for key in ("mean", "min", "max")]
    if not all(_finite(v) and not isinstance(v, bool) for v in values):
        return NA
    avg, lo, hi = (f"{v:.{places}f}".replace("-", "$-$") for v in values)
    return f"{avg} ({lo}--{hi})"


def _neural_ring(ring):
    recorded = _mapping(ring, "recorded", "summary", "natural")
    symmetrized = _mapping(ring, "symmetrized", "summary", "natural")
    units, limit, fits = ring.get("n_units"), ring.get("harmonics_max"), recorded.get("n_fits")
    dimension = f"{units}-D" if type(units) is int else "--{}-D"
    bound = rf"$K\le{limit}$" if type(limit) is int else r"$K\le$--"
    count = str(fits) if type(fits) is int else NA
    recorded_t = _curvature_range(_mapping(recorded, "total_abs_curvature"), 1)
    symmetrized_t = _curvature_range(_mapping(symmetrized, "total_abs_curvature"), 1)
    return (f"Neural tuning ring ({dimension}, per-unit {bound}, {count} fits), "
            rf"total abs.\ curvature in turns: recorded {recorded_t}; symmetrized {symmetrized_t}"
            r"; any non-planar ring has $T>1$, so not comparable with the codes")


def _curvature(data):
    labels = {**MODELS, "poisson_grae": "GRAE, Poisson, recorded tuning",
              "surrogate_grae": "GRAE, Poisson, symmetrized tuning"}
    lines = [_row("Code", r"Turning $\pm1$", r"Isoperimetric $Q$ (turning $\pm1$ fits)",
                  r"Total abs.\ curvature (turns)")]
    orders = _mapping(data, "harmonics")
    primary, sensitivity = orders.get("primary"), orders.get("sensitivity")
    if type(primary) is not int:
        # Without the primary order, even a partial export gets the empty template.
        data, primary = {}, None
    blocks = [(primary, "as the arc-length shares")]
    if type(sensitivity) is int and f"K{sensitivity}" in _mapping(data, "summary"):
        blocks.append((sensitivity, "sensitivity"))
    for order, title in blocks:
        label = f"$K={order}$" if order is not None else "$K=$" + NA
        lines += [RULE, _row(_span(4, f"Fourier order {label} ({title})"))]
        natural = _mapping(data, "summary", f"K{order}", "natural")
        for model in CURVATURE_MODELS:
            record = _mapping(natural, model)
            unit, fits = record.get("n_unit_turning"), record.get("n_fits")
            count = f"{unit}/{fits}" if type(unit) is int and type(fits) is int else NA
            q = _mapping(record, "isoperimetric_quotient_unit_turning")
            turns = _mapping(record, "total_abs_curvature")
            lines.append(_row(labels[model], count, _curvature_range(q), _curvature_range(turns)))

    lines += [RULE, _row(_span(4, _neural_ring(_mapping(data, "neural_ring"))))]
    return _table("lrrr", lines)


def _budget(data, budgets):
    scores = {(r.get("n_labels"), r.get("model"), r.get("readout")): r
              for r in data.get("scores", [])}
    lines = [_row("$n_L$", "Sup. AE head", "Hybrid head", "GRAE R0", "GRAE R2",
                  "Ridge", "Bayes"), RULE]
    columns = (("sup", "head"), ("hybrid", "head"), ("grae", "rigid"),
               ("grae", "knn"), ("ridge", "direct"), ("bayes", "direct"))

    def score_row(label, n, field):
        return _row(label, *(_fmt(scores.get((n, model, readout), {}).get(field))
                             for model, readout in columns))

    for n in budgets:
        lines.append(score_row(str(n), n, "sb_mae_deg"))
    lines += [RULE, score_row("12, labeled sectors", 12, "labeled_sector_mae_deg"),
              score_row("12, unlabeled sectors", 12, "unlabeled_sector_mae_deg")]
    c3 = data.get("C3", {})
    bracket = data.get("adjacent_budget_bracket")
    interval = "--".join(str(v) for v in bracket) if bracket else NA
    lines += [RULE, _row(_span(7, rf"C3, {C3_DEFINITION} ({DEG}), "
                               r"estimate [95\% CI]\quad " + _ci(c3))),
              _row(_span(7, rf"Adjacent budgets bracketing agreement (labels)\quad {interval}"))]
    return _table("rrrrrrr", lines)


def _titration(data, config):
    doses = {r.get("operation"): r for r in data.get("doses", [])}
    units = config["data"]["expected_units"]
    names = [("untuned", f"Untuned ({units['other']})"),
             *((f"decoy_{k}", f"Decoy ($k={k}$)") for k in config["nuisance"]["decoy_k"]),
             ("scrambled", f"Scrambled ({units['adn']})")]
    arms = ["grae"]
    if any("hybrid_share_following" in dose for dose in doses.values()):
        arms.append("hybrid")
    lines = [_row("Added units", r"$\rho$", rf"$B$ [95\% CI] ({DEG})",
                  *(rf"{MODELS[arm]} fits following decoy (\%)" for arm in arms)), RULE]
    for key, label in names:
        dose = doses.get(key, {})
        lines.append(_row(label, _fmt(dose.get("rho"), "decimal"),
                          _ci(dose, ("B_deg", "B_lo_deg", "B_hi_deg")),
                          *(_fmt(dose.get(f"{arm}_share_following"), "pct") for arm in arms)))
    return _table("lrr" + "p{92pt}" * len(arms), lines)


def _binwidth(data, widths):
    lines = [_row("Bin (ms)", r"Supra-Poisson share (\%), mean (fold range)", r"Sqrt-count share (\%)",
                  "Loop, filtered", "Unfiltered"), RULE]
    for width in widths:
        rows = _at_width(data, width)
        lines.append(_row(str(round(1000 * width)),
                          _summary(rows, "supra_poisson_share_frac", "pct", spread=True),
                          _summary(rows, "sqrt_total_share_frac", "pct", spread=True),
                          _loop_cell(rows, "filtered"),
                          _loop_cell(rows, "unfiltered")))
    return _table("rp{94pt}rrr", lines)


def _condition_label(condition):
    if condition == "main":
        return "Registered"
    if condition == "zscore":
        return "Z-scored inputs"
    parameter, value = condition.split("=")
    return rf"$\lambda_{parameter[-1]}={value}$"


def _sensitivity(data, config):
    rows = {(r.get("condition"), r.get("arm"), r.get("readout")): r
            for r in data.get("rows", [])}
    # Derive the registered panels from config so a missing source cell stays visible.
    arms = config["model"]["arms"]
    conditions = {"main": ARMS, "zscore": ARMS}
    for param, model in (("lam_g", "grae"), ("lam_s", "sup")):
        for weight in config["model"]["sensitivity_lambdas"]:
            if weight != arms[model][param]:
                conditions[f"{param}={weight}"] = (model, "hybrid")
    lines = [_row(_span(6, rf"Fold {data.get('fold', NA)}, natural occupancy. "
                        rf"MAE ({DEG}) with seed range in parentheses.")),
             _row(_span(6, r"Each variant shows its difference from registered [95\% CI], "
                        "then its seed range.")),
             _row("Encoder", "R0 rigid", "R1 monotone", "R2 kNN", "Affine", "Head")]
    for condition, models in conditions.items():
        lines += [RULE, _row(_span(6, _condition_label(condition)))]
        for model in models:
            scores, intervals, ranges = [], [], []
            for readout in READOUTS:
                r = rows.get((condition, model, readout), {})
                if r:
                    seed_range = _range(r.get("seed_min_deg"), r.get("seed_max_deg"))
                    scores.append(f"{_fmt(r.get('mae_deg'))} ({seed_range})")
                else:
                    scores.append(NA)
                intervals.append(_ci(r, ("delta_deg", "delta_lo_deg", "delta_hi_deg")))
                ranges.append(_range(r.get("delta_seed_min_deg"), r.get("delta_seed_max_deg")))
            label = "Sup. AE" if model == "sup" else MODELS[model]
            lines.append(_row(label, *scores))
            if condition != "main":
                lines.extend([_row(r"$\Delta$", *intervals), _row("Seed range", *ranges)])
    lines += [RULE, _row(_span(6, rf"GRAE gaps ({DEG}), estimate [95\% CI], "
                               "seed range and classification.")),
              _row("Condition", "$G_I$", _span(2, "$G_O$"), _span(2, "$G_M$"))]
    for condition, models in conditions.items():
        if "grae" not in models:
            continue
        records = data.get("gaps", {}).get(condition, {})
        estimates, readings = [], []
        for gap in GAPS:
            r = records.get(gap, {})
            values = list(r.get("by_seed", {}).values())
            spread = _range(min(values), max(values)) if values and all(map(_finite, values)) else NA
            estimates.append(_ci(r))
            readings.append(f"{spread}, {r.get('classification', NA)}")
        for label, cells in ((_condition_label(condition), estimates), ("", readings)):
            lines.append(_row(label, cells[0], _span(2, cells[1]), _span(2, cells[2])))
    # Fixed columns let a long signed interval wrap at its comma. Tighten only
    # the row struts to leave space for those extra lines on a single page.
    return _table("l*{5}{p{64pt}}", lines, r"\renewcommand{\arraystretch}{0.87}")


def write_tables(directory: Path, config: dict) -> None:
    """Write nine tabular snippets, replacing each file atomically in directory."""
    data = {}
    for name in (*SOURCES, "x2_curvature"):
        path = directory / f"{name}.json"
        data[name] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    index = {(r.get("coverage"), r.get("model")): r for r in data["h2_table2"].get("rows", [])}
    tables = {
        "table1": _audit(data["h1_table1"], config["data"]["bin_s"]),
        "table2": _models(index),
        "contrasts": _contrasts(data, config["stats"]["margin_deg"]),
        "appendix_coverage": _coverage(index, data["h5_symmetry"], data["x1_poisson_tuning_control"]),
        "appendix_curvature": _curvature(_mapping(data, "x2_curvature")),
        "appendix_budget": _budget(data["h3_budget"], config["label_budget"]["n_labels"]),
        # Keep the registered dose grid visible even when a smoke run skips a dose.
        "appendix_titration": _titration(data["h4_titration"], load_config()),
        "appendix_sensitivity": _sensitivity(data["s1_sensitivity"], config),
        "appendix_binwidth": _binwidth(data["h1_table1"], config["audit"]["bin_widths_s"]),
    }
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in tables.items():
        with NamedTemporaryFile("w", encoding="utf-8", dir=directory, delete_on_close=False) as tmp:
            tmp.write(content)
            tmp.close()
            os.replace(tmp.name, directory / f"report_{name}.tex")


def main() -> None:
    """Build report tables for the selected results directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, choices=("smoke", "full"))
    args = parser.parse_args()
    write_tables(project_root() / "results" / args.run, load_config(smoke=args.run == "smoke"))


if __name__ == "__main__":
    main()
