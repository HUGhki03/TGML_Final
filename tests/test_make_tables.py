"""Check the compact tables against the archived experimental results."""

import json
from pathlib import Path

import pytest

from tgml.config import load_config

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "results/smoke"
FULL = ROOT / "results/full"
NAMES = ("table1", "table2", "contrasts", "appendix_coverage", "appendix_budget",
         "appendix_titration", "appendix_sensitivity", "appendix_binwidth",
         "appendix_curvature")


def read_json(name, directory=SMOKE):
    return json.loads((directory / f"{name}.json").read_text())


@pytest.fixture
def generate(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "report"))
    assert (ROOT / "report/make_tables.py").is_file(), "Missing compact table generator"
    from make_tables import write_tables

    def run(replacements=None):
        for source in SMOKE.glob("*.json"):
            (tmp_path / source.name).write_bytes(source.read_bytes())
        for name, data in (replacements or {}).items():
            path = tmp_path / f"{name}.json"
            if data is None:
                path.unlink(missing_ok=True)
            else:
                path.write_text(json.dumps(data))
        write_tables(tmp_path, load_config(smoke=True))
        return {key: (tmp_path / f"report_{key}.tex").read_text() for key in NAMES}

    return run


def rows(table):
    return [line.removesuffix(r" \\").split(" & ") for line in table.splitlines()
            if " & " in line and line.endswith(r" \\")]


CURVATURE_LABELS = ["AE", "GRAE", "Supervised AE", "Hybrid",
                    "GRAE, Poisson, recorded tuning", "GRAE, Poisson, symmetrized tuning"]


@pytest.fixture
def curvature():
    def block(q, turns):
        models = ("ae", "grae", "sup", "hybrid", "poisson_grae", "surrogate_grae")
        return {"natural": {
            model: {
                "n_fits": 20, "n_unit_turning": n,
                "isoperimetric_quotient": {"mean": .62, "min": .42, "max": .92},
                "isoperimetric_quotient_unit_turning": {"mean": q, "min": q - .1, "max": q + .1},
                "total_abs_curvature": {"mean": turns, "min": turns - .1, "max": turns + .2},
            } for model, n in zip(models, (16, 17, 18, 19, 20, 15), strict=True)
        }}

    def population(avg, lo, hi):
        return {"summary": {"natural": {
            "n_fits": 20, "total_abs_curvature": {"mean": avg, "min": lo, "max": hi}}}}

    return {
        "harmonics": {"primary": 6, "sensitivity": 4},
        "summary": {"K4": block(.744, 1.131), "K6": block(.8, 1.2)},
        "neural_ring": {"n_units": 31, "harmonics_max": 8,
                        "recorded": population(3, 2.5, 3.5),
                        "symmetrized": population(2.32, 2.18, 2.4)},
    }


def test_curvature_blocks_and_neural_ring(generate, curvature):
    table = generate({"x2_curvature": curvature})["appendix_curvature"]
    assert r"\begin{tabular}{@{}lrrr@{}}" in table
    head, primary, sensitivity, neural = table.split("\\midrule\n")
    assert rows(head) == [["Code", r"Turning $\pm1$", r"Isoperimetric $Q$ (turning $\pm1$ fits)",
                           r"Total abs.\ curvature (turns)"]]
    for block, title, q, turns in (
        (primary, "$K=6$ (as the arc-length shares)", "0.80 (0.70--0.90)", "1.20 (1.10--1.40)"),
        (sensitivity, "$K=4$ (sensitivity)", "0.74 (0.64--0.84)", "1.13 (1.03--1.33)"),
    ):
        assert block.startswith(r"\multicolumn{4}{@{}l@{}}{Fourier order " + title + r"} \\")
        assert rows(block) == [[label, count, q, turns] for label, count in zip(
            CURVATURE_LABELS, ("16/20", "17/20", "18/20", "19/20", "20/20", "15/20"), strict=True)]
    assert neural.startswith(
        r"\multicolumn{4}{@{}l@{}}{Neural tuning ring (31-D, per-unit $K\le8$, 20 fits), "
        r"total abs.\ curvature in turns: recorded 3.0 (2.5--3.5); symmetrized 2.3 (2.2--2.4)"
        r"; any non-planar ring has $T>1$, so not comparable with the codes} \\")


def test_curvature_missing_cells_and_no_sensitivity_summary(generate, curvature):
    del curvature["summary"]["K4"]
    models = curvature["summary"]["K6"]["natural"]
    del models["hybrid"]
    models["ae"]["n_unit_turning"] = 0
    models["ae"]["isoperimetric_quotient_unit_turning"] = dict.fromkeys(("mean", "min", "max"))
    models["grae"]["total_abs_curvature"]["max"] = float("inf")
    table = generate({"x2_curvature": curvature})["appendix_curvature"]
    assert table.count("Fourier order") == 1 and "sensitivity" not in table
    assert rows(table)[1] == ["AE", "0/20", "--", "1.20 (1.10--1.40)"]
    assert rows(table)[2] == ["GRAE", "17/20", "0.80 (0.70--0.90)", "--"]
    assert rows(table)[4] == ["Hybrid", "--", "--", "--"]


def test_curvature_absent_or_missing_primary_preserves_other_tables(generate, curvature):
    present = generate({"x2_curvature": curvature})
    del curvature["harmonics"]["primary"]
    for source in (None, curvature):
        output = generate({"x2_curvature": source})
        table = output.pop("appendix_curvature")
        assert len(output) == 8 and output == {k: present[k] for k in output}
        assert table.count("Fourier order") == 1
        assert "Fourier order $K=$-- (as the arc-length shares)" in table
        assert rows(table)[1:] == [[label, "--", "--", "--"] for label in CURVATURE_LABELS]
        assert (r"Neural tuning ring (--{}-D, per-unit $K\le$--, -- fits), "
                r"total abs.\ curvature in turns: recorded --; symmetrized --") in table


def degree(x):
    return f"{x:.1f}".replace("-", "$-$")


def pval(x):
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def check_table2(table, directory):
    header, *output = rows(table)
    assert header == ["Model", "R0", "R1", "R2", "Aff.", "Head", "MSE"]
    data = {r["model"]: r for r in read_json("h2_table2", directory)["rows"]
            if r["coverage"] == "natural"}
    models = [("AE", "ae"), ("GRAE", "grae"), ("Sup. AE", "sup"),
              ("Hybrid", "hybrid"), ("PCA-2", "pca"), ("PHATE-2", "phate"),
              ("Ridge (31-D)", "ridge"), ("Bayes (31-D)", "bayes"),
              ("Shifted labels", "shifted"), ("Chance", "chance")]
    assert [row[0] for row in output] == [label for label, key in models]
    for (_, model), (_, *cells) in zip(models, output, strict=True):
        r = data[model]
        values = [r[k] for k in ("rigid", "monotone", "knn", "affine", "head")]
        expected = ["--" if x is None else degree(x) for x in values]
        expected.append("--" if r["recon_mse"] is None else f"{r['recon_mse']:.3f}")
        assert cells == expected


def test_every_table2_cell_uses_the_natural_pooled_score(generate):
    check_table2(generate()["table2"], SMOKE)


def test_shifted_coverage_scores_and_penalty_use_knn(generate):
    scores = {r["coverage"]: r["knn"] for r in read_json("h2_table2")["rows"]
              if r["model"] == "shifted"}
    penalty = next(r["diff"] for r in read_json("h5_symmetry")["scarce_quadrant_penalties"]
                   if (r["model"], r["readout"]) == ("shifted", "knn"))
    shifted = [r[1:] for r in rows(generate()["appendix_coverage"])
               if r[0] == "Time-shifted labels"]
    assert shifted == [["--", "--", degree(x), "--", "--", "--"]
                       for x in (scores["balanced"], scores["13to1"], penalty)]


def test_contrasts_reading_column_is_single_line(generate):
    assert r"\begin{tabular}{@{}llrrrrrl@{}}" in generate()["contrasts"]


def test_every_contrast_uses_paired_interval_range_and_direction(generate):
    gaps = read_json("h2_gaps")
    raw, holm = read_json("contrasts"), read_json("contrasts_holm")
    c3, c4 = read_json("h3_budget")["C3"], read_json("h4_titration")["C4"]
    output = rows(generate()["contrasts"])[1:]
    expected = []
    for model in ("grae", "ae"):
        for gap in ("G_I", "G_O", "G_M"):
            r = gaps[model][gap]
            c = "C1" if (model, gap) == ("grae", "G_I") else None
            reading = r["classification"]
            if c:
                reading += "; C1 supported"
            p = raw.get(c)
            label = f"{model.upper()} ${gap}$" + (" (C1)" if c else "")
            expected.append((label, r, r["fold_range"], p, holm.get(c), reading))
        if model == "grae":
            for c, r, spread in (("C2", {}, []), ("C3", c3, c3["fold_range"]),
                                 ("C4", c4, c4["spread"]["fold_range"])):
                reading = {"C2": "unresolved", "C3": "unresolved", "C4": "supported"}[c]
                expected.append((c, r, spread, raw[c], holm[c], reading))
    assert len(output) == len(expected)
    for row, (label, r, spread, p, adjusted, reading) in zip(output, expected, strict=True):
        interval = "--"
        if r:
            interval = f"{degree(r['diff'])} [{degree(r['lo'])}, {degree(r['hi'])}]"
        assert row[0] == label
        assert row[2:4] == [interval, degree(spread[0]) if spread else "--"]
        assert row[5:] == [pval(p) if p is not None else "--",
                          pval(adjusted) if adjusted is not None else "--", reading]


def test_missing_keys_and_unstable_fold_range(generate):
    models = read_json("h2_table2")
    del models["rows"][0]["rigid"]
    c3 = read_json("h3_budget")
    del c3["C3"]["by_seed"]
    c3["C3"].update(fold_range=[2, 9], by_fold={"0": 2, "1": 9}, unstable=True)
    out = generate({"h2_table2": models, "h3_budget": c3, "contrasts_holm": {},
                    "s1_sensitivity": {}, "h1_table1": {}, "h5_symmetry": {},
                    "x1_poisson_tuning_control": {}})
    assert rows(out["table2"])[1][1] == "--"
    row = next(row for row in rows(out["contrasts"]) if row[0] == "C3")
    assert row[3] == "2.0--9.0"
    assert row[4] == row[6] == "--" and "unstable" in row[7]
    assert r"(post hoc): $G_M$ --" in out["appendix_coverage"]
    assert "--" in out["appendix_sensitivity"]


@pytest.mark.parametrize("folds,c1_unstable,reading", [
    ((-6, -2), False, "closed, unstable; C1 supported"),
    ((2, 6), True, "closed, unstable; C1 supported; unstable"),
])
def test_gap_and_c1_show_their_own_stability(generate, folds, c1_unstable, reading):
    gaps = read_json("h2_gaps")
    for record, unstable in ((gaps["grae"]["G_I"], True), (gaps["C1"], c1_unstable)):
        record.update(by_fold=dict(enumerate(folds)), fold_range=list(folds),
                      diff=sum(folds) / 2, unstable=unstable)
    result = rows(generate({"h2_gaps": gaps})["contrasts"])
    combined = next(row for row in result if row[0] == "GRAE $G_I$ (C1)")
    assert combined[-1] == reading


def test_both_c3_tables_print_the_registered_difference(generate):
    tables = generate()
    c3 = read_json("h3_budget")["C3"]
    definition = "Sup. $-$ hybrid head, 12"
    interval = f"{degree(c3['diff'])} [{degree(c3['lo'])}, {degree(c3['hi'])}]"
    row = next(row for row in rows(tables["contrasts"]) if row[0] == "C3")
    assert row[1:3] == [definition, interval]
    appendix = next(line for line in tables["appendix_budget"].splitlines() if "C3" in line)
    assert definition in appendix and interval in appendix


@pytest.mark.parametrize("diff,lo,hi,holm,expected", [
    (6, 5.1, 7, .049, "supported"),
    (5, 4, 6, .049, "unresolved"),
    (4, 3, 4.9, .9, "falsified"),
    (4, 3, 5, .9, "unresolved"),
    (6, 5.1, 7, .05, "unresolved"),
])
def test_c3_reading_at_registered_thresholds(generate, diff, lo, hi, holm, expected):
    budget = read_json("h3_budget")
    budget["C3"].update(diff=diff, lo=lo, hi=hi)
    result = rows(generate({"h3_budget": budget, "contrasts_holm": {"C3": holm}})["contrasts"])
    assert next(row[-1] for row in result if row[0] == "C3") == expected


@pytest.mark.parametrize("contrast,component,diff,lo,hi,expected", [
    ("C1", None, 6, 5.1, 7, "falsified"),
    ("C1", None, 6, 5, 7, "unresolved"),
    ("C2", "G_O", 6, 5.1, 7, "falsified"),
    ("C2", "G_M", 4, 3, 4.9, "falsified"),
    ("C2", "G_M", 4, 3, 5, "unresolved"),
    ("C4", None, 4, 3, 4.9, "falsified"),
])
def test_opposing_interval_and_contrasts_own_instability(
        generate, contrast, component, diff, lo, hi, expected):
    source = "h4_titration" if contrast == "C4" else "h2_gaps"
    data = read_json(source)
    record = data[contrast]
    (record[component] if component else record).update(diff=diff, lo=lo, hi=hi)
    record.get("spread", record)["unstable"] = True
    output = rows(generate({source: data, "contrasts_holm": {contrast: .8}})["contrasts"])
    row = next(r for r in output if contrast in r[0])
    prefix = "closed; C1 " if contrast == "C1" else ""
    assert row[-1] == f"{prefix}{expected}; unstable"


def test_fold_summaries_exclude_other_widths(generate):
    data = {"rows": [
        dict(bin_s=width, fold=i, supra_poisson_share_frac=value)
        for width, i, value in [(0.2, 0, .50), (.2, 1, .70), (1., 0, .10)]]}
    tables = generate({"h1_table1": data})
    result = rows(tables["table1"])
    assert result[1][0].endswith(r"(\%), mean (fold range)")
    assert r"Supra-Poisson share (\%), mean (fold range)" in tables["appendix_binwidth"]
    assert result[1][1] == "60.0 (50.0--70.0)"


def test_appendices_preserve_distinct_seed_ranges_and_missing_dose(generate):
    data = read_json("s1_sensitivity")
    zscore = next(r for r in data["rows"] if r["condition"] == "zscore")
    zscore.update(delta_seed_min_deg=-7.34, delta_seed_max_deg=8.95)
    data["gaps"]["main"]["G_I"]["by_seed"] = {"0": -1.74, "1": 4.32}
    data["gaps"]["main"]["G_I"]["by_seed_index"] = {"0": -1.74, "1": 4.32}
    out = generate({"s1_sensitivity": data})
    assert "$-$7.3--8.9" in out["appendix_sensitivity"]
    assert "$-$1.7--4.3" in out["appendix_sensitivity"]
    dose = next(r for r in rows(out["appendix_titration"]) if "24" in r[0])
    assert dose[1:] == ["--"] * 4


@pytest.mark.parametrize("hybrid", [True, False])
def test_following_shares_use_each_arms_own_fits(generate, hybrid):
    dose = dict(operation="decoy_31", share_following=.3, grae_share_following=.6,
                sup_share_following=.2)
    if hybrid:
        dose["hybrid_share_following"] = .1
    table = rows(generate({"h4_titration": {"doses": [dose]}})["appendix_titration"])
    headers = [r"GRAE fits following decoy (\%)"]
    values = ["60.0"]
    if hybrid:
        headers.append(r"Hybrid fits following decoy (\%)")
        values.append("10.0")
    assert table[0][3:] == headers
    assert next(row[3:] for row in table if "$k=31$" in row[0]) == values


def test_wide_sensitive_intervals_still_fit_a_neurips_page(generate, tmp_path):
    """All five readouts can have signed two-digit intervals in different fits."""
    import os
    import re
    import shutil
    import subprocess

    latex = shutil.which("pdflatex")
    if not latex:
        pytest.skip("pdflatex is required for the physical layout check")
    data = read_json("s1_sensitivity")
    for row in data["rows"]:
        if row["delta_deg"] is not None:
            row.update(delta_deg=-12.3, delta_lo_deg=-15.1, delta_hi_deg=-10.1)
    generate({"s1_sensitivity": data})
    (tmp_path / "measure.tex").write_text(r"""
\documentclass{article}
\usepackage[preprint]{neurips_2026}
\usepackage[T1]{fontenc}
\usepackage{booktabs}
\begin{document}
\begin{table}\centering
\setbox0=\hbox{\input{report_appendix_sensitivity.tex}}%
\ifdim\wd0>397pt\errmessage{Table exceeds column width}\fi
\ifdim\dimexpr\ht0+\dp0\relax>\textheight\errmessage{Table exceeds page height}\fi
\box0
\end{table}
\end{document}
""")
    run = subprocess.run([latex, "-interaction=nonstopmode", "-halt-on-error", "measure.tex"],
                         cwd=tmp_path, capture_output=True, text=True,
                         env={**os.environ, "TEXINPUTS": f"{ROOT / 'report'}:"})
    assert run.returncode == 0, run.stdout[-1500:]
    assert not re.search(r"Overfull \\[hv]box", run.stdout)


@pytest.fixture
def full_tables(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "report"))
    from make_tables import SOURCES, write_tables

    for name in SOURCES:
        source = FULL / f"{name}.json"
        if not source.exists():
            pytest.skip(f"Full output {source.name} is absent")
        (tmp_path / source.name).write_bytes(source.read_bytes())
    write_tables(tmp_path, load_config())
    return {key: (tmp_path / f"report_{key}.tex").read_text() for key in NAMES}


def test_full_table1_audit_rows(full_tables):
    assert [row[0] for row in rows(full_tables["table1"])] == [
        "Quantity",
        r"HD share of supra-Poisson variance (\%), mean (fold range)",
        r"HD share of square-root-count variance (\%)",
        "Loop ratio, filtered (null maximum, $p$)",
        "Loop ratio, unfiltered (null maximum, $p$)",
        r"Circular coordinate (DREiMac), rigid / monotone MAE ($^\circ$)",
    ]


def test_full_table2_headers_labels_and_scores(full_tables):
    check_table2(full_tables["table2"], FULL)
    assert rows(full_tables["appendix_sensitivity"])[0] == [
        "Encoder", "R0 rigid", "R1 monotone", "R2 kNN", "Affine", "Head"]


def test_full_contrast_seed_ranges(full_tables):
    header, *body = rows(full_tables["contrasts"])
    assert header[3:5] == [r"Fold range ($^\circ$)", r"Seed range ($^\circ$)"]
    gaps = read_json("h2_gaps", FULL)
    seeds = {}
    for model in ("grae", "ae"):
        for gap in ("G_I", "G_O", "G_M"):
            label = f"{model.upper()} ${gap}$"
            if (model, gap) == ("grae", "G_I"):
                label += " (C1)"
            seeds[label] = gaps[model][gap]["by_seed_index"]
    seeds["C3"] = read_json("h3_budget", FULL)["C3"]["by_seed"]
    seeds["C4"] = read_json("h4_titration", FULL)["C4"]["spread"]["by_seed"]
    expected = {"C2": "--"}
    for label, scores in seeds.items():
        low, *_, high = sorted(scores.values())
        expected[label] = f"{degree(low)}--{degree(high)}"
    assert len(body) == len(expected)
    assert {row[0]: row[4] for row in body} == expected


def test_full_coverage_reports_fisher_speed_after_gamma(full_tables):
    lines = full_tables["appendix_coverage"].splitlines()
    start = next(i for i, line in enumerate(lines) if "Density exponent" in line) + 1
    for line, label, values in zip(lines[start:start + 3], ("natural", "balanced", "13:1"),
                                   ("0.69 (0.46--0.94", "0.73 (0.31--0.90", "0.65 (0.31--0.88"),
                                   strict=True):
        assert r"\multicolumn{7}" in line
        assert rf"Arc-length share vs Fisher speed, GRAE, {label}: Spearman $r_s$ {values}, 20 fits)" in line


def test_full_coverage_poisson_control_follows_13to1(full_tables):
    control = read_json("x1_poisson_tuning_control", FULL)
    gap = control["grae_gaps_deg"]["asymmetric_poisson"]["G_M"]
    estimate = f"{degree(gap['diff'])} [{degree(gap['lo'])}, {degree(gap['hi'])}]"
    lines = full_tables["appendix_coverage"].splitlines()
    i = next(i for i, line in enumerate(lines) if line.startswith("13:1 &"))
    assert lines[i + 1] == (r"\multicolumn{7}{@{}l@{}}{Natural, own tuning with Poisson noise "
                            r"(post hoc): $G_M$ " + estimate + r"} \\")


def test_full_budget_reports_sector_errors(full_tables):
    table = rows(full_tables["appendix_budget"])
    assert table[-2:] == [
        ["12, labeled sectors", "17.7", "15.1", "20.0", "16.7", "19.8", "18.8"],
        ["12, unlabeled sectors", "29.7", "18.4", "22.2", "35.4", "37.4", "39.1"],
    ]


def test_full_binwidth_reports_each_loop_null(full_tables):
    assert [(r[0], *r[-2:]) for r in rows(full_tables["appendix_binwidth"])[1:]] == [
        ("200", "7.808 (1.609, 0.005)", "1.126 (1.505, 0.184)"),
        ("400", "10.864 (1.827, 0.005)", "2.621 (1.622, 0.005)"),
        ("1000", "11.764 (1.821, 0.005)", "4.324 (1.338, 0.005)"),
    ]
