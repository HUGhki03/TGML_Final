"""Check TeX macro generation against representative result and config leaves."""

import csv
import importlib.util
import json
from pathlib import Path
import re
from statistics import mean
import sys

import pytest


@pytest.fixture
def generator(monkeypatch):
    script = Path(__file__).resolve().parents[1] / "report/make_numbers.py"
    monkeypatch.syspath_prepend(str(script.parent))
    assert script.is_file(), "The report macro generator must exist"
    spec = importlib.util.spec_from_file_location("make_numbers", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("key", "value", "expected"), [
    ("count", 9176, "9{,}176"),
    ("n", -1234, "$-$1{,}234"),
    ("signal_frac", 0.125, "12.5"),
    ("share_upper", 1, "100.0"),
    ("share_upper", 1.25, "1.2"),
    ("p", 0.001, "0.001"),
    ("p_raw", 0, "$<$0.001"),
    ("p_holm", 0.1236, "0.124"),
    ("p_above_margin", 1, "1.000"),
    ("diff", -2.54, "$-$2.5"),
    ("diff", -0.00012356, "$-$0.000124"),
    ("diff", float("nan"), "n/a"),
])
def test_leaf_format(generator, key, value, expected):
    assert dict(generator.flatten("test", {key: value})) == {f"test-{key}": expected}


def test_flatten_paths_filters_and_escaping(generator):
    tree = {"rows": [{"label": "x_%&#$", "ok": True, "provenance": [3]}],
            "long": [1] * 21, "short": list(range(20)), "missing": None,
            "exact": "x" * 40, "skip": "x" * 41, "multiline": "a\nb"}
    expected = {"test-rows-0-label": r"x\_\%\&\#\$", "test-rows-0-ok": "true",
                "test-exact": "x" * 40}
    expected.update({f"test-short-{i}": str(i) for i in range(20)})
    assert dict(generator.flatten("test", tree)) == expected


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def generate(generator, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(generator, "project_root", lambda: tmp_path)

    def run(mode):
        monkeypatch.setattr(sys, "argv", ["make_numbers.py", "--run", mode, "--list"])
        generator.main()
        out, err = capsys.readouterr()
        listed = dict(line.split("\t", 1) for line in out.splitlines())
        tex = (tmp_path / "results" / mode / "numbers.tex").read_text()
        definitions = dict(re.findall(r"^\\@namedef\{rv@([^}]+)\}\{(.*)\}$", tex, re.M))
        assert listed == definitions
        return definitions, err

    return run


@pytest.mark.skipif(not (ROOT / "results/full/h2_gaps.json").is_file(),
                    reason="full gap results unavailable")
def test_full_prose_aliases_match_source_json(generate, tmp_path):
    full = tmp_path / "results/full"
    full.mkdir(parents=True)
    data = {}
    for path in (ROOT / "results/full").glob("*.json"):
        (full / path.name).symlink_to(path)
        data[path.stem] = json.loads(path.read_text())
    calibration = ROOT / "results/calibration/h2_fold1"
    (full.parent / "calibration").symlink_to(calibration.parent)
    c1 = json.loads((calibration / "h2_gaps.json").read_text())["C1"]
    macros, warnings = generate("full")

    def fold_mean(source, field):
        return mean(r[field] for r in data[source]["rows"] if r["bin_s"] == 0.2)

    audit = "h1_table1"
    expected = {}
    for alias, field in [("hdShare", "supra_poisson_share_frac"),
                         ("sqrtShare", "sqrt_total_share_frac")]:
        expected[alias] = f"{100 * fold_mean(audit, field):.1f}"
    for alias, field in [("loopF", "loop_ratio_filtered"), ("loopU", "loop_ratio_unfiltered"),
                         ("loopFnull", "null_max_filtered"), ("loopUnull", "null_max_unfiltered")]:
        expected[alias] = f"{fold_mean(audit, field):.2f}"
    expected["loopFp"] = f"{fold_mean(audit, 'p_filtered'):.3f}"
    for alias, source, prefix in [("drei", audit, "dreimac"), ("ring", "h1_residuals", "ring")]:
        for suffix, readout in [("Rigid", "rigid"), ("Mono", "monotone")]:
            expected[alias + suffix] = f"{fold_mean(source, f'{prefix}_{readout}_mae_deg'):.1f}"

    bayes = next(r for r in data["h2_table2"]["rows"]
                 if r["coverage"] == "natural" and r["model"] == "bayes")
    expected["bayes"] = f"{bayes['head']:.1f}"
    gaps = data["h2_gaps"]
    expected.update(GI="0.5", GIlo="0.3", GIhi="0.6",
                    GO="1.8", GOlo="1.3", GOhi="2.2",
                    GM="6.4", GMlo="5.5", GMhi="7.4")
    for alias, value in zip(("GMfoldMin", "GMfoldMax"), gaps["grae"]["G_M"]["fold_range"],
                            strict=True):
        expected[alias] = f"{value:.1f}"
    for alias, gap in [("aeGI", "G_I"), ("aeGO", "G_O")]:
        expected[alias] = f"{gaps['ae'][gap]['diff']:.1f}"
    holm = data["contrasts_holm"]
    expected.update(CtwoHolm=f"{holm['C2']:.3f}", CthreeHolm=f"{holm['C3']:.3f}")

    budget, titration, symmetry = (data[k] for k in ("h3_budget", "h4_titration", "h5_symmetry"))
    for alias, n, model, readout in [
        ("hybHeadTwelve", 12, "hybrid", "head"), ("supHeadTwelve", 12, "sup", "head"),
        ("bayesTwelve", 12, "bayes", "direct"), ("graeRigidTwelve", 12, "grae", "rigid"),
        ("graeRigidFull", 720, "grae", "rigid"),
    ]:
        row = next(r for r in budget["scores"]
                   if (r["n_labels"], r["model"], r["readout"]) == (n, model, readout))
        expected[alias] = f"{row['sb_mae_deg']:.1f}"
    for prefix, record in [("Cthree", budget["C3"]), ("Cfour", titration["C4"])]:
        for suffix, key in [("", "diff"), ("Lo", "lo"), ("Hi", "hi")]:
            expected[prefix + suffix] = f"{record[key]:.1f}"
    doses = {r["operation"]: r for r in titration["doses"]}
    for alias, operation in [("Buntuned", "untuned"), ("BdecoySixteen", "decoy_16"),
                             ("BdecoyTwentyFour", "decoy_24"), ("BdecoyThirtyOne", "decoy_31"),
                             ("Bscrambled", "scrambled")]:
        expected[alias] = f"{doses[operation]['B_deg']:.1f}"
    expected.update(BscrambledLo=f"{doses['scrambled']['B_lo_deg']:.1f}",
                    BscrambledHi=f"{doses['scrambled']['B_hi_deg']:.1f}",
                    followThirtyOne=f"{100 * doses['decoy_31']['grae_share_following']:.1f}".removesuffix(".0"))

    surrogate = symmetry["grae_metric_gap_deg"]["natural"]["surrogate"]
    for suffix, key in [("", "diff"), ("lo", "lo"), ("hi", "hi")]:
        expected["surGM" + suffix] = f"{surrogate[key]:.2f}"
    for suffix, key in [("", "estimate"), ("Lo", "lo"), ("Hi", "hi")]:
        expected["gamma" + suffix] = f"{symmetry['gamma'][key]:.3f}"
    for alias, model, readout in [("bayesScarce", "bayes", "direct"), ("aeScarceKnn", "ae", "knn")]:
        row = next(r for r in symmetry["scarce_quadrant_penalties"]
                   if (r["model"], r["readout"]) == (model, readout))
        expected[alias] = f"{row['diff']:.1f}"
    expected["marginHW"] = f"{(c1['hi'] - c1['lo']) / 2:.2f}"
    if control := data.get("x1_poisson_tuning_control"):
        gm = control["grae_gaps_deg"]["asymmetric_poisson"]["G_M"]
        for suffix, key in [("", "diff"), ("lo", "lo"), ("hi", "hi")]:
            expected["xGM" + suffix] = f"{gm[key]:.1f}"
    else:
        for alias in ("xGM", "xGMlo", "xGMhi"):
            assert alias not in macros
            assert alias in warnings
    assert {name: macros.get(name) for name in expected} == expected


def test_partial_smoke_run_keeps_only_available_aliases(generate, tmp_path):
    smoke = tmp_path / "results/smoke"
    smoke.mkdir(parents=True)
    (smoke / "x1_poisson_tuning_control.json").write_text(json.dumps({
        "grae_gaps_deg": {"asymmetric_poisson": {"G_M": {"diff": 3.25, "hi": 4.1}}}
    }))
    (smoke / "h4_titration.json").write_text(json.dumps({
        "doses": [{"operation": "decoy_31", "share_following": 0.75, "B_deg": 0.04}]
    }))
    calibration = smoke.parent / "calibration/h2_fold1"
    calibration.mkdir(parents=True)
    (calibration / "h2_gaps.json").write_text('{"C1": {"hi": 6, "lo": 2}}')
    values, warnings = generate("smoke")
    assert (values.get("xGM"), values.get("xGMhi")) == ("3.2", "4.1")
    assert "marginHW" not in values
    for name in ("xGMlo", "followThirtyOne", "hdShare", "bayes", "Bscrambled",
                 "windAE", "windGRAE", "zUntunedDB", "zUntunedDBlo", "zUntunedDBhi", "zUntunedShare"):
        assert name not in values
        assert name in warnings


def test_null_source_records_warn_without_hiding_other_values(generate, tmp_path):
    full = tmp_path / "results/full"
    full.mkdir(parents=True)
    (full / "h1_table1.json").write_text('{"rows": null}')
    (full / "h3_budget.json").write_text('{"scores": null}')
    (full / "h5_symmetry.json").write_text(json.dumps({
        "grae_metric_gap_deg": {"natural": None}, "gamma": {"estimate": 0.125},
        "scarce_quadrant_penalties": None,
    }))
    calibration = full.parent / "calibration/h2_fold1"
    calibration.mkdir(parents=True)
    (calibration / "h2_gaps.json").write_text('{"C1": null}')
    values, warnings = generate("full")
    assert values["gamma"] == "0.125"
    for name in ("loopF", "hybHeadTwelve", "surGM", "bayesScarce", "marginHW"):
        assert name not in values
        assert name in warnings


@pytest.mark.parametrize("damage", ["missing", "duplicated", "null"])
def test_h1_fold_set_controls_only_its_own_aliases(generate, tmp_path, damage):
    full = tmp_path / "results/full"
    full.mkdir(parents=True)
    row = {
        "bin_s": 0.2, "supra_poisson_share_frac": 0.5, "sqrt_total_share_frac": 0.4,
        "p_filtered": 0.01, "dreimac_rigid_mae_deg": 20, "dreimac_monotone_mae_deg": 10,
        "loop_ratio_filtered": 3, "null_max_filtered": 2,
        "loop_ratio_unfiltered": 1.5, "null_max_unfiltered": 1.2,
    }
    rows = [dict(row, fold=i) for i in range(5)]
    if damage == "missing":
        rows.pop(0)
    elif damage == "duplicated":
        rows.append(rows[0])
    else:
        rows[0] = None
    rows.append(dict(row, bin_s=0.4, fold=0))
    (full / "h1_table1.json").write_text(json.dumps({"rows": rows}))
    residuals = [dict(bin_s=0.2, fold=i, ring_rigid_mae_deg=15) for i in range(5)]
    (full / "h1_residuals.json").write_text(json.dumps({"rows": residuals}))

    values, warnings = generate("full")
    for alias in ("hdShare", "sqrtShare", "loopFp", "dreiRigid", "dreiMono",
                  "loopF", "loopFnull", "loopU", "loopUnull"):
        assert alias not in values
        assert alias in warnings
    assert values["ringRigid"] == "15.0"
    diagnostic = next(line for line in warnings.splitlines() if "h1_table1.json" in line)
    assert "0.2" in diagnostic or "200 ms" in diagnostic
    assert re.search(rf"{'duplicat' if damage == 'duplicated' else 'missing'}.*\b0\b", diagnostic)


@pytest.mark.parametrize("bad_row", [None, "malformed"])
def test_invalid_h3_score_keeps_h1_and_other_scores(generate, tmp_path, bad_row):
    smoke = tmp_path / "results/smoke"
    smoke.mkdir(parents=True)
    (smoke / "h1_table1.json").write_text(json.dumps({
        "rows": [{"bin_s": 0.2, "fold": 0, "supra_poisson_share_frac": 0.5}]
    }))
    (smoke / "h3_budget.json").write_text(json.dumps({"scores": [
        bad_row, {"n_labels": 12, "model": "sup", "readout": "head", "sb_mae_deg": 22.3}
    ]}))

    values, warnings = generate("smoke")
    assert "hybHeadTwelve" not in values
    assert "hybHeadTwelve" in warnings
    assert values["hdShare"] == "50.0"
    assert values["supHeadTwelve"] == "22.3"


def test_h2_fold_range_requires_all_registered_folds(generate, tmp_path):
    full = tmp_path / "results/full"
    full.mkdir(parents=True)
    gap = {"diff": 2.5, "by_fold": {"1": 1, "2": 2, "3": 3, "4": 4}, "fold_range": [1, 4]}
    (full / "h2_gaps.json").write_text(json.dumps({"grae": {"G_M": gap}}))

    values, warnings = generate("full")
    assert "GMfoldMin" not in values and "GMfoldMax" not in values
    assert values["GM"] == "2.5"
    diagnostic = next(line for line in warnings.splitlines() if "h2_gaps.json" in line)
    assert "0.2" in diagnostic or "200 ms" in diagnostic
    assert re.search(r"missing.*\b0\b", diagnostic)


def test_malformed_nested_record_keeps_sibling_alias(generate, tmp_path):
    full = tmp_path / "results/full"
    full.mkdir(parents=True)
    (full / "h5_symmetry.json").write_text(json.dumps({
        "grae_metric_gap_deg": {"natural": ["malformed"]}, "gamma": {"estimate": 0.125},
    }))

    values, warnings = generate("full")
    assert values["gamma"] == "0.125"
    assert "surGM" not in values and "surGM" in warnings


def test_h2_duplicate_fold_key_omits_range(generate, tmp_path):
    smoke = tmp_path / "results/smoke"
    smoke.mkdir(parents=True)
    # Preserve both serialized occurrences. A Python dict would overwrite the first.
    (smoke / "h2_gaps.json").write_text(
        '{"grae":{"G_M":{"diff":2.5,"by_fold":{"0":1,"0":4},"fold_range":[1,4]}}}'
    )
    values, warnings = generate("smoke")
    assert "GMfoldMin" not in values and "GMfoldMax" not in values
    assert values["GM"] == "2.5"
    diagnostic = next(line for line in warnings.splitlines() if "h2_gaps.json" in line)
    assert re.search(r"duplicat.*\b0\b", diagnostic)


@pytest.mark.parametrize("source", ["h2_code_diagnostics", "h4_untuned_zscore"])
def test_full_b15_aliases_match_source_json(generate, tmp_path, source):
    path = ROOT / "results/full" / f"{source}.json"
    if not path.is_file():
        pytest.skip(f"{path.name} unavailable")
    full = tmp_path / "results/full"
    full.mkdir(parents=True)
    (full / path.name).symlink_to(path)
    data = json.loads(path.read_text())
    values, _ = generate("full")
    if source == "h2_code_diagnostics":
        for model, alias in [("ae", "windAE"), ("grae", "windGRAE")]:
            rows = [r for r in data["rows"] if r["coverage"] == "natural" and r["model"] == model]
            share = mean(abs(r["winding"]) == 1 and not r["ambiguous"] for r in rows)
            assert values[alias] == f"{100 * share:.0f}"
    else:
        delta = data["results"]["zscore"]["delta"]
        for suffix, key in [("", "diff"), ("lo", "lo"), ("hi", "hi")]:
            assert values["zUntunedDB" + suffix] == f"{delta[key]:.2g}".replace("-", "$-$")
        session_share = data["untuned_session_variance_share"]["zscore"]
        assert values["zUntunedShare"] == f"{100 * session_share:.1f}"


@pytest.mark.parametrize("bad", [False, "pending", None, float("nan"), float("inf"), 10**400],
                         ids=["bool", "string", "null", "nan", "infinity", "overflow"])
def test_bad_numeric_sources_warn_and_preserve_siblings(generate, tmp_path, bad):
    smoke = tmp_path / "results/smoke"
    smoke.mkdir(parents=True)
    sources = {
        "h3_budget": {"C3": {"diff": bad, "lo": 2.5}, "scores": [
            {"n_labels": 12, "model": "sup", "readout": "head", "sb_mae_deg": bad}]},
        "h1_table1": {"rows": [{"fold": 0, "bin_s": 0.2, "p_filtered": bad,
                                "loop_ratio_filtered": 2.75}]},
        "h2_gaps": {"grae": {"G_M": {"by_fold": {"0": bad}, "fold_range": [1, 4],
                                     "classification": "closed"}}},
        "h2_code_diagnostics": {"summary": [
            {"coverage": "natural", "model": "ae", "unit_winding_share": bad},
            {"coverage": "natural", "model": "grae", "unit_winding_share": 0.75}]},
        "h4_untuned_zscore": {"results": {"zscore": {"delta": {"diff": bad, "hi": 0.71}}},
                              "untuned_session_variance_share": {"zscore": bad}},
    }
    for name, document in sources.items():
        (smoke / f"{name}.json").write_text(json.dumps(document))
    values, warnings = generate("smoke")
    for alias, file, key in [
        ("Cthree", "h3_budget", "diff"), ("supHeadTwelve", "h3_budget", "sb_mae_deg"),
        ("loopFp", "h1_table1", "p_filtered"), ("GMfoldMin", "h2_gaps", "by_fold"),
        ("windAE", "h2_code_diagnostics", "unit_winding_share"),
        ("zUntunedDB", "h4_untuned_zscore", "diff"),
        ("zUntunedShare", "h4_untuned_zscore", "untuned_session_variance_share"),
    ]:
        assert alias not in values
        assert any(f"{file}.json" in line and key in line for line in warnings.splitlines())
    assert values["GMclass"] == "closed"
    assert values["CthreeLo"] == "2.5"
    assert values["loopF"] == "2.75"
    assert values["windGRAE"] == "75"
    assert values["zUntunedDBhi"] == "0.71"


def test_rubric_aliases_match_full_results(generate, tmp_path):
    full = ROOT / "results/full"
    run = tmp_path / "results/full"
    run.mkdir(parents=True)
    for name in ("h2_table2.json", "h3_budget.csv", "h4_titration.json", "h5_symmetry.json",
                 "report_table2.tex"):
        if not (full / name).is_file():
            pytest.skip(f"full {name} unavailable")
        (run / name).symlink_to(full / name)

    table = (full / "report_table2.tex").read_text().splitlines()
    expected = {"graeKnn": next(row for row in table if row.startswith("GRAE &")).split(" & ")[3]}
    fisher = json.loads((full / "h5_symmetry.json").read_text())["fisher_speed"]
    natural = fisher["grae_by_coverage"]["natural"]
    expected["fisherFits"] = str(natural["n_fits"])
    for suffix, key in (("", "mean"), ("Min", "min"), ("Max", "max")):
        expected["fisherRho" + suffix] = f"{natural['spearman_rho'][key]:.2f}"

    with (full / "h3_budget.csv").open() as source:
        rows = {(r["model"], r["readout"]): r for r in csv.DictReader(source)
                if r["n_labels"] == "12"}
    for model, readout, prefix in (("hybrid", "head", "hyb"), ("sup", "head", "sup"),
                                   ("bayes", "direct", "bayes"), ("grae", "rigid", "graeRigid")):
        row = rows[model, readout]
        expected[prefix + "UnlabTwelve"] = f"{float(row['unlabeled_sector_mae_deg']):.1f}"
        if readout == "head":
            expected[prefix + "LabTwelve"] = f"{float(row['labeled_sector_mae_deg']):.1f}"

    lag = json.loads((full / "h4_titration.json").read_text())["nuisance"]["lag_corr"]
    expected["lagRsession"] = f"{lag['session_wide']['max_abs']:.2g}"
    peak = max(r["max_abs"] for fold in lag["by_fold"].values()
               for r in [fold["test"], *fold["sampled_train_by_seed"].values()])
    expected["lagRfoldMax"] = f"{peak:.2f}"

    values, _ = generate("full")
    assert {name: values.get(name) for name in expected} == expected
