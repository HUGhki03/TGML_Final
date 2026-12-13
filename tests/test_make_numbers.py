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


@pytest.fixture
def curvature_source(tmp_path):
    smoke = tmp_path / "results/smoke"
    smoke.mkdir(parents=True)
    path = smoke / "x2_curvature.json"
    for source in (ROOT / "results/smoke").glob("*.json"):
        if source.name != path.name:
            (smoke / source.name).symlink_to(source)
    (smoke / "h3_budget.csv").symlink_to(ROOT / "results/smoke/h3_budget.csv")

    def block(offset):
        models = ("ae", "grae", "sup", "hybrid", "poisson_grae", "surrogate_grae")
        natural = {}
        for i, model in enumerate(models):
            x = offset + i / 100
            natural[model] = {
                "n_fits": 19 + i, "n_unit_turning": 16 + i,
                "isoperimetric_quotient_unit_turning": {
                    "mean": .80 + x, "min": .70 + x, "max": .90 + x},
                "isoperimetric_quotient": {"mean": .60 + x, "min": .50, "max": .99},
                "total_abs_curvature": {"mean": 1.2 + x, "min": 1.1 + x, "max": 1.4 + x},
                "noise_floor": {"isoperimetric_quotient": {"mean": .99, "min": .92 + x},
                                "total_abs_curvature": {"mean": 1., "max": 1.02 + x}},
                "noise_gap": {"isoperimetric_quotient": {"min": .2 + x, "n_below": 14 + i},
                              "total_abs_curvature": {"min": .3 + x}},
                "rms_residual_rel": {"mean": .4 + x},
            }
        natural["grae"]["ordering_gap_deg"] = {
            "unit_turning": {"max": 3.24},
            "other_turning": {"min": 7.86, "max": 11.01, "n_fits": 3}}
        return {"natural": natural, "13to1": {"grae": {"n_unit_turning": 12}}}

    pairs = ("hybrid_minus_grae", "poisson_grae_minus_grae",
             "surrogate_grae_minus_poisson_grae", "surrogate_grae_minus_grae", "sup_minus_grae")
    paired = {key: {"n_fits": 20, "isoperimetric_quotient": {
        "mean": .04 + i / 100, "min": -.06 - i / 100, "max": .25 + i / 100,
        "n_positive": 13 + i}, "isoperimetric_quotient_unit_turning": {
            "mean": .01 + i / 100, "min": -.2 - i / 100, "max": .3 + i / 100,
            "n_positive": 8 + i, "n_fits": 15 + i},
        "rms_residual_rel": {"n_positive": 5 + i}} for i, key in enumerate(pairs)}
    scarce = {"hybrid_minus_grae": {
        "isoperimetric_quotient": {"n_positive": 9},
        "isoperimetric_quotient_unit_turning": {"mean": -.013, "n_positive": 5, "n_fits": 11}}}
    data = {
        "harmonics": {"primary": 7, "sensitivity": 3}, "rows": [{}] * 21,
        "summary": {"K7": block(0), "K3": block(-.1)},
        "paired": {"K7": {"natural": paired, "13to1": scarce},
                   "K3": {"natural": {"hybrid_minus_grae": {
                       "isoperimetric_quotient_unit_turning": {"mean": .066}}}}},
        "neural_ring": {
            "n_units": 31, "harmonics_max": 8,
            "recorded": {"summary": {"natural": {"n_fits": 18, "total_abs_curvature": {
                "mean": 3.01, "min": 2.53, "max": 3.5}}}},
            "symmetrized": {"summary": {"natural": {"n_fits": 18, "total_abs_curvature": {
                "mean": 2.3, "min": 2.2, "max": 2.39}}}},
        },
    }
    path.write_text(json.dumps(data))
    return path


def test_all_curvature_aliases_and_absent_source(generate, curvature_source):
    values, warnings = generate("smoke")
    assert "x2_curvature.json" not in warnings
    expected = {
        "curvK": "7", "curvKsens": "3", "curvFits": "20", "neuralK": "8", "neuralFits": "18",
        "neuralT": "3.0", "neuralTMin": "2.5", "neuralTMax": "3.5",
        "neuralTSym": "2.3", "neuralTSymMin": "2.2", "neuralTSymMax": "2.4",
        "curvDQUHybGraeSens": "0.07", "curvDQUHybGraeScarce": "$-$0.01",
        "curvDQUHybGraeScarcePos": "5", "curvDQUHybGraeScarceN": "11",
        "curvDQHybGraeScarcePos": "9", "curvUnitGraeScarce": "12",
        "curvScatGrae": "0.41", "curvScatPois": "0.44", "curvScatSurr": "0.45",
        "curvDScatSurrPoisPos": "7", "curvGOunitMax": "3.2", "curvGOloopMin": "7.9",
        "curvGOloopMax": "11.0", "curvGOloopN": "3",
    }
    for i, suffix in enumerate(("Ae", "Grae", "Sup", "Hyb", "Pois", "Surr")):
        expected.update({
            f"curvQ{suffix}": f"0.8{i}", f"curvQ{suffix}Min": f"0.7{i}",
            f"curvQ{suffix}Max": f"0.9{i}", f"curvQall{suffix}": f"0.6{i}",
            f"curvT{suffix}": f"1.2{i}", f"curvT{suffix}Min": f"1.1{i}",
            f"curvT{suffix}Max": f"1.4{i}", f"curvUnit{suffix}": str(16 + i),
            f"curvNullQ{suffix}": f"0.9{2 + i}", f"curvNullT{suffix}": f"1.0{2 + i}",
            f"curvQ{suffix}Sens": f"0.7{i}", f"curvT{suffix}Sens": f"1.1{i}",
        })
    for i, suffix in enumerate(("Ae", "Grae", "Sup", "Hyb")):
        expected.update({f"curvGapQ{suffix}": f"0.2{i}", f"curvGapQ{suffix}Sens": f"0.1{i}",
                         f"curvGapT{suffix}": f"0.3{i}", f"curvBelow{suffix}": str(14 + i)})
    for i, suffix in enumerate(("HybGrae", "PoisGrae", "SurrPois", "SurrGrae", "SupGrae")):
        prefix = "curvDQ" + suffix
        expected.update({prefix: f"0.0{4 + i}", prefix + "Min": f"$-$0.{6 + i:02d}",
                         prefix + "Max": f"0.2{5 + i}", prefix + "Pos": str(13 + i)})
        if suffix != "SurrGrae":
            prefix = "curvDQU" + suffix
            expected.update({prefix: f"0.0{1 + i}", prefix + "Min": f"$-$0.2{i}",
                             prefix + "Max": f"0.3{i}", prefix + "Pos": str(8 + i),
                             prefix + "N": str(15 + i)})
    assert {k: v for k, v in values.items() if k.startswith(("curv", "neural"))} == expected

    curvature_source.unlink()
    absent, warnings = generate("smoke")
    assert "x2_curvature.json" in warnings
    assert "fisherRho" in absent
    assert absent == {k: v for k, v in values.items()
                      if k not in expected and not k.startswith("x2_curvature-")}


def test_partial_curvature_warns_at_json_location_and_keeps_siblings(generate, curvature_source):
    data = json.loads(curvature_source.read_text())
    del data["summary"]["K3"]
    natural = data["summary"]["K7"]["natural"]
    natural["grae"]["isoperimetric_quotient_unit_turning"]["mean"] = None
    natural["sup"]["noise_floor"]["total_abs_curvature"]["max"] = float("inf")
    natural["ae"]["n_unit_turning"] = 16.5
    del natural["grae"]["noise_gap"]
    del natural["grae"]["ordering_gap_deg"]["other_turning"]["min"]
    del natural["poisson_grae"]["rms_residual_rel"]
    del data["paired"]["K7"]["natural"]["sup_minus_grae"]["isoperimetric_quotient_unit_turning"]
    del data["paired"]["K7"]["13to1"]
    del natural["hybrid"]
    data["paired"]["K7"]["natural"]["hybrid_minus_grae"]["isoperimetric_quotient"]["min"] = None
    data["neural_ring"]["recorded"]["summary"]["natural"]["total_abs_curvature"]["min"] = None
    curvature_source.write_text(json.dumps(data))
    values, warnings = generate("smoke")
    assert values["curvKsens"] == "3" and "summary.K3" not in warnings
    assert not any(k.startswith("curv") and k.endswith("Sens") for k in values)
    assert values["curvQallGrae"] == "0.61" and values["neuralT"] == "3.0"
    for alias, path in (
        ("curvQGrae", "summary.K7.natural.grae.isoperimetric_quotient_unit_turning.mean"),
        ("curvNullTSup", "summary.K7.natural.sup.noise_floor.total_abs_curvature.max"),
        ("curvUnitAe", "summary.K7.natural.ae.n_unit_turning"),
        ("curvUnitHyb", "summary.K7.natural.hybrid.n_unit_turning"),
        ("curvGapQGrae", "summary.K7.natural.grae.noise_gap.isoperimetric_quotient.min"),
        ("curvGOloopMin", "summary.K7.natural.grae.ordering_gap_deg.other_turning.min"),
        ("curvScatPois", "summary.K7.natural.poisson_grae.rms_residual_rel.mean"),
        ("curvDQUSupGraeN", "paired.K7.natural.sup_minus_grae."
                            "isoperimetric_quotient_unit_turning.n_fits"),
        ("curvDQHybGraeScarcePos", "paired.K7.13to1.hybrid_minus_grae.isoperimetric_quotient."
                                   "n_positive"),
        ("curvDQHybGraeMin", "paired.K7.natural.hybrid_minus_grae.isoperimetric_quotient.min"),
        ("neuralTMin", "neural_ring.recorded.summary.natural.total_abs_curvature.min"),
    ):
        assert alias not in values and alias in warnings
        assert f"x2_curvature.json {path}" in warnings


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


def test_full_head_aliases_match_budget_and_table2(generate, tmp_path):
    from make_tables import write_tables
    from tgml.config import load_config

    run = tmp_path / "results/full"
    run.mkdir(parents=True)
    for name in ("h2_table2.json", "h3_budget.json"):
        source = ROOT / "results/full" / name
        if not source.is_file():
            pytest.skip(f"full {name} unavailable")
        (run / name).symlink_to(source)
    config = load_config()
    write_tables(run, config)
    table = (run / "report_table2.tex").read_text().splitlines()
    scores = json.loads((run / "h3_budget.json").read_text())["scores"]
    values, _ = generate("full")
    for alias, model, label in (("hybHeadFull", "hybrid", "Hybrid"),
                                ("supHeadFull", "sup", "Sup. AE")):
        score = next(r["sb_mae_deg"] for r in scores
                     if r["n_labels"] == config["splits"]["n_train"]
                     and r["model"] == model and r["readout"] == "head")
        head = next(row for row in table if row.startswith(label + " &")).split(" & ")[5]
        assert values[alias] == f"{score:.1f}" == head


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
                 "hybHeadFull", "supHeadFull",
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
