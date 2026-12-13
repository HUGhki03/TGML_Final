# Task board

Shared by Claude Code, Codex, and the human. Protocol:
`.agents/skills/agent-handoff/SKILL.md`. Plan:
`docs/superpowers/plans/2026-12-06-agent-team-and-smoke-pipeline.md`.

- **Owner:** `claude`, `codex`, `human`, or `-` (unassigned).
- **Status:** `todo` → `in-progress` → `verify` → `done` (or `blocked`).
- Claim a task (set Owner and Status) **before** editing its files.

> **Customize:** rename owners, add columns, or replace the seed tasks.
> Keep the first column as a letter plus number (`A1`, `B3`, `T00`) so
> `tools/board-summary.sh` finds rows.

| ID | Task | Owner | Status | Files it may change | Hand-off |
| --- | --- | --- | --- | --- | --- |
| A1 | Repo, data copy, Python 3.12 venv | claude | done | .gitignore, requirements*.txt, data/raw/ | - |
| A2 | Agent configuration (this file, AGENTS.md, tools/, agents, skills) | claude | done | AGENTS.md, CLAUDE.md, AGENT_SETUP.md, .codex/, .claude/, .agents/, tools/ | - |
| A3 | Trust Codex project; smoke hand-offs both ways; parallel batch test | claude | done | .agents/handoffs/T00*.md | .agents/handoffs/T00-smoke.md |
| B1 | Config, data loader, splits, metrics (foundation) | codex | done | configs/frozen.yaml, pyproject.toml, src/tgml/__init__.py, src/tgml/config.py, src/tgml/data.py, src/tgml/splits.py, src/tgml/metrics.py, scripts/download_data.py, tests/test_data.py, tests/test_splits.py, tests/test_metrics.py | .agents/handoffs/B1.md |
| B2 | PHATE reference, autoencoder, training | codex | done | src/tgml/reference.py, src/tgml/models.py, tests/test_models.py | .agents/handoffs/B2.md |
| B3 | Readouts and decoders | codex | done | src/tgml/readouts.py, src/tgml/decoders.py, tests/test_readouts.py | .agents/handoffs/B3.md |
| B4 | Audit, topology, symmetrized surrogate | codex | done | src/tgml/audit.py, src/tgml/topology.py, src/tgml/surrogate.py, tests/test_topology.py | .agents/handoffs/B4.md |
| B5 | Statistics | codex | done | src/tgml/stats.py, tests/test_stats.py | .agents/handoffs/B5.md |
| B3f | Fix winding number at centre crossings (B3 verifier) | codex | done |
| B3f2 | Winding ambiguity on every edge; collapsed codes | codex | done | src/tgml/readouts.py, tests/test_readouts.py | .agents/handoffs/B3f2.md | src/tgml/readouts.py, tests/test_readouts.py | .agents/handoffs/B3f.md |
| B2f | Fix angle_head 2π edge (B2 verifier) | codex | done | src/tgml/models.py, tests/test_models.py | .agents/handoffs/B2f.md |
| B4f | Fix coverage, constant units, dtype, flat curves (B4 verifier) | codex | done |
| B4f2 | Fix pooled share with constant units; undefined/2π preferred directions | codex | done | src/tgml/audit.py, src/tgml/surrogate.py, tests/test_topology.py | .agents/handoffs/B4f2.md | src/tgml/audit.py, src/tgml/topology.py, src/tgml/surrogate.py, tests/test_topology.py | .agents/handoffs/B4f.md |
| B5f | Fix 5° ties and NaN endpoints (B5 verifier) | codex | done | src/tgml/stats.py, tests/test_stats.py | .agents/handoffs/B5f.md |
| B6 | Shared experiment pipeline (`experiments/common.py`) and `run_all.sh` | codex | done | experiments/__init__.py, experiments/common.py, tests/test_common.py, run_all.sh | .agents/handoffs/B6.md |
| B6a | H1 audit → Table 1 | codex | done (via B6af) | experiments/h1_audit.py | .agents/handoffs/B6a.md |
| B6b | H2 + H5 → Table 2, Fig. 2, gaps, C1–C2 | codex | done (via B6bf) | experiments/h2_models_by_readouts.py | .agents/handoffs/B6b.md |
| B6c | H3 label budget → Fig. 3, C3 | codex | done (via B6cf) | experiments/h3_label_budget.py | .agents/handoffs/B6c.md |
| B6d | H4 titration → Fig. 4, C4 | codex | done (via B6df, B6dg) | experiments/h4_titration.py | .agents/handoffs/B6d.md |
| B6af | Fix H1: null on complete grid, % units, seed spread, sample labels | codex | done | experiments/h1_audit.py, src/tgml/data.py, tests/test_data.py, src/tgml/topology.py, tests/test_topology.py | .agents/handoffs/B6af.md |
| B6bf | H2/H5 follow-up: contrast panel, fold/seed spread, Fisher speed | codex | done | experiments/h2_models_by_readouts.py | .agents/handoffs/B6bf.md |
| B6cf | H3 follow-up: fold/seed spread, ±5° bracket via classify_gap | codex | done | experiments/h3_label_budget.py | .agents/handoffs/B6cf.md |
| B6df | Fix H4: guarded source bins, training-only subsets, spread | codex | done → B6dg (full-run feasibility) | experiments/h4_titration.py | .agents/handoffs/B6df.md |
| B6e | H1 residual analysis + tuning-curve ring coordinate → Table 1b | codex | done (via B6ef) | experiments/h1_residuals.py, run_all.sh | .agents/handoffs/B6e.md |
| B6ef | Fix H1 residuals: 720 windows per fit; time drift in-sample | codex | done | experiments/h1_residuals.py | .agents/handoffs/B6ef.md |
| B6dg | H4 full-run feasibility: source bins on complete grid; per-fold lag r | codex | done | experiments/h4_titration.py | .agents/handoffs/B6dg.md |
| R3 | Report notes from smoke: H4 lag r within folds 0.08–0.23 (session-wide 0.035 passes); DREiMac uncovered windows at 300 landmarks; Poisson GLM non-convergence at 12 labels; PDF is 6 pages before prose | claude | done: lag r and GLM non-convergence in Limitations; main text ≤ 5 pages (tables paired, floats relaxed) | - | - |
| B9 | Label-free calibration run for F1 (PHATE auto-t on fold 0, AE validation curve on fold 1, z-score floor check) | codex | done (t = 20, steps = 650; verifier fail from Claude's concurrent config edit, fixed by Claude, see brief) | scripts/freeze_provisional.py, tests/test_freeze_provisional.py, results/calibration/, figures/calibration/ | .agents/handoffs/B9.md |
| B10 | Sensitivity on fold 1 (z-scored inputs, λ_g and λ_s grids) → appendix table; add to run_all.sh | codex | done (pass-with-notes: appendix needs contrast seed ranges → R1) | experiments/s1_sensitivity.py, tests/test_s1_sensitivity.py, run_all.sh, results/smoke/s1_* | .agents/handoffs/B10.md |
| B11 | Report number macros: report/make_numbers.py → results/<run>/numbers.tex; Makefile wiring | codex | done (verifier pass) | report/make_numbers.py, tests/test_make_numbers.py, report/Makefile, results/smoke/numbers.tex | .agents/handoffs/B11.md |
| B12 | Redraw Fig. 1: loss branches meet at z; ladder shows what each rung tests | codex | done (verifier pass) | report/make_schematic.py, figures/fig1_schematic.{pdf,png} | .agents/handoffs/B12.md |
| B13 | Video animations (codes forming, compass, decoy switch) + GIF support in build_slides.py | codex | done (pass-with-notes: outline update is Claude's) | slides/animations.py, slides/build_slides.py, tests/test_animations.py, figures/*/anim/ | .agents/handoffs/B13.md |
| B14 | Compact main-text figures (codes row; label budget + titration) | codex | done via B14f | report/make_figures.py, tests/test_make_figures.py, report/Makefile, figures/*/report_fig* | .agents/handoffs/B14.md |
| B15 | Missing registered diagnostics: per-code winding + loop ratios (incl. PHATE ref); H4 untuned under z-score | codex | done: full results verified; smoke refreshed | experiments/h2_code_diagnostics.py, experiments/h4_untuned_zscore.py, tests, run_all.sh, results/*/h2_code_diagnostics.*, results/*/h4_untuned_zscore.* | .agents/handoffs/B15.md |
| R1g | Table fixes from stats review (3-way C1–C4 reading, shifted column, GRAE-only following share, gap p-values) | codex | done (pass-with-notes; pytest path fixed by Claude) | report/make_tables.py, tests/test_make_tables.py, results/*/report_*.tex | .agents/handoffs/R1g.md |
| B14f | make_figures: refuse missing conditions; clipped-interval marker | codex | done (review edge case fixed by Claude) | report/make_figures.py, tests/test_make_figures.py, figures/*/report_fig* | .agents/handoffs/B14f.md |
| B16 | Exploratory control: GRAE on asymmetric Poisson surrogate (separates symmetry from noise in H5) | codex | done: full result verified (G_M 10.9°); smoke refreshed | experiments/x1_poisson_tuning_control.py, tests/test_x1_*, results/*/x1_* | .agents/handoffs/B16.md |
| B17 | Prose aliases in make_numbers.py for every \rv{} in main.tex | codex | values verified; robustness fail → B17f | report/make_numbers.py, tests/test_make_numbers.py, results/*/numbers.tex | .agents/handoffs/B17.md |
| B17f | make_numbers: refuse incomplete fold sets; skip null records | codex | done (remaining type findings → B17g) | report/make_numbers.py, tests/test_make_numbers.py, results/*/numbers.tex | .agents/handoffs/B17f.md |
| B17g | Aliases for B15 diagnostics (windAE, zUntuned*) + one type guard | codex | done (verifier pass) | report/make_numbers.py, tests/test_make_numbers.py, results/*/numbers.tex | .agents/handoffs/B17g.md |
| B17h | One-decimal h2_gaps aliases; Table 3 Reading column `l` | codex | done (verifier pass) | report/make_numbers.py, report/make_tables.py, their tests, results/*/numbers.tex, results/*/report_contrasts.tex | .agents/handoffs/B17h.md |
| B18 | Prose aliases for rubric-review additions (graeKnn, Fisher ρ, unlabeled-sector errors, lag r) | codex | done (verifier pass) | report/make_numbers.py, tests/test_make_numbers.py, results/*/numbers.tex | .agents/handoffs/B18.md |
| R1h | Appendix tables: Fisher speed, labeled/unlabeled sectors, bin-width nulls; Table 1 Bayes label | codex | done (verifier pass) | report/make_tables.py, tests/test_make_tables.py, results/*/report_*.tex | .agents/handoffs/R1h.md |
| R4 | Rubric review (est. 69/80 + 9/10) and fixes: abstract caveat and baseline, Methods baselines + ReLU, Fisher speed and unlabeled-sector results, README map, video script | claude | done: main text ends p. 5; 222 tests pass | report/main.tex, README.md, slides/outline.md | - |
| B19 | Report tables + aliases from second rubric review (Table 1 rows, Table 2 headers, Table 3 seed range, post-hoc row, hybHeadFull/supHeadFull) | codex | done (verifier pass-with-notes) | report/make_tables.py, report/make_numbers.py, their tests, results/*/report_*.tex, results/*/numbers.tex | .agents/handoffs/B19.md |
| B20 | Fresh-clone fixes: skip tests needing ignored .npz; guard Makefile figure step; run-level slide fonts | codex | done (verifier fail was a pre-existing test path bug, fixed by Claude; see brief) | tests/test_make_figures.py, report/Makefile, slides/build_slides.py | .agents/handoffs/B20.md |
| R5 | Second rubric review (est. 84/100) prose fixes: report text, README, video script | claude | done: all verified fixes applied; stats-reviewer pass on revision (wording fixes applied); main text ends p. 5; 226 tests pass | report/main.tex, README.md, slides/outline.md | - |
| B21 | Exploratory curvature analysis (post hoc): `src/tgml/curvature.py`, `experiments/x2_curvature.py`, figure, run_all.sh line | codex | done (verifier pass on every check; its integrity flag is only that it re-ran the script in place, outputs identical apart from timing fields; see brief) | src/tgml/curvature.py, experiments/x2_curvature.py, tests/test_curvature.py, tests/test_x2_curvature.py, run_all.sh, results/*/x2_curvature*, figures/*/x2_curvature.* | .agents/handoffs/B21.md |
| B22 | Appendix curvature table + `\rv{}` aliases reading x2_curvature.json | codex | done (verifier pass) | report/make_tables.py, report/make_numbers.py, their tests, report/Makefile, results/*/report_appendix_curvature.tex, results/*/numbers.tex | .agents/handoffs/B22.md |
| B23 | Curvature follow-up from the 3-agent review: both-unit-turning pairing, per-fit noise gaps, scatter, ordering gap by turning number, aliases | codex | done (verifier pass-with-notes: two wording notes applied to main.tex by Claude; stale `curve` string in the JSON kept on purpose) | experiments/x2_curvature.py, report/make_numbers.py, report/make_tables.py, their tests, results/*/x2_curvature*, results/*/report_appendix_curvature.tex, results/*/numbers.tex | .agents/handoffs/B23.md |
| R6 | Curvature analysis in the report (appendix figure + table, one main-text sentence), README row; stats review of the wording | claude | done: appendix paragraph, Fig. 6, Table 9, one H5 sentence; 3-agent review then stats-reviewer re-review (pass-with-notes, all five notes applied); main text ends p. 5; 268 tests pass | report/main.tex, README.md | - |
| F1 | Freeze PROVISIONAL values label-free (PHATE t, steps, zscore floor, affine alpha); fold-1 margin check (half-width < 2.5°) | claude | done: t = 20, steps = 650 frozen; fold-1 C1 half-width 0.42° (< 2.5°), 5° margin stands (results/calibration/h2_fold1) | configs/frozen.yaml | - |
| F2 | Full run (`./run_all.sh`), then Claude + stats-reviewer read every number | claude runs, codex verifies | done: numbers verified (review fail = brief over-spec + concurrent writes; see F2.md) | results/full, figures/full | - |
| R1 | Compact report tables (main: audit, models × readouts, contrasts; appendix: coverage, budget, titration, sensitivity, bin width) | codex | done (R1 pass-with-notes; R1f pass) | report/make_tables.py, tests/test_make_tables.py, report/Makefile, results/smoke/report_*.tex | .agents/handoffs/R1.md (fix: R1f) |
| R2 | Full-run sizing: Bayes decoder cost (6.5 h vs 64 min across runs), cache per (fold, labeled set) | claude | done: Bayes 5–8 s/fit, ripser 0.4 s at 1000 landmarks; full run ≈ 2 h serial, no cache needed | - | - |
| B8 | `./run_all.sh --smoke` end to end; Claude reviews every number | claude | done (2026-12-07 00:23, 136 s, exit 0) | - | - |
| B7 | Report and slides skeleton; PDF and pptx build | claude + codex | done | report/, slides/ | .agents/handoffs/B7.md |
