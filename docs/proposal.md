<!-- Exported 2026-12-06 from the Claude Doc https://claude.ai/artifact/LKgGLq8zx1x6cxaXL3r4vv (rev 36). The doc is the source of truth; re-export after edits. -->

# Intrinsic Geometry or Behavioral Supervision? What a Geometry-Regularized Autoencoder Recovers of the Head-Direction Circle

Revised final project proposal · Geometry and Topology in ML · Dec 6, 2026 · @Xiuqi

## Response to TA feedback

Each point in the TAs' comment now has its own experiment, and the main concern has a two-part exploratory answer.

- **Variance.** In the anterodorsal thalamic nucleus (ADn) population, head direction (HD) explains 83% of spike-count variance above the Poisson noise floor, and 66% of the total variance of the square-root counts the models receive (39% with units weighted equally). Little of the remainder is shared, and most of the shared part lies along the ring.
- **Geometry.** One loop dominates the population cloud only after low-density windows are removed. A label-free coordinate on that loop winds once around the HD circle, but it is about 42° off head direction until it is recalibrated with labels.

| TA point | What the proposal does | Hypothesis | Output |
| --- | --- | --- | --- |
| Activity unrelated to head direction may shape the geometry | Partitions variance against a Poisson floor and counts loops with persistent homology. Then appends untuned units, a decoy ring and a scrambled decoy, all made of real spikes | H1, H4 | Table 1, Fig. 4 |
| How far does the autoencoder's geometry reflect head direction? | Scores every 2-D latent code with head-angle readouts of increasing flexibility (the readout ladder), which separate information, topology and metric | H2 | Table 2, Fig. 2 |
| Add a supervised head-direction objective | Adds a circular supervised loss. Four models share data, labels, initialization and readouts | H2, H3 | Table 2, Fig. 3 |
| Is intrinsic geometry sufficient, or are behavioral labels beneficial? | A decision rule with a 5° margin fixed in advance, a label-budget curve and a nuisance break-point | H2 to H4 | Decision table in Evaluation |

The first proposal's rare-direction question is kept as H5, a secondary hypothesis. Its regularization-weight sweep becomes a sensitivity check, and its linear-head and synthetic-ring controls are replaced by the readout ladder and a rotation-symmetrized surrogate population.

## Problem and motivation

I ask at which level the intrinsic geometry of thalamic head-direction activity matches the head-direction circle, and when behavioral labels become necessary. Three levels are distinguished throughout:

- **Information:** some flexible readout can decode head angle from the activity.
- **Topology:** the activity forms one loop that head angle traverses once, in order.
- **Metric:** equal steps in head angle are equal steps along the loop, so a rotation and a reflection suffice to read the angle.

HD cells in ADn are a standard example of a neural ring. Label-free methods already recover a ring that tracks head angle in this dataset family \[1, 6, 7\], and an Isomap ring has been shown for this animal \[19\], so the existence of the ring is not my contribution. Those studies did not manipulate angular coverage, did not vary the amount of unrelated activity (although \[1\] included every recorded thalamic cell without selecting for tuning), and did not compare against a supervised encoder of matched architecture. Ajabi et al. chose an HD-supervised latent because unsupervised embeddings gave distorted circles, without a controlled comparison \[8\].

A geometry-regularized autoencoder (GRAE) inherits the geometry of its reference embedding \[3\]. That geometry can depart from head direction for three reasons, each with a different remedy:

- **Unrelated activity** (the TAs' concern). Variance that is not head direction shapes the manifold. Remedy: behavioral labels.
- **Sampling density.** Animals visit directions unequally, and diffusion geometry mixes density with geometry unless it is normalized \[5\]. Remedy: density correction, without labels.
- **The population's own metric.** Preferred directions do not tile the circle evenly in this session: no significantly tuned unit prefers 330° to 30°. Equal steps in head angle then need not be equal steps in population space, which breaks the rotational (SO(2)) symmetry of an ideal ring. \[1\] reports the opposite, isometry of arc length and head angle. Remedy: a few labels for calibration.

The exploratory analysis in the next section argues against the first reason inside ADn and leaves the other two open. It cannot separate them, because it did not vary occupancy and its circular coordinate is cohomological, not arc length. H5 separates them. The project as a whole tests what labels add and when, not whether a ring exists.

The answer matters wherever labels are missing or unreliable and label-free manifold methods are the only option, as in sleep, where no head angle exists.

**Originality.** The problem is new: I found no study that asks at which level a learned geometry matches a behavioral variable, or that locates the dose of competing structure at which labels become necessary. The regularization is an adaptation: a PHATE geometry term and a circular supervised term act on the same 2-D code, with a label budget between them. The evaluation uses the structure of the data: a Poisson noise floor, a ring of known topology, and nuisance built from real spikes. Contributions:

1. A readout ladder that separates information, topology and metric when asking whether a learned geometry reflects a behavioral variable.
2. A matched comparison of geometry regularization, behavioral supervision and their hybrid in one autoencoder family. To my knowledge, geometry-regularized autoencoders have not been applied to head-direction populations.
3. A label-budget curve in the spirit of manifold regularization \[9\] (geometry from all windows, labels from a few), with a PHATE coordinate penalty in place of the graph-Laplacian penalty.
4. A nuisance titration from real spikes, with a variance-matched scrambled control, that locates where intrinsic geometry stops being sufficient.

## Exploratory results that motivate the hypotheses

Two exploratory analyses set the thresholds below. Both used the session that the main study reuses, so they motivate the hypotheses and do not test them.

**Pilot from the first proposal.** Under 13:1 imbalance, linear-readout error fell from 51.9° (AE) to 18.5° (GRAE), and kNN-readout error from 19.4° to 15.8°, over three paired seeds. The regularization weight was selected with labeled validation error, and the pilot used per-unit standardization, one chronological split and 2 s guards, so it will be rerun under this protocol.

**Dataset analysis.** A script (`feasibility_probe/probe_hd_dataset.py`, fixed seed) reproduces the first proposal's dataset numbers. The topology, circular-coordinate and surrogate rows used z-scored square-root counts, and the variance share used raw counts. None used the centered square-root counts that are primary here, so H1 recomputes every row under the frozen preprocessing. The density filter, and the circular coordinate on the filtered cloud, were added after the first results were seen.

| Check | Exploratory result |
| --- | --- |
| HD tuning | 28 of 31 ADn units pass p < 0.01 on both mean vector length and Skaggs information (2,000 circular-shift shuffles; 27 after Bonferroni). None of the 18 other thalamic units passes both; their pooled cross-validated HD R² is −0.005 |
| Variance | HD explains 83% of supra-Poisson raw-count variance (pooled over units, later-time block; 81% interleaved) and 66% of total square-root-count variance. With units weighted equally the HD R² is 0.40, against 0.45 for a surrogate with the same tuning and only Poisson noise |
| Residual | Angular head velocity, its interaction with head angle, and the 18 other units have cross-validated R² between −0.003 and 0.001. Session-time terms are negative, so there is no generalizable drift. About 10% of the normalized residual is shared, and about 85% of that lies along the ring's tangent and gain directions |
| Persistent homology | With a density filter one loop dominates: first-to-second lifetime ratio 2.58 against a null maximum of 1.17 (40 unit-shift shuffles). Without it, three loops exceed the null maximum lifetime (1.34, 1.34 and 1.10 against 0.92; 100 shuffles), and the first two are near-equal (ratio 1.005) |
| Circular coordinate | DREiMac on the density-filtered cloud only (chance level on the full cloud); transductive, since test windows are in the cloud. Winding number 1. Sector-balanced error 41.9° after rotation and reflection only, and 12.9° after a 72-bin lookup fitted on 5,505 training labels that follows the winding direction in 83% of steps |
| REM sleep | Same pipeline: no dominant loop (ratio 1.13, p = 0.065). Wake tuning curves still fit REM activity: 0.45 nats per spike above a rate-only model, against 0.82 in wake |
| Decoders | Bayesian decoder on 31 ADn units: 9.6° sector-balanced on the full training block, 9.9° on 720 balanced windows. Under 13:1 its scarce-quadrant error averages 11.9° over 12 placements (range 8.5° to 16.0°), against 9.8° elsewhere. Linear ridge: 12.6° |

Inside ADn, then, little activity is unrelated to head direction. The topology is right after density filtering, and a label-free coordinate is not yet metric. The rare-direction effect in the pilot is more likely a property of how the 2-D code is laid out and read out than of missing information.

## Dataset and sufficiency

One public session supplies the HD population, a simultaneously recorded untuned population and unlabeled sleep: Mouse32-140822 from Peyrache et al. \[2\], distributed as an NWB file with the pynapple tutorial \[15\].

| Item | Value |
| --- | --- |
| Units | 49 thalamic units: 31 ADn and 18 others. ADn units are selected by electrode location, not by tuning; 3 of the 31 are not significantly tuned |
| Wake | 32.65 min in an open field; head angle sampled at 39 Hz; 64 tracking gaps totaling 131 s; no position data |
| Windows | 200 ms windows with at least 3 tracking samples: 9,176 |
| Sleep (unlabeled) | REM 42.75 min, 12,825 windows |
| Temporal dependence | Head-angle autocorrelation falls below 1/e at 6.4 s: on the order of 150 independent samples |
| Natural occupancy | Most- to least-visited 30° sector 2.95:1 over the session; 1.7:1 to 5.8:1 across the five training sets below |

**Preprocessing.** Spike counts are square-rooted and centered with training-window statistics. Per-unit z-scoring with a variance floor is a sensitivity analysis, because it gives weakly tuned and untuned units more weight.

**Splits.** Wake is cut into five contiguous blocks for rotating blocked cross-validation: three blocks train, one validates, one tests. Guards remove 20 s from the training side of every boundary between blocks with different roles. Blocks and bootstrap resampling use wall-clock time, and nothing is smoothed across a tracking gap. Every fit uses exactly 720 training windows. After guards every training set holds at least 170 windows per sector, so all sampling designs below are feasible in every fold.

**Coverage.** Natural occupancy is the primary condition because it uses no labels. Two controlled conditions use labels to define the sampling. Balanced: 60 windows per sector. 13:1: 6 windows in each of three adjacent sectors (the scarce quadrant) and 78 in each of the other nine. The four disjoint scarce quadrants form the orbit of one quadrant under C4, the group of 90° rotations. Each of the four seeds uses a different placement, so every fold covers the whole orbit and results are averaged over it. No conclusion then rests on one direction being easy or hard to decode.

**Sufficiency.** Every training set holds enough windows per sector for the 78-per-sector design. Whether the 5° margin is resolvable is checked on December 7 (Evaluation). Compute is not a constraint: about 930 small fits, a few CPU-hours on a laptop. The study covers one animal and one session whose wake data were all inspected, so every conclusion is conditional on it. Mouse32 was not among the three animals with good label-free decoding in \[1\], which \[1\] attributes to cell count; whether this session was analyzed there is not stated. Replication on a second session of DANDI 000056 is future work.

## Geometric and topological approach

One autoencoder family carries every comparison, so the only thing that changes between models is where geometry and behavior enter the loss. I write label-free for what the TAs call unsupervised: no head-angle label enters the encoder loss, the PHATE reference or model selection.

**Model.** The encoder is a 31-64-32-2 multilayer perceptron with a mirrored decoder (31 + k inputs when k units are appended in H4). For window i with input x\_i, reconstruction x̂\_i, latent code z\_i, PHATE reference y\_i and head angle θ\_i, with L the set of labeled windows:

```latex
\mathcal{L} = \mathrm{MSE}(x,\hat{x}) + \lambda_g\,\mathrm{MSE}(z,y) + \lambda_s\,\frac{1}{|L|}\sum_{i\in L}\Bigl[1-\cos\bigl(\theta_i - s\,\arg(z_i)-\varphi\bigr)\Bigr]
```

- **Geometry term (course: PHATE, GRAE).** y is a 2-D PHATE embedding \[4\] fitted on the 720 training windows and held fixed, as in GRAE \[3\], with fixed diffusion time, the SMACOF solver and a fixed seed. It is centered and divided by one scalar RMS, which keeps its aspect ratio. It uses no labels.
- **Supervised term (the TAs' suggestion).** A cosine loss on the polar angle of the code. The offset φ is learned and the orientation s = ±1 is fixed before training. For the hybrid, s is the sign that best aligns the PHATE reference with the labels, which also initializes φ; for the supervised AE, s = +1. The radius stays free, so variability unrelated to angle can be encoded there.
- **Models.** AE (λ\_g = 0, λ\_s = 0), GRAE (0.1, 0), supervised AE (0, 1) and hybrid (0.1, 1). λ\_g = 0.1 is the middle of the pilot grid. The pilot did not record how this value was chosen, so I treat it as possibly label-informed: it is fixed before the main study, and Table 2 is repeated at 0.01 and 1 on fold 1.
- **Training.** Full-batch on the 720 windows with Adam (learning rate 10⁻³) for a fixed number of steps, so the loss above holds at every label budget. The step count is one value for all models, set on fold 1 from the validation reconstruction error of the AE. Elsewhere the validation block only gives label-free learning curves.

&#91;embedded content: model schematic · 4 arms, 3 loss terms, 4 readouts\]

Labels reach the encoder only through the supervised term, and every arm is scored with the same four readouts on held-out blocks.

**Readout ladder.** Each frozen code is scored by head-angle readouts of increasing flexibility, fitted on the same labeled windows for every model.

| Readout | Free parameters | Passing means |
| --- | --- | --- |
| Rigid (R0) | Rotation and reflection of the code's arc-length coordinate | Information, topology and metric |
| Monotone map (R1) | R0 plus a monotone piecewise-linear circle map with six knots (five parameters) | Information and topology |
| kNN (R2) | Circular mean of the k nearest training codes, k = min(10, ⌈n\_L/12⌉) | Information |
| Affine (side reference) | Ridge regression to (cos θ, sin θ), penalty fixed in advance | Linear accessibility, as scored in the first proposal |

R0 places the ring without labels. A Taubin circle fit to the training codes gives the center, a closed curve with four Fourier harmonics is fitted around it, and each code receives its normalized arc length along that curve. Labels fit only the rotation and the reflection. A label-fitted center is not used, because it acts as a two-parameter reparametrization and would hide the distortion R0 is meant to detect. R1 is monotone by construction: θ̂ = φ + s·2π·C(u), where u is the R0 coordinate and C is piecewise linear with increments softmax(w). The radial coefficient of variation is reported for every code, so a disc-like code is visible as such. The supervised models are also read by their own trained angle head.

**Diagnostics of the codes.** Labels enter only where marked.

- **Persistent homology of the population cloud** (label-free): Vietoris–Rips filtration, degree-1 homology (loops), Ripser \[13\] through ripser.py \[20\]. The pipeline is frozen: declared preprocessing, PCA to 6 dimensions, a density filter that drops the 20% of windows farthest from their 20th neighbor (following \[1\]), and 1,000 landmarks chosen by greedy farthest-point (maxmin) sampling. The null shifts each unit's spike train by an independent lag and reruns the pipeline \[14\], with at least 200 shuffles (Gardner et al. used 1,000). Filtered and unfiltered results are both reported. For the PHATE reference and the codes, the first-to-second lifetime ratio is reported without a null.
- **Two circular coordinates of the population.** One from persistent cohomology \[12\] (label-free), and one from arc length along the fitted tuning-curve ring, the parametrization used in \[1\] (labels fit the tuning). The metric claim then does not rest on one construction.
- **Winding number** of each code around the HD circle (label-scored).
- **Arc-length share per 30° sector, m** (label-scored). It is measured on held-out codes subsampled to equal counts per sector, from a conditional-mean curve with six Fourier harmonics. It is compared with occupancy q through log m(s, c) = a\_s + b\_c + γ log q(s, c), where sector effects a\_s absorb tuning and condition effects b\_c absorb normalization. It is also compared with the Fisher speed ‖d√f(θ)/dθ‖ of the fitted tuning curves f (course: pullback metrics).

**Data-level audit (H1).** Fourier tuning curves per unit are fitted on training blocks. The HD share is computed on variance above the Poisson floor and compared with a surrogate population that has the same tuning and only Poisson noise. The residual is regressed on angular head velocity, session time and the 18 other units. It is projected on two directions per window: the ring's tangent (a shift of the represented angle) and the gain direction (all rates scaled together).

**Nuisance operations (H4).** Three operations, all made of real spikes, with dose expressed as added variance ρ relative to the 31 ADn units:

- **Untuned:** append the 18 other thalamic units (ρ ≈ 0.2 on centered square-root counts). This is also run with z-scoring, where they carry 37% of the variance.
- **Decoy ring:** append copies of k ADn units shifted by one common lag of 60 s inside each cross-validation block, so no activity crosses a fold boundary. Subsets are nested, drawn once with a fixed seed and stratified by preferred direction, so each tiles the circle; k ∈ {16, 24, 31}. The correlation between cos and sin of θ(t) and θ(t − lag) must stay below 0.05.
- **Scrambled decoy:** the same 31 copies, each with its own lag. It keeps single-unit statistics and ρ = 1 but removes the shared ring.

The 31 original units are untouched, so the 31-D decoder is identical at every dose. By symmetry a label-free code cannot prefer the real ring over a full decoy at k = 31, so that dose is a positive control, not a test.

**Gauge symmetry: quotient, not average.** A 2-D code is meaningful only up to O(2), the group of rotations and reflections, because neither the loss nor PHATE fixes its orientation. Every comparison therefore removes O(2) by taking a quotient, not an average. The supervised term learns φ and s, R0 fits a rotation and a reflection, and seeds are compared after Procrustes alignment. Averaging the supervised term over rotations would make it vanish, because the mean of cos(θ − arg z − φ) over uniform φ is 0.

**SO(2)-symmetrized surrogate (H5).** No exact rotation acts on the 31 recorded neurons: their preferred directions and tuning widths are uneven. I build the nearest population that has this symmetry by group averaging. Each unit's training-block tuning curve is shifted so that its preferred direction sits at 0°, and the shifted curves are averaged into one shape. That shape is placed at 31 evenly spaced preferred directions, and Poisson spikes are drawn along the real head-angle sequence.

This is the Reynolds projection of the tuning model onto rotation-invariant models, so the surrogate's Fisher information is constant around the circle. Labels are used to build the surrogate only, never inside a model. Symmetry breaking in a code is measured by the non-constant Fourier coefficients of its arc-length share m, whose average over all rotations is uniform.

## Hypotheses and experiments

Overall hypothesis: on this session, label-free geometry gives the HD circle in information and topology but not in metric, so labels are needed only for calibration unless a structured competing signal is present. Four core sub-hypotheses test this in parallel; H5 is secondary and the first item cut. Every error is sector-balanced circular MAE in degrees (Evaluation), and one margin, 5°, separates "same" from "different".

**H1 Audit (estimation, no network).** How much of the population's variance and topology is head direction?

- *Estimates.* HD share of supra-Poisson variance and of total square-root-count variance; loop dominance against the unit-shift null; winding number; rigid and monotone-map error of both population circular coordinates. Bin widths of 200 ms, 400 ms and 1 s.
- *Status.* The exploratory analysis measured these quantities on the same windows, so H1 replicates them under the frozen protocol and is not an independent test. Any estimate that reverses the exploratory reading is reported as a discrepancy.
- *Primary metric.* HD share of supra-Poisson variance (%), block-bootstrap 95% CI.

**H2 What supervision adds.** A GRAE code carries the same HD information as a supervised AE code and has the circle's ordering, but not its metric.

- *Prediction.* At natural occupancy and full labels, GRAE is within 5° of the supervised AE under kNN (C1). Within GRAE, rigid minus monotone-map error exceeds 5°, while monotone-map minus kNN error stays below 5° (C2).
- *Falsified if* GRAE is worse than the supervised AE by more than 5° under kNN, or the rigid readout is within 5° of the monotone map.
- *Primary metric.* Paired differences in error (°).
- *Run.* Natural, balanced and 13:1 coverage; the four models, plus a supervised AE weighted by inverse sector frequency under 13:1 \[16\]; 5 folds by 4 seeds. About 260 fits.

**H3 Label budget.** The PHATE geometry term reduces the number of labels a supervised encoder needs.

- *Prediction.* With 12 labeled windows the hybrid beats the supervised AE by more than 5°, each read by its own trained angle head (C3). With 720 they are within 5°.
- *Falsified if* the interval at 12 labels lies below 5°, or the two still differ by more than 5° at 720.
- *Primary metric.* Error against number of labels; the pair of adjacent budgets between which the interval first falls inside ±5°.
- *Run.* n\_L ∈ {12, 48, 180, 720} at natural occupancy. The supervised AE and hybrid are retrained; GRAE is only read out again. At 12 labels the labeled set is redrawn ten times per fold, and the interval comes from a two-level bootstrap over draws and time blocks. Twelve random labels leave about 4 of 12 sectors unlabeled, so error is reported separately for labeled and unlabeled sectors. The curve also shows GRAE under the rigid readout and the ridge and Bayesian decoders fitted on the same labels. About 180 fits; 720 labels reuses H2.

**H4 Nuisance titration.** Added activity breaks intrinsic geometry only when it is structured.

- *Prediction.* At equal added variance (ρ = 1), the supervised benefit B = error(GRAE) − error(hybrid) under kNN is more than 5° larger for the decoy ring than for the scrambled decoy (C4). B changes by less than 5° with the 18 untuned units, as \[1\] suggests by recovering the ring with all thalamic cells included. The break-point lies between k = 16 and k = 24 decoy units.
- *Falsified if* the scrambled decoy raises B as much as the decoy ring, B rises with the untuned units, or the break-point falls outside that bracket.
- *Primary metric.* B (°) against dose; the pair of adjacent doses that brackets the break-point. B uses the hybrid because it differs from GRAE only by the supervised term. Error for the decoy angle, and the share of fits whose code follows the decoy, are reported at every dose.
- *Run.* GRAE, supervised AE and hybrid at natural occupancy: untuned 18; decoy k ∈ {16, 24, 31}; scrambled 31. About 300 fits; dose 0 reuses H2.

**H5 Coverage and symmetry (secondary).** Rare-direction errors of 2-D codes come from how the code is laid out, not from missing information, and the metric distortion comes from broken rotational symmetry of the tuning, not from sampling density.

- *Prediction.* Under 13:1 the Bayesian decoder loses less than 5° in the scarce quadrant. The AE loses more than 5° there under the affine readout and less than 5° under kNN. For GRAE the interval of γ lies inside \[−0.25, 0.25\], and m follows Fisher speed. On the SO(2)-symmetrized surrogate, GRAE's rigid-minus-monotone gap falls below 5°.
- *Falsified if* the decoder loses more than 5°, the AE penalty persists under kNN, the interval of γ excludes 0, or the gap stays above 5° on the surrogate.
- *Primary metric.* GRAE's rigid-minus-monotone gap, real versus symmetrized (°). Also reported: scarce-quadrant penalty relative to balanced training, averaged over the C4 orbit, and γ with its interval.
- *Run.* Reuses the balanced and 13:1 fits of H2, plus AE and GRAE on the surrogate at all three coverages. About 120 fits.

**Scope limits.** Sensitivity runs use fold 1 at natural occupancy only: z-scored inputs, λ\_g and λ\_s over {0.01, 0.1, 1}, and a control whose labels are shifted in time by at least 60 s. That adds about 70 fits, reported in the appendix. Bin-width sensitivity covers the HD share and the loop ratio only.

**Baselines in every table.** PCA-2 and PHATE-2, the 2-D PCA and PHATE embeddings (a held-out window takes the mean coordinates of its 5 nearest training windows); the 31-D ridge decoder; the Bayesian decoder with Poisson likelihoods from the fitted tuning curves on all 31 ADn units, as the reference decoder; chance (90°); and the time-shifted-label control.

## Evaluation

Every claim is a paired difference in one error measure against a 5° margin, and four contrasts fixed in advance (C1 to C4, defined in the hypotheses) decide the TAs' question.

**Error measure.** Sector-balanced circular mean absolute error in degrees. Per-sector errors are computed on predictions pooled over the five test blocks, then averaged over the twelve 30° sectors. Chance is 90°.

**Inference.** Per-window errors are averaged over seeds before resampling. Intervals come from a paired block bootstrap with 20 s blocks and 10,000 resamples. Each contrast is tested against its margin with a one-sided bootstrap p-value (C1 as non-inferiority), Holm-adjusted over C1 to C4; unadjusted 95% intervals are shown. Seed and fold spread is reported beside every interval, and a contrast whose position relative to the margin differs between folds is reported as unstable. The margin reflects within-window head motion: the head turns a median of 6.6° in one window. On December 7 the half-width of one paired contrast is measured on fold 1, and the 5° margin stands only if it is below 2.5°.

**Decision rule for the TAs' question.** Three gaps are read for GRAE at natural occupancy and full labels, each with its interval:

- information gap G\_I = GRAE(kNN) − supervised AE(kNN);
- ordering gap G\_O = GRAE(monotone map) − GRAE(kNN);
- metric gap G\_M = GRAE(rigid) − GRAE(monotone map).

A gap is closed if its interval lies below +5°, open if it lies above +5°, and unresolved otherwise.

| Outcome | Conclusion |
| --- | --- |
| G\_I open | Behavioral supervision is necessary for HD information |
| G\_I closed, G\_O open | The label-free code carries HD but is not an ordered ring; labels do more than calibrate |
| G\_I closed, G\_O closed, G\_M open | Right topology, wrong metric: labels are needed only for calibration, and H3 says how few |
| All three closed | Intrinsic geometry is sufficient at all three levels |
| Any gap unresolved | Reported as unresolved, with no sufficiency claim |

If the interval of G\_I lies below −5°, supervision costs information, and that is reported. The AE is read through the same gaps: if it also closes G\_I, sufficiency for information is a property of the recording, not of the geometry term. H4 states how much structured activity moves the recording from one row to another.

**Generalization evidence.** Held-out time blocks in every fold; coverage shift (trained at 13:1, scored sector-balanced); nuisance doses as controlled distribution shift; REM sleep if the REM extension runs.

**Report and figures.** The report follows the NeurIPS format in 4 to 5 pages; sweeps, sensitivity rows and extensions go to an appendix.

- Fig. 1: model schematic (above).
- Fig. 2: latent codes colored by head angle, models by coverage, with the symmetrized surrogate as a last row.
- Fig. 3: label-budget curves with intervals.
- Fig. 4: dose-response curves of B, with persistence diagrams at three doses.
- Table 1: audit estimates with intervals.
- Table 2: models by readouts, with paired intervals and reconstruction error.

The abstract reports G\_I and G\_M with intervals, against the Bayesian decoder. The video covers problem, approach (schematic on screen), challenges, results and future work in under 5 minutes. It shows codes forming during training, a decoded-versus-tracked compass, and the code ring switching to the decoy as the dose grows.

## Anticipated challenges and mitigations

The main risk is a comparison that the supervised models win by construction, so the decisive contrasts sit where their loss gives no automatic advantage.

| Challenge | Mitigation |
| --- | --- |
| An encoder trained on tracked angle wins tracked-angle metrics by construction | Decisions rest on the kNN information gap, a within-GRAE readout gap, the 12-label budget and a variance-matched nuisance contrast. Full-label supervised numbers are descriptive |
| Labels leak into label-free models | Weights fixed in advance, a label-free step count, one labeled set for all models, natural occupancy as the primary condition |
| No untouched data; one animal, one session | Frozen tagged configuration, rotating cross-validation, H1 framed as estimation, conclusions stated as conditional |
| Autocorrelated windows (about 150 independent samples) | 20 s guards and block bootstrap; seed and fold stability reported |
| Tracked angle is a noisy label \[1\] | Every score shown between the Bayesian decoder and the time-shifted-label control |
| Topology depends on the pipeline | Frozen pipeline, filtered and unfiltered results; no ring is claimed from a code trained with a ring prior or labels |
| The exploratory coordinate needed a flexible 72-bin lookup | The monotone map may be too stiff, so both population coordinates are reported and a large monotone-map error is checked against kNN before it is read as wrong ordering |
| No position or running speed in the file | Speed \[6\] and place \[18\] confounds cannot be tested and are listed as limitations |
| One week of work | A go/no-go check on Wednesday and a fixed cut order (next section) |

## Implementation in Python and timeline

All code targets one Python 3.12 environment pinned in requirements.txt: PyTorch for models; phate and graphtools for the reference; scikit-learn, NumPy and SciPy for readouts, decoders and statistics; h5py for NWB; ripser and DREiMac for topology; matplotlib for figures. Building it is the first task on December 7, because PyTorch and phate currently run under Python 3.13 and ripser and DREiMac under 3.12 on this laptop. The fallback computes PHATE references in a second environment and caches them. The repository has a README with install and run commands, fixed seeds, a hash-checked data download, and one command per table and figure.

| Script | Produces |
| --- | --- |
| `scripts/download_data.py` | NWB file from OSF, SHA-256 checked |
| `experiments/h1_audit.py` | Table 1 |
| `experiments/h2_models_by_readouts.py` | Table 2 and Fig. 2 (H2 and H5) |
| `experiments/h3_label_budget.py` | Fig. 3 |
| `experiments/h4_titration.py` | Fig. 4 |
| `configs/frozen.yaml` | Every hyperparameter, threshold and seed |

Training is full-batch over the 720 windows, so the supervised mean runs over all of L at every step:

```python
import torch
import torch.nn.functional as F

def hybrid_loss(x, x_hat, z, y_ref, theta, labeled, s, phi,
                lam_g=0.1, lam_s=1.0, r_min=0.05):
    """Reconstruction + PHATE geometry + circular supervision.

    theta: radians, shape (B,); labeled: bool mask, shape (B,);
    z, y_ref: shape (B, 2); s: +1 or -1; phi: learned scalar.
    """
    assert labeled.dtype == torch.bool
    loss = F.mse_loss(x_hat, x) + lam_g * F.mse_loss(z, y_ref)
    if lam_s > 0 and labeled.any():
        zl = z[labeled]
        # unit vector; the clamp bounds the gradient near z = 0
        u = zl / zl.norm(dim=1, keepdim=True).clamp_min(r_min)
        t = s * (theta[labeled] - phi)
        # equals cos(theta - s * arg(z) - phi) for s = +1 or -1
        cos_err = u[:, 0] * torch.cos(t) + u[:, 1] * torch.sin(t)
        loss = loss + lam_s * (1 - cos_err).mean()
    return loss
```

&#91;embedded content: project timeline · December 7 to 13, one gate, one deadline\]

The Wednesday check decides whether the optional extensions run, and the report starts on Friday whatever the state of the experiments.

**Go/no-go check and cut order.** On Wednesday December 9 at noon, if Table 2 is not generated by script, I drop the optional extensions, the untuned-unit dose and H5. If more time is lost, H3 goes to 12 and 720 labels, the k = 24 dose is dropped, and seeds go from four to three. The floor that is never cut is also the minimum deliverable: H1; H2 with all four models at natural occupancy; H3 at 12 and 720 labels; and the decoy axis of H4 at k ∈ {0, 16, 31} with the scrambled control; all on three folds by three seeds.

## Optional extensions and alternatives

This section lists what I will add if the core finishes early, and what I considered and left out.

Optional extensions, in order:

- **REM extension.** Wake-trained encoders applied to the 12,825 REM windows, with no parameter fitted on REM: agreement of latent angle across models, temporal continuity, and wake-tuning likelihood against a unit-shift null. Persistent homology is not used, because the exploratory pipeline found no dominant loop in REM.
- **Withheld-arc extension.** Labels are masked for one 90° arc while its windows stay in training; hybrid against supervised AE inside the arc, by depth into the gap.
- **Bottleneck control.** A 3-D AE and GRAE under 13:1, to check that rare-direction errors come from the layout of the code and not its width.

Alternatives considered and left out:

- **Topological autoencoder loss \[11\] or a loop-persistence term.** The published topological autoencoder matches 0-dimensional persistence pairings only, so it does not constrain the loop. An added degree-1 term would, but persistence gradients are costly and unstable at this scale, so persistent homology stays a diagnostic.
- **Density-normalized reference.** A fixed-bandwidth diffusion-map reference with α = 0 and α = 1 \[5\], the anisotropic normalization rather than PHATE's kernel decay. It becomes the next step if H5 finds γ away from 0.
- **Held-out-neuron likelihood.** The Poisson log-likelihood of each unit given a model's latent angle, a metric on which supervision can lose because tracked angle is noisier than the internal coordinate \[1\]. It needs every model retrained with input-unit dropout, so it is future work.
- **CEBRA \[10\].** Contrastive embeddings with behavior or time labels are a different model family; they would add a benchmark row, not a controlled contrast.
- **Circular-latent models (manifold GPLVM \[17\], spline fitting \[1\]).** They fix the latent topology before fitting, by cross-validated model comparison in \[17\] and by persistent homology in \[1\]. That answers a different question than whether an unconstrained learned code is the ring.

## References

1. Chaudhuri R, Gercek B, Pandey B, Peyrache A, Fiete I. The intrinsic attractor manifold and population dynamics of a canonical cognitive circuit across waking and sleep. Nature Neuroscience 22:1512–1520 (2019). [doi:10.1038/s41593-019-0460-x](https://doi.org/10.1038/s41593-019-0460-x)
2. Peyrache A, Lacroix MM, Petersen PC, Buzsáki G. Internally organized mechanisms of the head direction sense. Nature Neuroscience 18:569–575 (2015). [doi:10.1038/nn.3968](https://doi.org/10.1038/nn.3968). Data: CRCNS th-1, [doi:10.6080/K0G15XS1](https://doi.org/10.6080/K0G15XS1); NWB release [DANDI 000056](https://dandiarchive.org/dandiset/000056).
3. Duque AF, Morin S, Wolf G, Moon KR. Geometry regularized autoencoders. IEEE Transactions on Pattern Analysis and Machine Intelligence 45(6):7381–7394 (2023). [doi:10.1109/TPAMI.2022.3222104](https://doi.org/10.1109/TPAMI.2022.3222104)
4. Moon KR et al. Visualizing structure and transitions in high-dimensional biological data. Nature Biotechnology 37:1482–1492 (2019). [doi:10.1038/s41587-019-0336-3](https://doi.org/10.1038/s41587-019-0336-3)
5. Coifman RR, Lafon S. Diffusion maps. Applied and Computational Harmonic Analysis 21(1):5–30 (2006). [doi:10.1016/j.acha.2006.04.006](https://doi.org/10.1016/j.acha.2006.04.006)
6. Rybakken E, Baas N, Dunn B. Decoding of neural data using cohomological feature extraction. Neural Computation 31(1):68–93 (2019). [doi:10.1162/neco\_a\_01150](https://doi.org/10.1162/neco_a_01150)
7. Rubin A et al. Revealing neural correlates of behavior without behavioral measurements. Nature Communications 10:4745 (2019). [doi:10.1038/s41467-019-12724-2](https://doi.org/10.1038/s41467-019-12724-2)
8. Ajabi Z, Keinath AT, Wei X-X, Brandon MP. Population dynamics of head-direction neurons during drift and reorientation. Nature 615:892–899 (2023). [doi:10.1038/s41586-023-05813-2](https://doi.org/10.1038/s41586-023-05813-2)
9. Belkin M, Niyogi P, Sindhwani V. Manifold regularization: a geometric framework for learning from labeled and unlabeled examples. Journal of Machine Learning Research 7:2399–2434 (2006). [jmlr.org](https://www.jmlr.org/papers/v7/belkin06a.html)
10. Schneider S, Lee JH, Mathis MW. Learnable latent embeddings for joint behavioural and neural analysis. Nature 617:360–368 (2023). [doi:10.1038/s41586-023-06031-6](https://doi.org/10.1038/s41586-023-06031-6)
11. Moor M, Horn M, Rieck B, Borgwardt K. Topological autoencoders. ICML 2020, PMLR 119:7045–7054. [proceedings.mlr.press](https://proceedings.mlr.press/v119/moor20a.html)
12. de Silva V, Morozov D, Vejdemo-Johansson M. Persistent cohomology and circular coordinates. Discrete & Computational Geometry 45:737–759 (2011). [doi:10.1007/s00454-011-9344-x](https://doi.org/10.1007/s00454-011-9344-x). Software: Perea JA, Scoccola L, Tralie CJ. DREiMac. Journal of Open Source Software 8(91):5791 (2023). [doi:10.21105/joss.05791](https://doi.org/10.21105/joss.05791)
13. Bauer U. Ripser: efficient computation of Vietoris–Rips persistence barcodes. Journal of Applied and Computational Topology 5:391–423 (2021). [doi:10.1007/s41468-021-00071-5](https://doi.org/10.1007/s41468-021-00071-5)
14. Gardner RJ et al. Toroidal topology of population activity in grid cells. Nature 602:123–128 (2022). [doi:10.1038/s41586-021-04268-7](https://doi.org/10.1038/s41586-021-04268-7)
15. Viejo G et al. Pynapple, a toolbox for data analysis in neuroscience. eLife 12:RP85786 (2023). [doi:10.7554/eLife.85786](https://doi.org/10.7554/eLife.85786). Tutorial data: [osf.io/jb2gd](https://osf.io/jb2gd)
16. Yang Y, Zha K, Chen Y-C, Wang H, Katabi D. Delving into deep imbalanced regression. ICML 2021, PMLR 139:11842–11851. [proceedings.mlr.press](https://proceedings.mlr.press/v139/yang21m.html)
17. Jensen KT, Kao T-C, Tripodi M, Hennequin G. Manifold GPLVMs for discovering non-Euclidean latent structure in neural data. NeurIPS 33 (2020). [arXiv:2006.07429](https://arxiv.org/abs/2006.07429)
18. Peyrache A, Schieferstein N, Buzsáki G. Transformation of the head-direction signal into a spatial code. Nature Communications 8:1752 (2017). [doi:10.1038/s41467-017-01908-3](https://doi.org/10.1038/s41467-017-01908-3)

19) Viejo G, Peyrache A. Precise coupling of the thalamic head-direction system to hippocampal ripples. Nature Communications 11:2524 (2020). [doi:10.1038/s41467-020-15842-4](https://doi.org/10.1038/s41467-020-15842-4)
20) Tralie C, Saul N, Bar-On R. Ripser.py: a lean persistent homology library for Python. Journal of Open Source Software 3(29):925 (2018). [doi:10.21105/joss.00925](https://doi.org/10.21105/joss.00925)
