# Video slides: outline (≤ 5 minutes)

Written by Claude; built into `slides/tgml_final.pptx` by
`slides/build_slides.py`. Format: one slide per `## ` heading; `- ` bullets;
`![](path)` images (GIFs play in PowerPoint); `> ` speaker notes, which are
the video script. Numbers come from `results/full/` (verified run of
2026-12-07); if a number in the report changes, change it here too.

## Is the learned ring the head-direction circle?
![](figures/full/anim/compass.gif)
- 31 anterodorsal thalamic units; 33 minutes of free exploration
- Head direction explains 80% of the variance above Poisson noise (64% of square-root-count variance)
- But at which level does a label-free ring match head direction: information, topology, or metric?
- Xiuqi Qian · CPSC 6440
> 0:00–0:37. As the mouse turns its head, thalamic neurons track the direction it faces: black is the tracked direction, orange a label-trained decoder, about eleven degrees off on average. Methods that never see the head angle also recover a ring from these neurons. Is that ring the head-direction circle? It matters wherever labels are missing, as in sleep, when no head angle can be measured. In short: is intrinsic geometry enough, or are labels necessary?

## One autoencoder, four losses, one readout ladder
![](figures/fig1_schematic.png)
- AE, GRAE (PHATE geometry), supervised AE (circular loss), hybrid: only the loss differs
- Rigid readout: metric. Monotone readout: topology. Nearest neighbours: information
- Three gaps, a 5° margin and blocked cross-validation, all fixed before the main run
> 0:37–1:26. All four models share one encoder that squeezes 31 neurons into a 2-D code. GRAE adds a geometry term that pulls the code toward a label-free PHATE embedding; the supervised model fits the tracked angle on labeled windows; the hybrid does both. Nearest neighbours ask whether the code carries head direction. A monotone readout asks whether it is a ring in the right order. A rigid readout, only a rotation and a reflection, asks whether equal angles sit at equal distances. Three gaps, between rungs and against the supervised model, are judged against a 5-degree margin fixed in advance.

## Codes form a ring without labels
![](figures/full/anim/codes_training.gif)
- Plain AE: carries head direction but folds the circle
- GRAE: an ordered ring, coloured by head direction it never saw
> 1:26–1:46. Here are the codes during training, coloured by head direction, which neither model sees. The plain autoencoder carries the information but folds the circle over itself. With the PHATE geometry term the code opens into one ordered ring.

## What was hard, and what failed
- A supervised model wins tracked-angle scores by construction, so decisive contrasts sit where its loss gives no automatic advantage
- Neighbouring windows are correlated: 20 s guards, block bootstrap
- One loop dominates only after a density filter (ratio 7.8 vs null 1.6; unfiltered 1.1)
- Failed: decoy break-point (7.4° at 16 copies), AE kNN penalty, γ ≠ 0; circular coordinate 59.5° vs pilot 41.9°
> 1:46–2:29. A supervised model wins any score built on the tracked angle, so I put the decisive comparisons where it has no built-in edge. Neighbouring windows are correlated, so I split by contiguous time blocks and resampled whole blocks. And the topology depends on the pipeline: one loop dominates only after low-density windows are removed. Three predictions failed, among them the decoy's break-point, and the label-free circular coordinate came out further from metric than in my pilot. I report these as they are and did not re-tune.

## Right topology, wrong metric
![](figures/full/report_fig2_codes.png)
- Information gap 0.5° [0.3, 0.6]: closed
- Ordering gap 1.8° [1.3, 2.2]: closed (PHATE-2 alone is as ordered)
- Metric gap 6.4° [5.5, 7.4]: open in the pooled analysis, but 2 of 5 folds fall below 5°
- On a rotation-symmetrized surrogate the metric gap falls to 0.3°
> 2:29–3:13. GRAE's label-free code holds as much head-direction information as the supervised code and, like its PHATE reference, it is an ordered ring. But it is not metric: reading it with only a rotation costs about six and a half degrees more than a monotone recalibration. That gap is open when folds are pooled, but not in every fold. When I rebuild the population with the same tuning shape placed evenly around the circle, the gap vanishes, so the distortion comes mainly from the uneven tuning of the recorded cells.

## How many labels?
![](figures/full/report_fig3_budget_titration.png)
- 12 labels: hybrid 16.4° vs supervised 22.3° (benefit 5.9° [4.6, 7.4], unresolved); hybrid 11.1° with 720
- From 48 labels on the two agree within 5°
- GRAE's rigid readout needs only a rotation: 12 labels serve it as well as 720
> 3:13–3:36. If labels are only needed for calibration, a few should do. With twelve labeled windows the hybrid, in orange, beats the supervised model, in blue, by about six degrees, but the interval straddles the margin, so this is unresolved; from 48 labels on they agree.

## When labels become necessary
![](figures/full/anim/decoy_switch.gif)
- 18 untuned cells: no effect
- A decoy ring of real spikes: labels gain 0.5° → 7° (16 copies) → 24° (31 copies); at 31 copies 60% of GRAE codes follow the decoy
- A scrambled decoy of equal variance: 5.7°. Structure far more than variance breaks intrinsic geometry
> 3:36–4:12. Then I added competing activity made of real spikes. Untuned cells do nothing. A decoy ring, copies of head-direction cells shifted by a minute, pulls the code away: at 24 and 31 copies GRAE's error for the true head direction roughly triples. With no decoy, labels add under one degree; with 16 copies seven, with 31 copies twenty-four. A scrambled decoy with the same variance gives only about six, just above the margin.

## What this means and what comes next
- Label-free geometry gives head direction in information and topology, not metric (pooled): labels calibrate the readout, a few dozen go a long way
- A structured competing signal raises the benefit of labels far more than unstructured variance
- Next: a second animal; REM sleep with wake-trained encoders; a density-normalized reference
> 4:12–4:41. So on this session intrinsic geometry gets you the right ring but not the right ruler; a few dozen labels go a long way toward calibrating it, unless another structured signal competes for the code. The next tests are a second animal, to see whether this generalizes, and sleep, where there is no head angle at all.
