# Video slides: outline (≤ 5 minutes)

Written by Claude; built into `slides/tgml_final.pptx` by
`slides/build_slides.py`. Format: one slide per `## ` heading; `- ` bullets;
`![](path)` images (GIFs play in PowerPoint); `> ` speaker notes, which are
the video script. Numbers come from `results/full/` (verified run of
2026-12-07); if a number in the report changes, change it here too.

## Is the learned ring the head-direction circle?
![](figures/full/anim/compass.gif)
- 31 head-direction cells in the anterodorsal thalamus; 33 minutes of free exploration
- Label-free methods recover a ring from such cells
- But at which level does it match head direction: information, topology, or metric?
> 0:00–0:30. As the mouse turns its head, a population of thalamic neurons tracks the direction it faces. The black needle is the tracked direction; the orange needle is our decoder, which errs by about eleven degrees on average. Methods that never see the head angle can recover a ring from these neurons. Is that ring the head-direction circle, and if not, how many behavioral labels does it take to fix it? In short: is intrinsic geometry enough, or are labels necessary?

## One autoencoder, four losses, one readout ladder
![](figures/fig1_schematic.png)
- AE, GRAE (PHATE geometry), supervised AE (circular loss), hybrid: only the loss differs
- Rigid readout: metric. Monotone readout: topology. Nearest neighbours: information
- Three gaps, a 5° margin and blocked cross-validation, all fixed before the main run
> 0:30–1:25. All four models share one encoder that squeezes 31 neurons into a 2-D code. A geometry term pulls the code toward a PHATE embedding computed without labels; a supervised term fits the tracked angle on labeled windows. Each frozen code is read three ways. A nearest-neighbour readout asks whether the code carries head direction at all. A monotone readout asks whether it is a ring in the right order. A rigid readout, only a rotation and a reflection, asks whether equal angles sit at equal distances. The differences between neighbouring rungs are three gaps, judged against a 5-degree margin that I fixed before running anything.

## Codes form a ring without labels
![](figures/full/anim/codes_training.gif)
- Plain AE: carries head direction but folds the circle
- GRAE: an ordered ring, coloured by head direction it never saw
> 1:25–1:55. Here are the codes during training, coloured by head direction, which neither model sees. The plain autoencoder carries the information but folds the circle over itself. With the PHATE geometry term the code opens into one ordered ring.

## What was hard
- A supervised model wins tracked-angle scores by construction, so decisive contrasts sit where its loss gives no automatic advantage
- Neighbouring windows are correlated: 20 s guards, block bootstrap
- The loop is visible only after a density filter; a lag that decorrelates over the session still correlates inside folds
> 1:55–2:30. Three things made this hard. A supervised model wins any score built on the tracked angle, so I put the decisive comparisons where it has no built-in edge. Neighbouring windows are nearly copies of each other, so I split by contiguous time blocks and resampled whole blocks. And the topology depends on the pipeline: one loop dominates only after low-density windows are removed. Some things failed: my predicted break-point for the decoy was wrong, and the label-free circular coordinate was further from metric than in my exploration.

## Right topology, wrong metric
![](figures/full/report_fig2_codes.png)
- Information gap 0.5° [0.3, 0.6]: closed
- Ordering gap 1.8° [1.3, 2.2]: closed
- Metric gap 6.4° [5.5, 7.4]: open in the pooled analysis, but 2 of 5 folds fall below 5°
- On a rotation-symmetrized surrogate the metric gap falls to 0.3°
> 2:30–3:25. GRAE's label-free code holds as much head-direction information as the supervised code, within half a degree, and it is an ordered ring. But it is not metric: reading it with only a rotation costs about six and a half degrees more than a monotone recalibration. That gap is open when folds are pooled, but not in every fold. Where does the distortion come from? When I rebuild the population with the same tuning shape placed evenly around the circle, the gap vanishes, so it tracks the uneven tuning of the recorded cells more than how often the mouse visited each direction.

## How many labels?
![](figures/full/report_fig3_budget_titration.png)
- 12 labels: hybrid 16.4° vs supervised 22.3° (benefit 5.9° [4.6, 7.4], unresolved)
- From 48 labels on the two agree within 5°
- GRAE's rigid readout needs only a rotation: 12 labels serve it as well as 720
> 3:25–3:50. If labels are only needed for calibration, a few should do. With twelve labeled windows the hybrid beats the purely supervised model by about six degrees, though the interval touches the margin; from 48 labels on they agree.

## When labels become necessary
![](figures/full/anim/decoy_switch.gif)
- 18 untuned cells: no effect
- A decoy ring of real spikes: supervised benefit 7° → 24°; at 31 copies 60% of GRAE codes follow the decoy
- A scrambled decoy of equal variance: 5.7°. Structure, not variance, breaks intrinsic geometry
> 3:50–4:15. Then I added competing activity made of real spikes. Untuned cells do nothing. A decoy ring, copies of head-direction cells shifted by a minute, pulls the code away: coloured by the true head direction the ring dissolves, coloured by the decoy's direction it reappears. A scrambled decoy with the same variance costs only about six degrees, just above the margin. The lag decorrelates head direction over the session, though not inside every fold.

## What this means and what comes next
- Label-free geometry gives head direction in information and topology, not metric (pooled): labels calibrate, a dozen go a long way
- Labels become necessary when a structured competing signal is present
- Next: REM sleep with wake-trained encoders; a second animal; a density-normalized reference
> 4:15–4:40. So on this session intrinsic geometry gets you the right ring but not the right ruler; a handful of labels calibrates it, unless another structured signal competes for the code. The next tests are sleep, where there is no head angle at all, and a second animal, to see whether the uneven tuning and its distortion generalize.
