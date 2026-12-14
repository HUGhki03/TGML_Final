# Video slides: outline (≤ 5 minutes)

Written by Claude; built into `slides/tgml_final.pptx` by
`slides/build_slides.py`. Format: one slide per `## ` heading; `- ` bullets;
`![](path)` images (GIFs play in PowerPoint); `> ` speaker notes, which are
the video script. Numbers come from `results/full/` (verified run of
2026-12-07); if a number in the report changes, change it here too.

The narrated video itself is built by code from `video/script.yaml`
(`./video/make_video.sh`); the speaker notes below are the same narration, and
these slides are the fallback for a live recording.

## Is the learned ring the head-direction circle?
![](figures/full/anim/compass.gif)
- 31 anterodorsal thalamic units; 33 minutes of free exploration
- Head direction explains 80% of the variance above Poisson noise (64% of square-root-count variance)
- But at which level does a label-free ring match head direction: information, topology, or metric?
- Xiuqi Qian · CPSC 6440
> 0:00–0:47. When a mouse turns its head, neurons in its thalamus keep track of the direction it faces. Here are thirty-one of them, recorded while the animal explores. Take each fifth of a second of their activity as one point, colour it by head direction, and the points trace a ring. Methods that never see the head angle find this ring too. But is that ring the head-direction circle? There are three ways it can match. Information: can the angle be decoded from the ring at all? Topology: is it one loop, in the right order? Metric: do equal turns of the head cover equal distances along it? The answer matters wherever labels are missing, as in sleep, when no head angle can be measured.

## One autoencoder, four losses, one readout ladder
![](figures/fig1_schematic.png)
- AE, GRAE (PHATE geometry), supervised AE (circular loss), hybrid: only the loss differs
- Rigid readout: metric. Monotone readout: topology. Nearest neighbours: information
- Three gaps, a 5° margin and blocked cross-validation, all fixed before the main run
> 0:47–1:38. To find out, I train one autoencoder in four ways. All four squeeze the thirty-one neurons into a two-dimensional code. Only the loss differs. The plain autoencoder just reconstructs its input. GRAE, the geometry-regularized autoencoder, also pulls the code toward PHATE, a label-free diffusion embedding. The supervised model fits the tracked angle, and the hybrid does both. Every code is then scored by the same readout ladder. Nearest neighbours test information. A monotone readout, stretching but never reordering, tests topology. A rigid readout, only a rotation and a reflection, tests the metric. Each step down the ladder costs some accuracy. I count that gap as real only if its whole interval lies above five degrees, a margin fixed before the main run.

## Codes form a ring without labels
![](figures/full/anim/codes_training.gif)
- Plain AE: carries head direction but folds the circle
- GRAE: an ordered ring, coloured by head direction it never saw
> 1:38–1:55. Here are two label-free codes during training, coloured by a head direction neither model sees. The plain autoencoder carries the information but folds the circle over itself. With the geometry term, the code opens into one ordered ring.

## What was hard, and what failed
- The supervised model is trained on the angle it is scored on, so the deciding contrasts are ones where that gives no advantage
- Neighbouring windows are correlated: 20 s guards, block bootstrap
- Persistent homology at 200 ms: one clear loop only after a density filter (ratio 7.8 vs null 1.6; unfiltered 1.1)
- Failed: decoy break-point (7.4° at 16 copies), AE kNN penalty, γ ≠ 0; circular coordinate 59.5° vs pilot 41.9°
> 1:55–2:34. Three things were hard. The supervised model is trained on the very angle it is scored on, so the deciding comparisons are ones where that gives no advantage. Neighbouring windows are correlated, so I test on contiguous blocks with guards of twenty seconds, and bootstrap in blocks of the same length. And at this window length, persistent homology finds one clear loop only after sparse points are filtered away. Three predictions failed, on rare directions, sampling density and the decoy shown later, and the label-free circular coordinate did worse than in my pilot. All are reported, without re-tuning.

## Right topology, wrong metric
![](figures/full/report_fig2_codes.png)
- Information gap 0.5° [0.3, 0.6]: closed
- Ordering gap 1.8° [1.3, 2.2]: closed (PHATE-2 alone is as ordered)
- Metric gap 6.4° [5.5, 7.4]: open in the pooled analysis, but 2 of 5 folds fall below 5°
- On a rotation-symmetrized surrogate the metric gap falls to 0.3°
> 2:34–3:20. Now the main result. GRAE's label-free code decodes head direction with a twelve-degree average error, only half a degree worse than the supervised code. It is an ordered ring. The ordering gap is under two degrees. But it is not metric. Equal turns of the head are not equal steps along the ring, and reading it with a rotation alone costs over six degrees more. Pooled over the five test blocks, that gap exceeds the five-degree margin, though in two blocks it does not. Why? Simulate cells that all respond alike, with preferred directions spaced evenly, and the gap vanishes. The ring becomes almost a perfect circle. The distortion follows the uneven tuning of the recorded cells.

## How many labels?
![](figures/full/report_fig3_budget_titration.png)
- 12 labels: hybrid 16.4° vs supervised 22.3° (benefit 5.9° [4.6, 7.4], unresolved); hybrid 11.1° with 720
- From 48 labels on the two agree within 5°
- GRAE's rigid readout needs only a rotation: 12 labels serve it as well as 720
> 3:20–3:39. If labels only calibrate the ring, a few should do. With twelve labeled windows, the hybrid beats the supervised model by about six degrees, but the uncertainty spans the five-degree margin, so I count it as unresolved. From forty-eight labels on, they agree within the margin.

## When labels become necessary
![](figures/full/anim/decoy_switch.gif)
- 18 untuned cells: no effect
- A decoy ring of real spikes: labels gain 0.5° → 7° (16 copies) → 24° (31 copies); at 31 copies 60% of GRAE codes follow the decoy
- A scrambled decoy of equal variance: 5.7°. Structure far more than variance breaks intrinsic geometry
> 3:39–4:21. When do labels become necessary? I added competing activity built from real spikes. Untuned cells change nothing. But a decoy ring, copies of head-direction cells delayed by one minute, pulls the code away. With thirty-one copies, sixty percent of the label-free codes follow the decoy instead of the head. With no decoy, labels improve the error by half a degree. With sixteen copies, seven degrees. With thirty-one copies, twenty-four degrees. A scrambled decoy with the same variance gives only about six. Structure, far more than variance, breaks intrinsic geometry.

## What this means and what comes next
- Label-free geometry gives head direction in information and topology, not metric (pooled): labels calibrate the readout, a few dozen go a long way
- A structured competing signal raises the benefit of labels far more than unstructured variance
- Next: a second animal; REM sleep with wake-trained encoders; a density-normalized reference
> 4:21–4:50. So, on this session, intrinsic geometry gives you the right ring but not the right ruler. Labels mainly calibrate it, and a few dozen go a long way, unless another structured signal competes for the code. This is one session from one animal, so the next test is a second animal. After that comes sleep, where there is no head angle at all. The repository is public. Thank you.
