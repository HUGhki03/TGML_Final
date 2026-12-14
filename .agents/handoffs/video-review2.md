# Video review round 2: verified findings (G1–G44)

Six reviewers read the second build frame by frame; a skeptic checked each finding. Where the verifier's note corrects the proposed fix, the verifier's note wins; where the brief (B29, B30) decides differently, the brief wins.

## Part s1-s2 — score 8

Scenes s1_hook and s2_question (0:00 to 0:48, sheet_00 to sheet_03) have no must-fix problem. I found three should-fix items and three polish items.

What works well: head-direction colours match the legend wheel everywhere (arena rim ticks, needle, pillars, PCA cloud, code ring, dials, beads), and each of the three level cards lights exactly when its caption starts. All text is at least 14 px high in the 960x540 frames, nothing touches the heading or caption band, and the on-screen 79.6% equals the macro hdShare in /Users/qianxiuqi/Desktop/TGML_Final/results/full/numbers.tex.

must_show, s1_hook — all four met:
- **Head arrow driven by tracked angle:** met. The needle moves (about 335° at 0:04, 215° at 0:08) and its colour matches the rim tick it points at; it stays as an inset from 0:14 to 0:20.
- **31 units firing:** met at 0:10 to 0:12 (I counted about 31 pillars, tallest near the needle direction), but the height label is wrong (finding 3).
- **3-D ring coloured by head direction:** met at 0:00 to 0:02 and 0:14 to 0:24.
- **Moving state marker:** met. The white-ringed marker sits in the cloud region whose colour matches the needle in every frame from 0:14 to 0:22.

must_show, s2_question — both met:
- **Three labelled levels:** met. Information appears at 0:30, Topology at 0:34, Metric at 0:38, and all three stay until 0:48.
- **Even versus uneven ticks for the metric level:** met from 0:42. Twelve beads crowd on the code ring near 120° to 150° and 300° to 330°, against twelve even beads on the reference dial. There are no error arcs, and the figure-eight is labelled schematic.

Beyond the 2 s review frames, I decoded extra frames from /Users/qianxiuqi/Desktop/TGML_Final/video/out/tgml_final_silent_captioned.mp4 into the scratchpad to check the s1/s2 cut and the 29 s transition; nothing in the project was edited or built.
### G1 [should-fix] s1_hook -> s2_question (cut at 24.46 s) — frames s1_hook_0024.jpg, s2_question_0026.jpg; exact cut is video frames 733 -> 734 (24.43 s -> 24.47 s)

**Problem.** The PCA cloud jumps at the scene cut, although the storyboard asks for the ring from scene 1 to settle continuously into a plane. Measured at 1920x1080, the cloud extent goes from 674 x 548 px (frame 733) to 737 x 601 px (frame 734), about 9.5% larger, and its centre drops 38 px (y 505 -> 543). Cause: hook_view() in video/scenes/rings.py still uses the older B25 end pose (81 px per PC unit, centred on STAGE_3D). The current Blender shot ends at size 74 with focus stage.at(0, 38) (video/blender/shots.py, _hook).

**Fix.** In video/scenes/rings.py hook_view(), change `scale = mix(81., ...)` to `mix(74., ...)`, and start the pan from `origin - np.array([0., 38.])` instead of `origin`. Then confirm frames 733 and 734 have the same cloud bounding box. No Blender re-render is needed.

**Verifier.** Confirmed on full-resolution frames 733/734 of video/out/tgml_final_narrated.mp4: cloud bbox goes 735x635 -> 804x697 px (ratio 1.094 = 81/74) and its centre drops 37 px (y 485.5 -> 522.5); the Blender end pose is size 74 with focus stage.at(0, 38) while hook_view() in video/scenes/rings.py still uses 81 and the STAGE_3D centre. The fix is correct (scale 74, origin - [0, 38] at u=0); also update tests/test_video_pipeline.py line 695, which pins `81**2`, to `74**2`.
### G2 [polish] s2_question — frames s2_question_0026.jpg, s2_question_0028.jpg (worst at 29.0 s, just before the cards appear)

**Problem.** For the whole first caption (25.2 to 29.0 s) the stage holds only the unlabelled PCA cloud left of centre; the right 45% of the frame is empty. From about 27.2 to 29.0 s the cloud shrinks to a blob about 260 px wide in an otherwise blank frame, which looks unfinished. The three cards pop in only at 29.04 s, after 'There are three ways it can match' has already been spoken.

**Fix.** In video/scenes/s2_question.py draw(), fade the three dark card backgrounds in earlier, e.g. use `f.cue(0, .46, .60)` for the PANEL rect alpha. That is when the second sentence starts and the cloud begins to settle, so it visibly lands in card 1 while three empty cards match 'three ways'. Keep the accent outline, titles and content on their current cues (outline at .88, content at each level's caption) so unlit cards stay dark with no ghost content.

**Verifier.** Real but overstated: the cloud is large and passes through frame centre at about 27.4 s; the small-blob-on-blank-frame state lasts only about 28.2-29.04 s, and the cards fade in at 29.04-29.56 s (cards = f.cue(0, .88, 1.) in video/scenes/s2_question.py), i.e. at the end of 'three ways it can match'. The fix is consistent with the script (unlit panels stay dark): add a separate early cue for the PANEL rect only, e.g. f.cue(0, .46, .60), and keep the accent outline and content on their current cues; the cloud is drawn after the cards so it stays on top.
### G3 [should-fix] s1_hook — frames s1_hook_0010.jpg, s1_hook_0012.jpg

**Problem.** The label under the unit disc reads 'height = spikes per 200 ms', but the pillars are drawn on a square-root scale: video/blender/shots.py has `levels = np.sqrt(data["clip_counts"])` and crown height proportional to level, and video/blender/README.md says the same. The label misstates the data encoding; a pillar twice as tall has four times the spikes.

**Fix.** In video/blender/labels.py (line 106) change the text to 'height = √(spikes per 200 ms)'. If the label font lacks the √ glyph, use 'taller = more spikes per 200 ms'. Both are shorter than the line above, so the stage-bounds check still passes. Re-run only the label pass: `.venv-video/bin/python video/blender/render.py --scene s1_hook --labels-only`, then rebuild.

**Verifier.** Confirmed: s1_hook_0010 shows 'height = spikes per 200 ms' while video/blender/shots.py uses levels = np.sqrt(clip_counts) and crown height proportional to level (README says square root too). No viewer can detect it by eye, but it is a wrong statement of the encoding and cheap to fix: HelveticaNeue.ttc has the U+221A glyph, so 'height = √(spikes per 200 ms)' works in video/blender/labels.py line 106, and `render.py --scene s1_hook --labels-only` reuses the raw frames (the raw key does not hash labels.py).
### G4 [polish] s2_question — frames s2_question_0038.jpg, s2_question_0040.jpg, s2_question_0042.jpg, s2_question_0044.jpg, s2_question_0046.jpg

**Problem.** The Metric card's question 'equal turns, equal distances?' is auto-shrunk to 36 px while 'can it be decoded?' and 'one loop, right order?' are 44 px. Its cap height is about 27 px against 34 px at 1080p, so the third card title looks visibly smaller and is the smallest text in the scene.

**Fix.** Either shorten on_screen item 3 in video/script.yaml to 'Metric · equal turns, equal steps?' (matches the wording of scene 6 and fits at about 42 px), or in video/scenes/s2_question.py fit the longest question once and draw all three questions at that common size (optionally widen `width=524` to 540; the card is 558 px wide).

**Verifier.** Confirmed at 41 s: the Metric question has about 28 px ascender height at 1080p against 34 px for the other two (font 36 vs 44), legible but visibly smaller. Corrected fix: 'equal turns, equal steps?' in bold is 527 px wide at 44 px, so shortening on_screen item 3 alone gives 43 px; also widen `width=524` to 540 in video/scenes/s2_question.py to reach 44 px (do not shrink all three to a common 36 px).
### G5 [polish] s2_question — frames s2_question_0040.jpg, s2_question_0042.jpg, s2_question_0044.jpg, s2_question_0046.jpg

**Problem.** The even-versus-uneven comparison is carried only by bead positions. The dial label '30° reference' does not say the beads are evenly spaced or that the beads on the ring are the same twelve head angles. The viewer has to infer this from colour in about 4 s, on a ring only about 260 px wide.

**Fix.** In video/scenes/s2_question.py _metric(), change the dial label to 'even 30° steps'. Optionally raise the bead radius on the code ring from 8 to 10 px so the crowded pairs (120°/150°, 300°/330°) read more clearly.

**Verifier.** Minor: the must_show item is met (twelve beads uneven on the ring, even on the dial, same colours), and only the label '30° reference' is terse. Change it to 'even 30° steps' in _metric(); skip the bead radius increase, since the crowded pairs already touch at 8 px and would merge at 10 px.
### G6 [polish] s1_hook — frames s1_hook_0004.jpg, s1_hook_0006.jpg, s1_hook_0008.jpg

**Problem.** From 2.5 to 8.3 s the right text column shows only the author line, so about a quarter of the frame (x 1040-1920, y 380-940 at 1080p) is empty next to the arena disc. Meanwhile the narration already says 'neurons in its thalamus'.

**Fix.** In video/scenes/s1_hook.py draw(), key on_screen item 1 ('31 anterodorsal thalamic units · 200 ms windows') to caption 0 instead of caption 1, e.g. `a = f.cue(0, .45, .63)` for i == 1. It then appears with the word 'thalamus' and fills the column. No Blender re-render is needed.

**Verifier.** The frames s1_hook_0004 to 0008 do show only the author line in the right column, but this reads as a title composition next to a large dial, not as an unfinished frame. The proposed cue would show '31 anterodorsal thalamic units' about 3.5 s before the pillars appear and before 'thirty-one' is spoken (8.3 s), which weakens the current exact sync; leave as is, or at most use a late cue such as f.cue(0, .75, .93) for i == 1.

## Part s3-s4 — score 8

Scenes s3_approach and s4_codes (0:48 to 1:55) have no must-fix problem; the one item that clearly hurts quality is that the s4 training animation looks frozen for about 11 of its 17 s. I read sheet_04 to sheet_09 in order (frames at 48 to 118 s) against timing.csv and the scene code.

must_show, s3_approach (all three met):
- **fig1_schematic readable for at least 20 s:** met. The network half is on screen 48.0 to 73.6 s and the ladder half 73.6 to 98.3 s, and all of its text is legible in the 960x540 frames.
- **Highlight following the narration:** met. Every sampled frame shows the box that the active caption names, including the four ladder sub-captions and G_M / G_O during the last caption.
- **Decision-rule graphic with the 5 degree margin during the last caption:** met. The panel is labelled "schematic" and shows closed, unresolved and open intervals; "open" fades in as "above five degrees" is spoken.

must_show, s4_codes (all four met, the first only weakly):
- **Points moving through training:** met in form, but almost all visible motion is in the first 2 s (finding 1).
- **Step counter:** met; it reads "training step N / 650" and reaches 650 / 650 by 114 s, for a 2 s hold.
- **AE fold marked and labelled as its caption starts:** met; absent at 104 s, present at 106 s (caption starts 104.9 s), and the ring stays on the crossing to the end.
- **GRAE open ring marked and labelled as its caption starts:** met; absent at 108 s, present at 110 s (caption starts 109.8 s), with no point inside the disc.

Numbers and colours checked:
- The step total 650 and the 5 degree margin match the macros `steps` and `margin`.
- The schematic's values (loss weights, 31-64-32-2, t = 20, 6 knots, k <= 10, 720 windows) match `configs/frozen.yaml`.
- The final AE and GRAE codes on screen are identical to the archived fold 0, seed 0 codes in `results/full/h2_predictions.npz`.
- Point colours and the legend wheel use the same map and orientation.
- No text overlaps, is cut off, or touches the heading or caption band in any sampled frame.

What works well: the s3 highlight choreography is precise and calm, and the decision-rule graphic makes the 5 degree rule clear at a glance with honest "schematic" labelling. The s4 layout is clean, with a large four-mark wheel and callouts that land on the right features at the right cue.
### G7 [should-fix] s4_codes — frames s4_codes_0140.jpg, s4_codes_0144.jpg, s4_codes_0146.jpg, s4_codes_0148.jpg, s4_codes_0150.jpg, s4_codes_0152.jpg, s4_codes_0154.jpg

**Problem.** The training animation is over before the narration describes it. At 100 s (step 25, 1.7 s into the scene) both codes are already loops, and from 104 s on the shapes are almost static while only the counter and bar advance. Computed from video/cache/data.npz with the scene's time law: median point displacement is about 225 px (1080p) in the first second, most of it before caption 0 starts at 0.7 s, and under 10 px per second from 104.3 s to the end. The GRAE code unfolds over steps 20 to 150, which is finished by 104.4 s, but the caption 'the code opens into one ordered ring' runs 109.8 to 113.5 s over a frozen picture. The shared initial blob (step 0, identical in both panels) is visible for a fraction of a second.

**Fix.** In video/scenes/s4_codes.py draw(), replace `step = times[-1] * (.24 * elapsed + .76 * elapsed ** 1.9)` with a piecewise map anchored to the cues. Hold step 0 until f.at(0); run steps 0 to 40 across caption 0, 40 to 120 across caption 1, and 120 to 650 across caption 2, ending at f.at(2, 1) so the 2 s hold stays. Then re-check two things at the earlier steps: that the AE ring from _mark still sits on the crossing for steps 40 to 120, and that the fixed GRAE disc is empty from step 120 (one or two points fall inside it around steps 200 to 300).

**Verifier.** Confirmed by recomputing from video/cache/data.npz with the scene's time law: step 20 is reached at 99.7 s, step 150 at 104.4 s, and median on-screen motion is 225 px in the first second but under 10 px/s from 104.3 s on, so captions 1 and 2 play over a near-static picture. Fix is sound but with one clock it cannot make GRAE 'open' during caption 2 (its hole is clear by step 40 to 60, before the AE fold forms at 60 to 100); use 0 to 60 / 60 to 150 / 150 to 650 so the AE mark starts on a formed crossing, and re-place the fixed GRAE disc, which has 1 to 4 points within 5 px of it at steps 200 to 380.
### G8 [polish] s4_codes — frames s4_codes_0140.jpg, s4_codes_0142.jpg, s4_codes_0154.jpg

**Problem.** Each panel is re-fitted to its own extent on every frame (_locations), and nothing on screen says so. The AE view scale falls from about 1518 to 27 px per code unit, and the GRAE scale falls to about 95 and then rises to 169. Growth and shrinkage of the codes are therefore invisible, and the two panels differ about sixfold in scale at the end. The panels also have no axis name. The claims on screen are about shape, so this is not wrong, but it is undisclosed.

**Fix.** In video/script.yaml, extend the last s4 on_screen item to '... which neither model sees · each panel rescaled to fit'. Optionally add a small dim 'code z (2-D)' label in a panel corner in s4_codes.py.

**Verifier.** Scale figures confirmed (both panels start at about 1518 px/unit; AE ends at 27, GRAE dips to about 99 and ends at 169), but no viewer will notice and the on-screen claims are about shape only. The proposed text does not fit: item 5 already fills about 1680 of its 1740 px at size 38, so shorten it instead, e.g. 'Fold 0, first seed · held-out windows · colour = head direction (unseen by the models) · panels auto-scaled'.
### G9 [polish] s3_approach — frames s3_approach_0134.jpg, s3_approach_0136.jpg, s3_approach_0138.jpg

**Problem.** The decision-rule axis shows only '0°', '5° margin' and '10°', with no name for the quantity. The narration says a gap is 'real' when its interval lies above five degrees, while the screen calls that case 'open'; the word 'open' for a gap is never spoken in this scene.

**Fix.** In _decision() in video/scenes/s3_approach.py, add a dim axis title such as 'gap in error (°)' next to the axis (it fits right of the '10°' tick or under the row labels), and change the third row label from 'open' to 'open = real gap'. If on-screen text must come from the script, change the s3 on_screen rule in video/script.yaml to '... open (a real gap) if above ...'.

**Verifier.** s3_approach_0136 shows the axis with unit ticks but no quantity name, and 'open' on screen against 'real' in the narration; the rule text beside it makes both understandable. Row label 'open = real gap' would not fit (right-aligned at x=1001, about 290 px wide, it crosses the divider at x=770 into the rule text), so only add a dim axis title such as 'gap (°)' in the free top-right corner of the panel and leave the labels.
### G10 [polish] s3_approach — frames s3_approach_0112.jpg, s3_approach_0114.jpg

**Problem.** At 73.6 s the card hard-cuts from the network half of the schematic to the ladder half, and the card changes height in one frame. The whole figure is never seen, so nothing shows that the ladder reads the 'Code z' box.

**Fix.** In draw() in video/scenes/s3_approach.py, replace the boolean `ladder` switch with a pan of about 0.5 s. Interpolate `top` and `bottom` from (0, 545) to (551, 1000) with ease() around f.at(5), so the figure scrolls up inside the card, and fade the highlights and the on_screen line during the pan.

**Verifier.** The code confirms a one-frame switch at f.at(5) between source rows 0 to 545 and 551 to 1000, and the full figure is never shown; but it lands on a caption boundary, and the card title 'Readouts of the frozen code' plus the caption already make the link. The 0.5 s pan is a safe optional improvement, not a defect.
### G11 [polish] s4_codes — frames s4_codes_0140.jpg to s4_codes_0154.jpg, and the following s5 frames in sheet_09

**Problem.** The section tabs go Approach, then Results (s4), then back to Challenges (s5), then Results again. The highlighted tab jumps right and back left while the progress line keeps advancing, which reads like a navigation glitch.

**Fix.** In video/script.yaml set `section: approach` for s4_codes, since the scene shows what the two label-free arms learn before any scoring, so the tabs advance monotonically. Otherwise accept the jump knowingly.

**Verifier.** Confirmed in video/script.yaml (approach, results, challenges, results) and in sheets 08 and 09: the lit tab jumps to Results and back to Challenges. `section` is used only for the tab highlight (video/overlay.py line 331), so setting s4_codes to `approach` is safe, at the cost of filing the main training animation under Approach.
### G12 [polish] s4_codes — frames s4_codes_0150.jpg, s4_codes_0152.jpg, s4_codes_0154.jpg

**Problem.** The GRAE leader line runs from the panel title straight across the densest yellow-green part of the ring before it reaches the marker disc in the centre. With its dark keyline it cuts a visible stripe through the data, and at first glance it seems to point at that cluster.

**Fix.** In _mark() in video/scenes/s4_codes.py, for panel 1 either drop the leader (the title is already inside the same panel, and the disc alone marks the open centre) or draw it without the 10 px dark keyline at about 60 % opacity.

**Verifier.** s4_codes_0150 to 0154 show the leader crossing the yellow-green cluster on its way to the centre disc; it still clearly ends at the disc, so it is cosmetic. Dropping the panel-1 leader is fine and keeps must_show satisfied, because the disc is the mark and the panel title is the label.
### G13 [polish] s3_approach — frames s3_approach_0114.jpg to s3_approach_0126.jpg, s3_approach_0110.jpg

**Problem.** The secondary text of the schematic is the smallest text in the scene, with a cap height of about 12 to 13 px in the 960x540 frame. This covers 'Evaluated on the held-out block', 'Within GRAE', 'Affine ridge is a side reference...', 'sqrt, centered' and '31-64-32-2', and the first three are mid-grey on cream. It is legible at 1080p but marginal in a small player. The card is width-limited, so zoom cannot be raised.

**Fix.** Optional: have report/make_figures.py write a video-only variant of the schematic (for example figures/fig1_schematic_video.png) with the secondary font about 25 % larger and darker grey, and load that in _schematic(). Otherwise accept as is.

**Verifier.** Measured in s3_approach_0114: 'Evaluated on the held-out block' and 'Within GRAE' are 13 px high in the 960x540 frame, just under the 14 px guide, yet legible. Accept as is: the fix means changing report/make_figures.py for a video-only variant, which is not worth the risk for secondary labels.

## Part s5-s6 — score 8

Scope: s5_challenges and s6_main (1:55 to 3:20), sheets 09 to 16 read in order, plus single frames from /Users/qianxiuqi/Desktop/TGML_Final/video/out/review/ and the scene code (video/scenes/s5_challenges.py, video/scenes/s6_main.py, video/blender/labels.py). I found no must-fix problem: nothing is wrong, unreadable, cut off, or colliding with the heading or caption band. The eight findings are three should-fix items about pacing and five polish items.

What works well: every number on screen matches its macro in results/full/numbers.tex, the five fold dots sit at the h2_gaps.json values (3.35, 4.16, 7.21, 7.45, 10.34) with exactly two amber dots left of the 5° line, and the pilot value 41.9° matches docs/proposal.md. The s6 gap rows arrive when they are spoken, the straightened ring's colours agree with the legend wheel (amber at 3 o'clock, rose at 12), and the beads, ticks and gold arcs make "right topology, wrong metric" visible without the narration.

must_show, s5_challenges:
- Three challenges, each with a large animation: met (ladder with the trained-angle head struck out and three gaps; fold timeline with resampling; persistence bars).
- Session timeline with five blocks and guards: met (Fold 0 to 4, 20 s guards in amber, role legend, "Wake time (s)" axis).
- Four failed items, each with its number: met (17.6°; γ = 0.063 [0.055, 0.071]; 7.4° with folds 1.4–13.4°; 59.5° against pilot 41.9°).

must_show, s6_main:
- Code ring with uneven 30° beads, labelled: met (2:50 to 2:56).
- Morph to circle by arc length with error arcs, labelled: met (2:52 to 3:04).
- Three gap bars with intervals and the 5° margin, each appearing as spoken: met (information at 2:38, ordering at 2:46, metric at 2:56 with its interval by 2:58).
- Five fold dots: met (3:00 to 3:04, with "Folds: 3.4° to 10.3°").
- Recorded and simulated rings labelled at the end: met, but only for about the last 3 s (finding 2).

Animation timings in the findings come from the cue fractions in the code and video/out/timing.csv, because frames are sampled only every 2 s.
### G14 [should-fix] s5_challenges — frames s5_challenges_0224.jpg, s5_challenges_0226.jpg, s5_challenges_0228.jpg, s5_challenges_0230.jpg, s5_challenges_0232.jpg

**Problem.** The failed-prediction rows are in motion for most of the time they should be read. Row 1 sits at a different height in each of five consecutive samples (y about 430, 340, 306, 262, 243 in the 540 px frame). Each new row pushes the others up over 1.3 to 1.4 s, and row 4 does so over 3.3 s (cue .53 to .81, 147.9 to 151.2 s). Rows of about 13 words slide for roughly 7.4 of the 8.8 s between 142.4 and 151.2 s. Row 4 is still half transparent at 2:30 while its sentence is being spoken, and reaches full opacity only as "pilot" ends.

**Fix.** In _failures (video/scenes/s5_challenges.py), make each reveal a short hop so rows stand still in between. Replace the cue windows ((.06,.18), (.19,.30), (.31,.43), (.53,.81)) with ((.08,.13), (.19,.24), (.30,.35), (.46,.51)). Each hop then lasts about 0.6 s, and row 4 is complete at about 147.7 s, when "and the label-free circular coordinate" starts (about 147.2 s).

**Verifier.** Confirmed: row 1 sits at y 430/340/306/262/243 in frames 0224-0232, and row 4 is about 46 % opaque at 150.0 s although its clause starts at 147.55 s (measured from the wav pauses). Corrected windows aligned to the measured audio: ((.09,.14), (.25,.30), (.34,.39), (.48,.53)); the reviewer's row 2 window (.19,.24) would show 'Sampling density' while 'rare directions' (143.4-144.7 s) is still being spoken.
### G15 [should-fix] s6_main — frames s6_main_0316.jpg, s6_main_0318.jpg, s6_main_0320.jpg

**Problem.** Too much arrives in the last 3 to 4 s of the scene. The Q line (three lines, about 20 words and numbers) fades in with caption 6 (cue(6, 0, .2)), is fully visible from about 196.8 s, and the scene ends at 200.5 s. In the same seconds the camera pulls back to the two rings, and the second "Recorded cells" label appears only at about 197.3 s. The line that quantifies "almost a perfect circle" (Q 0.85 → 0.98) is absent while that sentence is spoken (191.9 to 194.4 s).

**Fix.** In _gaps (video/scenes/s6_main.py), change the Q line alpha from f.cue(6, 0., .2) to f.cue(5, .76, .86). It then enters with the sub-caption "The ring becomes almost a perfect circle" and holds about 8 s; it is still the last item to appear. In video/blender/labels.py, start the closing "Recorded cells" label at pair + .10 * (scene.local(6)[1] - pair) instead of .34 (labels-only pass, no re-render).

**Verifier.** The Q-line half is real: three lines at 34 px are fully visible only from 196.75 s to 200.48 s, and f.cue(5, .76, .86) (192.2-193.1 s) puts 0.85 -> 0.98 (matches curvQPois/curvQSurr) under 'almost a perfect circle' while keeping it last. Drop the labels.py half: the recorded ring only starts to dissolve in at .334 of caption 6 (shots.py amount = ease(comparison, .67, 1)) and the 'grae' anchor does not exist before that, so a .10 start would just pop the label in without a fade at the same moment; keep .34.
### G16 [polish] s5_challenges — frames s5_challenges_0204.jpg, s5_challenges_0214.jpg, s5_challenges_0220.jpg

**Problem.** Each large card finishes its animation in the last second before it is replaced, so the finished state is barely seen. Card 3: the filtered bar reaches 7.81 at 140.6 s and the card is replaced at 141.7 s. At 2:20 the bar is still growing without its "7.81" label, and no sampled frame shows the finished chart at full size. Card 2: the resampled row completes at 134.2 s and the card changes at 134.6 s (0.4 s). Card 1: the third gap ("Metric gap") completes at 124.3 s and the card changes at 125.9 s (1.6 s).

**Fix.** In video/scenes/s5_challenges.py:
- _ratios: null bars f.cue(3, 0., .20); observed bars f.cue(3, .30 - .15*i, .65 - .25*i). The filtered bar is then done at about 139.0 s and holds 2.7 s.
- _blocks: fold sweep f.progress(f.at(2), f.at(2, .50)); resample u = f.cue(2, .52 + .05*j, .63 + .05*j), with the "Resample" label at f.cue(2, .50, .56) and source_y at f.cue(2, .42, .52). The row is then complete at .88, about 1.4 s before the change.
- _ladder: grey = f.cue(1, .24, .38); gaps a = f.cue(1, .34 + .11*i, .48 + .11*i). All three are then complete at .70, about 2.7 s before the change.

**Verifier.** Timings confirmed (card 3 done at 140.63 s vs change at 141.70 s; card 2 at 134.19 vs 134.59; card 1 at 124.29 vs 125.89), but 7.81 is in the card heading the whole time and stays in the strip afterwards, and card 1's 1.6 s is fine. Apply only the _ratios change; the proposed _blocks and _ladder windows start the resample and gap highlights 1-1.5 s before 'and bootstrap' (131.68 s) and 'so the deciding comparisons' (121.52 s). If card 2 is touched, use u = f.cue(2, .60 + .04*j, .70 + .04*j) and leave the fold sweep alone.
### G17 [polish] s6_main — frames s6_main_0302.jpg, s6_main_0308.jpg, s6_main_0318.jpg

**Problem.** "Folds: 3.4° to 10.3°" is set at 43 px in dim grey, larger than the bold 35 px gap rows. It sits only about 8 to 10 px (at 1080p) above the green "Simulated cells, even tuning:" line. From 3:06 on it reads as the title of the simulated row, and the column looks cramped there.

**Fix.** In _gaps: f.item(4, x, 646, 36, TEXT_DIM, a=f.cue(4)) (size 43 → 36, y 654 → 646). This leaves about 18 px above the green label and keeps clear of the fold dots, whose lowest edge is y = 627. The other rows stay where they are, since the Q line already ends at y ≈ 907 of the 910 limit.

**Verifier.** Confirmed in s6_main_0308: the 43 px dim 'Folds' line is larger than the 35 px bold rows and sits about 10 px above the green label. Use size 36 at y 650 rather than 646: at 646 the cap top (about y 632) is only 5 px below the lower fold dots (bottom edge 627); 650 leaves about 9 px above and 16 px below.
### G18 [polish] s6_main — frames s6_main_0314.jpg, s6_main_0316.jpg

**Problem.** On the simulated ring the callout "arc = error of the rigid readout" appears for under 2 s (about 193.9 to 196.0 s, including fades), and its leader points at a place where no gold arc is visible, because the offsets are near zero. The viewer looks for something that is not there.

**Fix.** In video/blender/labels.py, skip the key + "_arc" callout for the "surrogate_grae" entry (for example, add it only when key == "grae"). Then rerun the labels-only pass for s6_main. The absent arcs beside "true 30° ticks" already make the point.

**Verifier.** Confirmed: the surrogate callout exists only from 193.87 to 196.05 s, is half faded at 0314 and its leader ends where no gold arc is visible (arcs are tiny at 0316). The fix (add the '_arc' callout only for key == 'grae', labels-only pass) is correct and the script's label list is still satisfied on the recorded ring.
### G19 [polish] s6_main — frames s6_main_0258.jpg, s6_main_0300.jpg, s6_main_0302.jpg, s6_main_0304.jpg

**Problem.** From about 2:56 to 3:05, when the metric gap and the fold dots are shown, nothing names the ring. "beads: every 30° of head angle" ends at 176.2 s and "Recorded cells" returns only at 185.1 s. The lower 15 % of the stage is empty in these frames.

**Fix.** In video/blender/labels.py, start the existing bright "Recorded cells" label (anchor "grae", offset (0, 360)) at beads + .80 * (hold - beads) instead of at swap, so it follows the bead label directly and stays until the dissolve (labels-only pass).

**Verifier.** Confirmed: 0258-0304 show no ring name between the bead label (ends 176.24 s) and 'Recorded cells' (185.1 s), though the three callouts are present and the name was on screen until 168.4 s. The fix is safe: the camera framing is static over this span, the bead label at offset 388 fitted the same spot, and a start at 176.44 s does not overlap its fade-out.
### G20 [polish] s5_challenges — frames s5_challenges_0230.jpg, s5_challenges_0232.jpg, s5_challenges_0234.jpg

**Problem.** Under the heading "Predictions that failed" there are four rows with the same red ✗, while the narration says three predictions failed and the circular coordinate did worse than the pilot. The amber text colour is the only hint that row 4 is a pilot discrepancy and not a fourth failed prediction.

**Fix.** In video/script.yaml, change the last on_screen item of s5 to "Pilot discrepancy · circular coordinate, rigid readout: {dreiRigid}° (pilot 41.9°)". In _failures, draw the row-4 glyph as "≠" in ACCENT instead of "✗" in BAD. The longer line is about 1,480 px at 39 px bold and fits the 1,716 px row.

**Verifier.** Real but minor: four red crosses under 'Predictions that failed' against narration that says three failed plus a pilot discrepancy; the code comment already calls row 4 a separate outcome. The fix works (the longer item fits inside the 1840 px panel), but the scene's 'visual' text in script.yaml ('four failed items ... red-crossed rows') must be reworded in the same edit, and '≠' is not in the symbol-fallback set of _runs, so the implementer must confirm that the bold face has the glyph.
### G21 [polish] s5_challenges — frames s5_challenges_0206.jpg, s5_challenges_0208.jpg, s5_challenges_0214.jpg

**Problem.** The timeline tick labels are the raw fold boundaries with one decimal (0.0, 391.8, 783.6, 1175.4, 1567.2, 1959.0). They look like arbitrary numbers and add clutter under a diagram whose message is "five equal contiguous blocks".

**Fix.** In _blocks, format the ticks as f"{t:.0f}" (0, 392, 784, 1175, 1567, 1959). The axis label "Wake time (s)" stays as it is.

**Verifier.** The labels 0.0, 391.8, 783.6, 1175.4, 1567.2, 1959.0 are legible and correct (frames 0206, 0214); the decimals are only mild clutter. f"{t:.0f}" is harmless and optional; lowest priority.

## Part s7-s9 — score 8

Scenes s7_labels, s8_decoy and s9_outlook (3:20 to 4:49, sheets 16 to 24) have no must-fix problems: I found 3 should-fix and 6 polish items. Every on-screen number matches its macro in results/full/numbers.tex and the JSON sources (h3_budget.json, h4_titration.json).

What works well: the charts carry units, 95% CI marks and the labelled 5° margin, and the paired benefit interval [4.6, 7.4] visibly straddles the margin. The dose-response line never runs ahead of its points, the 12 of 20 pink dots agree with the 60% claim, and the legend wheel, the outlook dial and the 3-D ring all use the same head-direction colours in the same orientation.

must_show, s7_labels (all met):
- Animated label-budget curves with units: met.
- 12-label gap bracketed: met (5.9° bracket).
- Benefit interval against the 5° margin: met.

must_show, s8_decoy (all met, one timing flaw):
- Torus schematic with each label tied to its circle: met (two coloured leaders, 'schematic' tag).
- Scatter of 20 fits crossing the diagonal with dose: met.
- Code panels large and morphing with dose: met.
- Dose-response points as spoken, with intervals and value labels, line never ahead: met, except that the unspoken 24-copy point appears 1.2 s early (finding 1).
- Scrambled-decoy point: met (5.7° [5.0, 6.4]).

must_show, s9_outlook (all met):
- Three take-aways: met.
- Two labelled next-step vignettes: met, and both fade before the end card.
- Clean end card with repository address: met, held 3.5 s, though the layout is lopsided (finding 7).

No text is cut off or under the size limit, and nothing collides with the heading or the caption band.
### G22 [should-fix] s8_decoy — frames s8_decoy_0408.jpg (compare s8_decoy_0406.jpg, s8_decoy_0410.jpg)

**Problem.** The caption on screen is 'With sixteen copies, seven degrees.' but the newest and most prominent point is already the unspoken 24-copy point with its label 19.2°. It appears at fraction .55 of cue 3 (246.93 s), 1.2 s before that sub-caption ends at 248.13 s, so the viewer hears 'seven degrees' while a 19.2° label pops up.

**Fix.** In video/scenes/s8_decoy.py, _chart, change `times = ((3, 0.), (3, .42), (3, .55), (3, .70), ...)` to `((3, 0.), (3, .42), (3, .64), (3, .70), ...)`. The 24-copy point and its segment then appear at about 247.8 s, in the pause after 'seven degrees', and the 31-copy point follows at 248.36 s on 'thirty-one copies'.

**Verifier.** Confirmed in s8_decoy_0408.jpg: the 19.2° label is up under the caption 'With sixteen copies, seven degrees.'; in s8_decoy_03.wav 'seven degrees' is spoken at fractions .547 to .657, so the 24-copy point (at .55) pops exactly as that phrase starts. Corrected fix: the silence is only .657 to .680, so use (3, .66) for the 24-copy point instead of .64 (optionally move the 31-copy point from .70 to .74 so the two do not pop 0.4 s apart).
### G23 [polish] s9_outlook — frames s9_outlook_0422.jpg to s9_outlook_0434.jpg

**Problem.** For the first 14 s the stage shows two unlabelled objects, the heart-shaped ring and a compass dial, while the caption speaks of 'the right ring but not the right ruler'. The 2-D fallback in video/scenes/s9_outlook.py labels them 'GRAE' and 'Reference circle', but that code sits behind `if not f.blender`, and video/blender/labels.py only adds the two vignette labels. A grader has to guess that the dial is the true head-direction circle.

**Fix.** Add two in-scene labels in the s9 branch of video/blender/labels.py (or draw them in the Blender path of s9_outlook.py): 'learned ring (GRAE)' under the ring and 'head-direction circle (the ruler)' under the dial, at about 38 px in TEXT_DIM, visible from scene start and faded out at the start of cue 2 when the ring lifts. Claude adds both strings to the s9 `visual` text in video/script.yaml.

**Verifier.** Confirmed in s9_outlook_0422 to 0434: ring and dial carry no label for the first 14 s, but both were labelled earlier (s6 'Recorded cells · GRAE code', s1 'Tracked head angle') and the dial matches the legend wheel, so this is a cheap improvement, not a quality defect. Fix is feasible without a Blender re-render (anchors 'grae' and 'ruler' exist in video/blender/labels.py; end both labels at starts[2]), but the implementer must also update tests/test_video_blender.py, which asserts no labels at s9 second 12.
### G24 [should-fix] s7_labels — frames s7_labels_0336.jpg, s7_labels_0338.jpg

**Problem.** The supervised and hybrid curves reach 720 labels only at fraction .95 of cue 2 (218.56 s), and the scene cuts at 219.63 s. The finished chart, which carries the claim 'from forty-eight labels on, they agree within the margin', is on screen for about 1.1 s and appears in no review frame; at 3:38 the curves still stop short of the 720 tick.

**Fix.** In video/scenes/s7_labels.py, draw(), change `stop = mix(stop, right, f.cue(2, .05, .95))` to `f.cue(2, .05, .50)`. The curves then finish by about 217.0 s and the complete chart holds for about 2.6 s. Alternatively Claude adds `pauses: {2: 1.0}` to s7 in video/script.yaml; the total stays under 295 s.

**Verifier.** Confirmed: s7_labels_0338.jpg still shows both curves stopping short of the 720 tick, and the code completes them at 218.56 s, 1.07 s before the cut at 219.63 s. Prefer the code fix f.cue(2, .05, .50) over the pause: the wav has its mid-sentence silence at .46 to .52, so the curves finish right before 'they agree within the margin' and no timeline shifts.
### G25 [polish] s8_decoy — frames s8_decoy_0346.jpg, s8_decoy_0348.jpg

**Problem.** The dose-response chart for 'Untuned cells change nothing' is on stage for only 2.3 s (225.9 to 228.3 s), between the torus and the scatter. In that time the viewer must read a new title, two axes, the margin line and a marker that is about 12 px in the 960x540 frame and looks like a small '≡' because its interval caps overlap the square.

**Fix.** Claude changes the s8 pauses in video/script.yaml to `pauses: {1: 1.2, 2: 1.5}`; the chart already stays up until cue 2 starts, so it would hold about 3.5 s, and the total of about 289.9 s stays under 295 s. In _chart, also draw the untuned marker larger (half-width 18 instead of 12) with a single expanding ACCENT ring during f.cue(1, 0, .5).

**Verifier.** Confirmed in s8_decoy_0346/0348: the chart is up for 2.34 s and the 24 px untuned square is covered by its own interval caps, but the label '18 untuned cells: 0.3°' is large and the same chart returns later for 19 s with the point still shown. The pause {1: 1.2, 2: 1.5} is valid (total about 289.9 s, under 295 s); the larger marker alone would also suffice, the ACCENT ring is optional.
### G26 [polish] s8_decoy — frames s8_decoy_0350.jpg to s8_decoy_0400.jpg

**Problem.** The code-panel titles read '· left: coloured by tracked head angle' and '· right: by the decoy's angle (60 s delay)'. The leading '·' and the words 'left:' and 'right:' are leftovers of a one-line on_screen item split across two panels, and the right title lacks 'coloured'. The displayed fit (fold 0, seed 4840) is also not marked among the 20 dots, so 'One fit shown' has no visible link to the scatter.

**Fix.** Claude replaces on_screen item 6 in video/script.yaml with three items: 'One fit shown (ringed in the scatter)', 'Coloured by tracked head angle', 'Coloured by the decoy's angle (60 s delay)'. In _codes, draw each as its own f.item without the '· ' prefix; in _scatter, draw a white ring of radius 12 around the fold 0, seed 4840 dot.

**Verifier.** Confirmed in s8_decoy_0400.jpg: the panel titles read '· left: coloured by tracked head angle' and '· right: by the decoy's angle (60 s delay)'; the '· ' prefix exists only because split_item must reproduce the one-line item verbatim, so splitting it into separate on_screen items is the right fix. Correction: drop the scatter ring and the words '(ringed in the scatter)' unless the display refit is verified to reproduce the archived fold 0, seed 4840 row, because BUILD_REPORT.md says the refits are illustrations only.
- DROPPED (s9_outlook): In the REM vignette only the needle fades. The dial keeps its full head-angle colours and ticks directly above the label 'REM sleep: no head angle', so the picture still shows a complete head-angle ru — verifier: s9_outlook_0440/0442 show the needle (the head angle) gone and an empty dial labelled 'REM sleep: no head angle', which matches both the caption and the storyboard ('the head arrow fading out'); the label does not claim the ruler is gone. Dimming the dial is a matter of taste and needs a Cycles re-r
### G27 [polish] s9_outlook — frames s9_outlook_0444.jpg, s9_outlook_0446.jpg, s9_outlook_0448.jpg

**Problem.** After the dial fades, the middle of the frame (about x 640 to 1290 at 1080p, full stage height) is empty for the last 6 s. The end card is squeezed into the 560 px text column, so the title wraps to two lines and the course name to three. The card reads as a leftover layout, not a closing card.

**Fix.** In video/scenes/s9_outlook.py, end-card branch (`f.t >= f.at(4, 1)`), start the text block at x = 760 with width about 1080: title at 56 px on one line, course on one line, repository address at 40 px in ACCENT. Alternatively move the settled ring toward the stage centre in video/blender/outlook.py (larger `settle` shift in `anchor`).

**Verifier.** Confirmed in s9_outlook_0444 to 0448: about x 620 to 1290 (1080p) is empty for the last 6 s and the card text wraps inside the 560 px column, though the card is clean and the address readable. Corrected fix: the title measures about 970 px at 46 px, so 56 px (about 1180 px) does not fit a 1080 px line; use x = 720, width 1120, title at 50 to 52 px, and the course line on two lines at 40 px (it is about 1330 px wide at 42 px); do not choose the Blender alternative.
### G28 [polish] s8_decoy — frames s8_decoy_0350.jpg, s8_decoy_0352.jpg, s8_decoy_0354.jpg, s8_decoy_0356.jpg

**Problem.** The scatter axes zoom while the dots travel: ticks read 0 to 100, then 20 to 80, then 20 to 60, then 30 to 50, with the tick step changing 20, 10, 5. The measured positions at 16 and 24 copies hold for only 0.46 s and 0.23 s. The viewer cannot tell data motion from camera zoom, and the glide between doses is interpolation that is disclosed only in BUILD_REPORT.md.

**Fix.** In _dose, re-time the travel to `f.cue(2, .04, .19) + f.cue(2, .27, .39) + f.cue(2, .47, .59)` so each measured dose holds about 0.9 s. In _scatter, keep the bounds at [0, 100] for all travel and do a single zoom to [30, 50] in the existing `zoom` phase after arrival at 31 copies.

**Verifier.** Confirmed in s8_decoy_0350 to 0356 (ticks 0-100, 20-80, 20-60, 30-50) and in _dose (holds of 0.46 s and 0.23 s); the re-timing is fine. Corrected fix for the axes: keeping [0, 100] for all travel squeezes the 24 to 31 crossing into about 80 px with 20 overlapping dots, so instead hold [0, 100] through 24 copies, zoom to [20, 60] during the hold at 24 (f.cue(2, .39, .47); data there span 23 to 59), travel to 31 on fixed axes, then keep the existing final zoom to [30, 50].
- DROPPED (s8_decoy): The 'Head angle' colour wheel stays in the heading band during the torus and both chart phases, where nothing is coloured by head angle. The torus uses a rose-like pink for 'one minute ago' and a blue — verifier: The wheel is visible in s8_decoy_0340 to 0348, but both torus circles are labelled directly with leader lines and the stage says 'schematic', so reading the pink against the wheel is speculative. A legend that fades in and out inside one scene would distract more than the constant one, and the fix n

## Part numbers — score 8.5

Numbers and claims, all nine scenes, sheets 00 to 24 plus single frames: I found no numeric mismatch. I checked about 100 on-screen values against `results/full/numbers.tex`, `h2_gaps.json`, `h3_budget.json`, `h4_titration.json`, `configs/frozen.yaml` and `video/cache/data.npz`; the cache hashes equal the current result files and its chart arrays equal the JSONs exactly.

What already works well: every number is expanded from a report macro or archived JSON, and bars, points, whiskers and the five fold dots sit at the right pixel positions against their axes and the 5° line. The video is as cautious as the report where it matters ("open (pooled)" with the fold range and two dots below the margin, "unresolved" for the 12-label benefit, "schematic" on the torus, figure-eight and decision-rule graphic, "post hoc" on the Q line).

Checked and matching:
- **s1:** 31 units, 200 ms, 79.6%.
- **s3:** schematic values 31, 720, 31-64-32-2, t = 20, loss weights (0, 0), (0.1, 0), (0, 1), (0.1, 1), 6 knots, k ≤ 10; the rule text matches the proposal ("closed if below +5°, open if above, unresolved otherwise").
- **s4:** step counter ends at 650 / 650; fold 0, first seed (4840).
- **s5:** fold edges 0.0 to 1959.0 s, guards on the training side only, 7.81 / 1.61 / 1.13 / 1.51, 17.6°, γ = 0.063 [0.055, 0.071], 7.4° at 16 copies (folds 1.4–13.4°), 59.5° against the pilot's 41.9° (probe file: 41.91).
- **s6:** 12.0°, 10.7°, 0.5 [0.3, 0.6] closed, 1.8 [1.3, 2.2] closed, 6.4 [5.5, 7.4] open, folds 3.4 to 10.3 with dots at 4.16, 10.34, 7.45, 7.21, 3.35, simulated 0.26°, Q 0.85 → 0.98.
- **s7:** all 12 curve points and their bands, 20.8° / 20.1°, 16.4° against 22.3°, benefit 5.9 [4.6, 7.4] drawn straddling 5°.
- **s8:** 0.3°, 0.5°, 7.4°, 19.2°, 24.3°, 5.7° [5.0, 6.4] with intervals; scatter ranges at 16, 24 and 31 copies; 12 of 20 dots below the diagonal, which is 60%.
- **s9:** ✓ ✓ ✗ (pooled) agrees with the gap classes and the report's Findings sentence.

Every closed / open / unresolved label follows the decision rule. All `must_show` items that carry numbers are present.

The eight findings are about timing and labelling, not wrong values; none is must-fix. Outside the video itself, `video/out/review` holds stale duplicate frames with names like "s5_challenges_0158 3.jpg" that are worth deleting before the folder is committed.
### G29 [polish] s5_challenges — frames s5_challenges_0218.jpg, s5_challenges_0220.jpg

**Problem.** Persistence card: the green 'Filtered / Observed' bar grows too late. At 2:18, halfway through the caption 'finds one clear loop only after sparse points are filtered away', it is at about 1.0, below its null maximum of 1.61, so the frame shows the opposite of the caption and of the card title (7.81). At 2:20 it is at about 7.1 with no value label. The finished bar with its '7.81' label is on screen at full size for about 1.1 s (from about 140.6 s until the cards shrink at 141.7 s), while the null and unfiltered labels have been up for seconds.

**Fix.** In /Users/qianxiuqi/Desktop/TGML_Final/video/scenes/s5_challenges.py, `_ratios`, replace the observed-bar cue `f.cue(3, .40 - .17 * i, .90 - .26 * i)` with an earlier one, for example `f.cue(3, .18 + .16 * i, .50 + .12 * i)`. The filtered bar then finishes at about 138 s and the unfiltered one at about 138.8 s, so the full comparison (7.81 against 1.61, 1.13 against 1.51) is held for about 3 s before the strip transition.

**Verifier.** Timing confirmed (filtered bar .40-.90 of caption 3, done at 140.6 s, cards shrink at 141.7 s; 0218 shows it at about 0.95), but 0218 is a mid-growth frame, the title carries 7.81/1.61 for the whole card and the long green bar stays in the strip, so the harm is small. The proposed cue is safe; a milder `f.cue(3, .30 - .12 * i, .72 - .22 * i)` ends the filtered bar at about 139.4 s (2.3 s hold) and keeps it growing while 'filtered away' is spoken.
### G30 [polish] s8_decoy — frames s8_decoy_0350.jpg, s8_decoy_0352.jpg, s8_decoy_0354.jpg

**Problem.** Scatter of the 20 GRAE fits: the measured states are barely held. From the cue fractions in `_dose`, the dots rest about 0.58 s at 0 copies, 0.46 s at 16 and 0.23 s at 24. So nearly everything seen between 228.9 s and 235.3 s is interpolated positions at doses that were never run; in 0350 the dots sit at x 11–20, y 72–88. The axes also rescale during travel (0–100, then 15–65, 25–55, 30–50), so apparent motion mixes zoom and data. Nothing on screen says the in-between motion is illustrative; only BUILD_REPORT.md does. The final state at 31 copies and the 60% count are correct and held more than 6 s.

**Fix.** In /Users/qianxiuqi/Desktop/TGML_Final/video/scenes/s8_decoy.py, `_dose`, retime to `motion = f.cue(2, .08, .19) + f.cue(2, .29, .40) + f.cue(2, .50, .61)`. This gives holds of about 0.9 s at 0 copies and 1.15 s each at 16 and 24, with the same end time. In `_scatter`, keep the axis bounds fixed while dots travel and zoom only during the holds, or zoom once after 31. Optionally add a dim note such as 'between doses: interpolated' beside the dose meter (a new on_screen item in script.yaml).

**Verifier.** Hold fractions and the mid-travel axis rescale are as described, but the script itself asks for dots moving through the doses with a filling meter, easing makes the dots near-stationary for about 0.7-1.0 s at each dose (0352 and 0354 sit almost on 16 and 24), and the 31-copy state is held over 6 s. The retime to (.08,.19),(.29,.40),(.50,.61) is fine; for the axes simply set all four `bounds` rows to [0, 100] so the existing `zoom` cue (.62-.93) is the only zoom, and skip the extra note.
### G31 [polish] s8_decoy — frames s8_decoy_0408.jpg

**Problem.** Dose-response chart: the 24-copy point (19.2°) and its line segment appear at about 246.9 s, in the middle of the sub-caption 'With sixteen copies, seven degrees.' (245.7–248.1 s). For more than a second the newest element on the chart is a value the caption does not mention. The 0, 16 and 31 points appear on their spoken cues.

**Fix.** In /Users/qianxiuqi/Desktop/TGML_Final/video/scenes/s8_decoy.py, `_chart`, change the third entry of `times` from `(3, .55)` to about `(3, .64)`. That is roughly 247.8 s, in the pause after 'seven degrees' and just before 'With thirty-one copies' (the sentence boundary is at fraction 0.676).

**Verifier.** Confirmed in 0408: the 19.2 degree point and its segment are up at 246.9 s under 'With sixteen copies, seven degrees.'. Moving it to `(3, .64)` (247.8 s) is correct but leaves only about 0.6 s before the 31-copy point at .70, which is acceptable because the label persists.
### G32 [polish] s7_labels — frames s7_labels_0338.jpg

**Problem.** The supervised and hybrid curves reach 720 labels only at about 218.6 s and the scene cuts at 219.6 s. At 3:38 the lines still stop short of the 720 tick. The evidence for 'From forty-eight labels on, they agree within the margin' (the 180 and 720 points: 12.3° against 11.9°, 11.3° against 11.1°) is complete on screen for about 1 s.

**Fix.** In /Users/qianxiuqi/Desktop/TGML_Final/video/scenes/s7_labels.py, change `stop = mix(stop, right, f.cue(2, .05, .95))` to `f.cue(2, .05, .60)`, so the curves finish at about 217.4 s. Alternatively add `tail_s: 1.0` to s7_labels in /Users/qianxiuqi/Desktop/TGML_Final/video/script.yaml; the total becomes about 289.7 s, under the 295 s limit.

**Verifier.** Confirmed in 0338: curves end short of 720, whose markers appear at about 218.2 s, 1.4 s before the cut. Use `f.cue(2, .05, .60)`; the alternative is wrong as written, because TAIL_S is already 0.9 s in video/timing.py, so `tail_s: 1.0` adds 0.1 s (it would need `tail_s: 1.9`).
### G33 [polish] s8_decoy — frames s8_decoy_0416.jpg, s8_decoy_0418.jpg, s8_decoy_0420.jpg

**Problem.** A grey bracket joins the 31-copy decoy point (24.3°) and the scrambled point (5.7°) but carries no number or label. This is the registered contrast C4, which the report gives as 18.6° [16.9, 20.1], and it is what the caption 'Structure, far more than variance' rests on.

**Fix.** Add an on_screen item to s8_decoy in script.yaml, for example 'Decoy ring − scrambled: {Cfour}° [{CfourLo}, {CfourHi}]'. In `_chart`, draw it right-aligned just left of the bracket at mid-height (around the 12° level, ending near x = 1740 at 1080p; that area is empty), fading in with the bracket (`f.cue(4, .28, .77)`).

**Verifier.** Confirmed in 0416-0420; macros Cfour 18.6, CfourLo 16.9, CfourHi 20.1 exist. The proposed one-line label (about 630 px ending at x 1740, y 543) would cross the 16-to-24 segment near x 1315 and touch the 7.4 degree label: use 'Decoy − scrambled: {Cfour}° [{CfourLo}, {CfourHi}]' broken after 'scrambled:', right-aligned at x 1738, lines at about y 505 and 547, 34-36 px.
- DROPPED (s9_outlook): The take-away 'A structured competitor makes labels necessary' is slightly stronger than the report. Its Findings sentence says a structured competing signal 'raises their benefit far more than equal  — verifier: The report's abstract ends 'a competing ring makes them necessary', and the scene heading and frozen narration both say 'labels become necessary', so the take-away is not stronger than the report. The replacement (78 characters) also needs three lines at 38 px in the 550 px column, not two.
### G34 [polish] s6_main — frames s6_main_0252.jpg, s6_main_0258.jpg, s6_main_0300.jpg

**Problem.** The 3-D ring, beads and error arcs come from one fit (figure fold 0, seed 4840), but the in-scene label says only 'Recorded cells · GRAE code'. Fold 0 is one of the two folds whose metric gap is below the margin (4.2°), while the column beside it reports the pooled 6.4°. Scene 4 states its single fit explicitly; scene 6 does not, so the arcs can be read as the pooled result.

**Fix.** Add a dim 2-D overlay note in the left stage, for example 'ring shown: one fit (fold 0, first seed)', as a new s6_main on_screen item in script.yaml, drawn by /Users/qianxiuqi/Desktop/TGML_Final/video/scenes/s6_main.py under the Blender label. No Blender re-render is needed.

**Verifier.** Facts check out (figure fold 0, G_M by fold 4.16 degrees, no one-fit note in scene 6), but no viewer can tell and the column is labelled pooled, so this is optional. The 'Recorded cells · GRAE code' label is gone by 168 s, before the arcs appear, so draw the overlay note on its own, centred near x 660, y 912, 34 px, from cue 0 until the swap in cue 5.
- DROPPED (s6_main): The gap bars have a hidden scale: the track runs from 0° to 11° (`ceil` of the largest fold value), but only the 5° tick is marked. The five fold dots, the only place the per-fold values are shown, ca — verifier: Overstated: the row has the 'Gap (°)' label, the 5 degree tick and 'Folds: 3.4° to 10.3°' printed directly under the dots, which anchors both extreme dots, and 0316 shows the spoken point (two amber dots below the margin) clearly. The proposed '10°' label at x 1793 (or 1751 on a 0-12 scale) would la

## Part rubric — score 9

GRADE 9.0 / 10 (strict grader, report unread; judged from all 25 contact sheets, single frames in /Users/qianxiuqi/Desktop/TGML_Final/video/out/review/, and the narration in /Users/qianxiuqi/Desktop/TGML_Final/video/script.yaml). I found no must-fix: every must_show item is present, and every on-screen number I checked matches its macro in /Users/qianxiuqi/Desktop/TGML_Final/results/full/numbers.tex (79.6, 7.81/1.61/1.13/1.51, 17.6, 0.063 [0.055, 0.071], 7.4 with folds 1.4–13.4, 59.5, 12.0/10.7, 0.5 [0.3, 0.6], 1.8 [1.3, 2.2], 6.4 [5.5, 7.4], folds 3.4–10.3, 0.26, 0.85→0.98, 16.4/22.3, 5.9 [4.6, 7.4], 20.8/20.1, 0.3, 5.7 [5.0, 6.4], 60, 650). The 60% count is also right: 12 of 20 dots lie below the diagonal in s8_decoy_0400.jpg. Audio was not reviewed.

WHAT WORKS WELL: The result scenes are data-driven and animated in step with the narration: the 3-D ring-to-circle morph with error arcs, gap bars appearing as spoken, and dose-response points that never run ahead of the voice. The head-direction colours match the legend wheel in every scene, and the challenges scene shows four failed items with their numbers.

RUBRIC
1. Problem and why it matters — MET. The hook uses real data (tracked head arrow, 31 units, ring with a moving state marker) and the three-level question is clear. "Why it matters" is one caption plus one amber line, about 5 s.
2. Approach with the schematic on screen — MET. The report schematic is readable for 26 s and the ladder for 24 s, the highlight follows the narration, and the decision rule is drawn against the 5° margin. It is the least animated part.
3. Challenges and what failed — MET, the strongest item. Three animated cards (ladder contrasts, real fold timeline with guards, persistence ratios against the null) are followed by four red-crossed rows with numbers.
4. Results with animations — MET. Training animation, 3-D morph, gap bars with intervals and fold dots, label-budget curves with the benefit interval straddling the margin, decoy scatter and dose-response.
5. Future prospects — MET, thinly (about 9 s). Two spoken next steps have minimal vignettes; the third ("a density-normalized reference") is unexplained on-screen jargon.
Deductions: −0.5 for 50 s of still schematic and text-dense moments, −0.25 for the thin outlook, −0.25 for small readability confusions (zooming scatter axes, 3-line Q note shown about 3 s, unlabelled outlook objects).

OVERALL IMPRESSION: It is visibly a high-effort, highly visual video. The weakest scene is s3_approach. It is also the only stretch that is visually dull for more than 8 s: from 0:48 to 1:28 only a highlight box moves over a still figure. A milder case is s9 from 4:22 to 4:32, where only the needle spins while text lines appear.

CHANGES THAT WOULD GAIN THE MOST (narration untouched):
1. Put data-carrying motion into s3: real code thumbnails per arm, and a mini demo per readout rung.
2. Keep the s8 scatter axes fixed while the dots travel, then make one explicit zoom.
3. Show a shortened roundness-Q note when "almost a perfect circle" is spoken, and untangle the Folds and Simulated lines in the s6 column.
4. Label the ring and dial in s9 and replace the jargon in the third next step.

The findings below give the frames and the exact code or script lines for each.
### G35 [polish] s3_approach — frames s3_approach_0048.jpg to s3_approach_0112.jpg (model card), s3_approach_0114.jpg to s3_approach_0126.jpg (ladder card)

**Problem.** For 40 s (0:48 to 1:28, 14% of the video) the only motion is a highlight box on a still report figure. The legend line 'AE · GRAE = geometry-regularized AE (PHATE) · supervised AE · hybrid' stays unchanged for 26 s. In the ladder half, about 55 px above the card and 100 px below it (960x540 frame) are empty. This is the weakest scene and the one place a grader would dock 'highly visual'.

**Fix.** In video/scenes/s3_approach.py: (a) After caption 1, fade the legend line into a row of four small real code thumbnails in the band under the card (fold-0 held-out codes coloured with hd_color, labelled AE, GRAE, Supervised AE, Hybrid). Light each one when its arm is named (captions 2, 3, 4). (b) From caption 5 on, place the ladder card at the upper position it already takes at 1:28. Use the freed band for three mini demos centred under the rungs, each starting with its sub-caption: R2 neighbours voting (reuse the s2 dial), R1 ticks stretching without crossing, R0 a ring rotating and flipping rigidly onto the reference. Claude: add both to the s3 'visual' text in video/script.yaml. The 'No decorative moving dots' rule stays, since these carry data.

**Verifier.** The observation is accurate, but the scene meets its storyboard and all three must_show items (schematic on screen about 50 s, highlight changing every 1-3 s, decision-rule graphic), so it is a taste issue, not a defect. Fix (a) does not fit: the band under the model card is only 164 px of the real frame (card ends y=776, caption band 940), so four code thumbnails would be about 110 px and would also pre-empt the s4 AE-fold/GRAE-ring reveal; cheaper fix in video/scenes/s3_approach.py is to draw item 0 in parts and turn the named arm ACCENT during captions 2-4 (as the rung labels already do), with the ladder mini demos optional.
### G36 [should-fix] s8_decoy — frames s8_decoy_0350.jpg, s8_decoy_0352.jpg, s8_decoy_0354.jpg, s8_decoy_0356.jpg, s8_decoy_0358.jpg

**Problem.** The scatter axes rescale while the dots travel: 0–100 at no decoy and at 16 copies, 15–65 at 24, 25–55 at 31, then 30–50. Tick labels change in almost every sampled frame, so the apparent slide toward the diagonal is mostly zoom. A viewer cannot tell how far the fits really moved.

**Fix.** In video/scenes/s8_decoy.py `_scatter`, replace `bounds = np.array([[0., 100.], [0., 100.], [15., 65.], [25., 55.]])` with a constant [0, 100] for all four doses, so the travel is drawn on fixed axes with ticks every 20°. Keep the single late zoom (`zoom = f.cue(2, .62, .93)` to 30–50). Announce it by drawing the 30–50 square on the fixed axes for about 0.5 s before it expands. Dots then change colour and the 60% line appears as now.

**Verifier.** Confirmed in s8_decoy_0350 to 0358 and in `_scatter`: `bounds` goes [0,100],[0,100],[15,65],[25,55] and then zooms to 30-50, so the ticks change in every sampled frame while the dots travel. The proposed fix is sound: constant [0,100] for all four doses plus the existing late `f.cue(2, .62, .93)` zoom; the out-of-axes guard still passes and the stride logic already handles the single zoom.
### G37 [polish] s6_main — frames s6_main_0316.jpg (absent), s6_main_0318.jpg, s6_main_0320.jpg

**Problem.** The note 'Roundness Q (circle = 1), Poisson spikes: recorded tuning 0.85 → even tuning 0.98 (post hoc)' is the smallest text in the column: three lines, 17 words. It first appears at about 3:18 and the scene cuts at 3:20.5, so it cannot be read. It also arrives about 5 s after the sentence it supports ('The ring becomes almost a perfect circle', 191.9 s).

**Fix.** In video/scenes/s6_main.py `_gaps`, change the alpha of `f.item(7, x, 852, 34, ...)` from `f.cue(6, 0., .2)` to `f.cue(5, .72, .82)`, which is the start of the second sub-caption. Claude: shorten the on_screen item in video/script.yaml to two lines, for example 'Roundness Q (circle = 1): recorded {curvQPois} → even tuning {curvQSurr} (post hoc)', and update `breaks`/`lines` to match.

**Verifier.** Timing is overstated: item 7 uses `f.cue(6, 0., .2)`, so it starts at 196.05 s (just after the 3:16 sample) and is up about 4.4 s, not 2.5 s; it is still late for its sentence, and `f.cue(5, .72, .82)` is the correct one-line fix (sub-caption 2 starts at 0.721 of caption 5 = 191.85 s, and the Q line stays last). Do not apply the proposed rewording: {curvQPois}=0.85 is the Poisson simulation with recorded tuning (the recorded GRAE code is curvQGrae=0.81), so 'recorded 0.85' would mislabel it; keep 'Poisson spikes' and 'recorded tuning'.
### G38 [polish] s9_outlook — frames s9_outlook_0422.jpg to s9_outlook_0432.jpg, s9_outlook_0438.jpg, s9_outlook_0440.jpg

**Problem.** The ring and the dial have no in-scene labels for the first 12 s, so the 'right ring, not the right ruler' picture relies on memory. The lower third of the stage is empty. The third next step, '· a density-normalized reference', is unexplained jargon that is never spoken. Together this makes the future-prospects item the thinnest of the five.

**Fix.** Add two labels under the objects from caption 0: 'label-free GRAE code' under the ring and 'head-direction circle = the ruler' under the dial. Use video/blender/labels.py (B28 scope) or the 2-D overlay in video/scenes/s9_outlook.py, in the same grey style as 'second animal (planned)'. Claude: add both strings to on_screen in video/script.yaml and change the fourth item to 'Next: a second animal · REM sleep · a reference corrected for uneven sampling'.

**Verifier.** True that ring and dial are unlabelled in s9_outlook_0422 to 0432 and the area below them is empty, but both were labelled in s6 and every s9 must_show item is present, so this is polish. Corrections: the two labels must fade out at the start of caption 2, because the dashed second-animal ring and 'REM sleep: no head angle' then occupy those positions; and '· a reference corrected for uneven sampling' (about 42 characters) cannot fit one line of the 550 px column at 34 px (the current 31-character bullet already fills it), so keep the wording or allow two lines above the repository line at y=877.
### G39 [polish] s6_main — frames s6_main_0302.jpg, s6_main_0306.jpg, s6_main_0318.jpg

**Problem.** In the right column, 'Folds: 3.4° to 10.3°' is drawn larger (43 px) and dimmer than every other row. It sits directly on top of the green 'Simulated cells, even tuning:' line with no gap, so the two read as one block. The four gap bars have no scale apart from the 5° tick, so the bar length for 6.4° or 10.3° cannot be read off.

**Fix.** In video/scenes/s6_main.py `_gaps`: change `f.item(4, x, 654, 43, TEXT_DIM, ...)` to size 35 in TEXT. Move the simulated block down about 14 px (item y 711 → 725, bar 773 → 787). Add small '0°' and '10°' end labels under the last bar track in TEXT_DIM, as the s7 inset already does.

**Verifier.** Confirmed in s6_main_0318: 'Folds' is 43 px TEXT_DIM and touches the green block. Corrections: shifting the simulated block 14 px puts its bar (787 +/- 15) on the top line of the Q note (top about y=798), so reduce 'Folds' to 35 px and shift at most about 8 px (or move item 7 too); and the track ends at ceil(10.3) = 11 degrees, not 10, so a '10°' end label would be wrong: drop the end labels (header 'Gap (°)', the 5° tick and the printed values suffice) or label the end '11°'.
### G40 [polish] s2_question — frames s2_question_0036.jpg, s2_question_0040.jpg, s2_question_0044.jpg

**Problem.** The Metric card subtitle 'equal turns, equal distances?' is shrunk to about 34 px while the other two subtitles are about 44 px. That breaks the storyboard's own 36 px minimum and looks like an overflow fix. In the Topology card the sweep leaves three parallel white outlines around the ring, which read as a rendering artefact rather than one ordered pass.

**Fix.** Claude: change the on_screen item in video/script.yaml to 'Metric · equal turns, equal steps?' so it fits at the common size (the s6 narration uses 'equal steps'). In video/scenes/s2_question.py draw the topology sweep as one line in head-direction colours with a single bright head, not offset copies.

**Verifier.** Only half holds: the Metric subtitle is visibly smaller than the other two (s2_question_0040), but `minimum=36` in `f.text(question, ...)` keeps it at or above the storyboard minimum, and the topology sweep is already one head-direction-coloured 7 px line with a single bright head over a dark 13 px casing; there are no white offset copies, so drop that part. Fix: either the proposed rewording (the caption on that frame says 'equal distances', so less ideal) or draw all three subtitles at the common fitted size.
### G41 [polish] s8_decoy — frames s8_decoy_0350.jpg to s8_decoy_0400.jpg

**Problem.** The two code-panel titles start with a stray separator and repeat a position word that the layout already shows: '· left: coloured by tracked head angle' and '· right: by the decoy's angle (60 s delay)'.

**Fix.** In video/scenes/s8_decoy.py `_codes`, drop the prefix in `f.text("· " + legend, ...)`. Claude: reword the on_screen item in video/script.yaml to 'One fit shown · coloured by tracked head angle · coloured by the decoy's angle (60 s delay)'.

**Verifier.** Confirmed in s8_decoy_0350 to 0400: both panel titles start with '· ' and say 'left:'/'right:'. Fix is fine; the reworded item must keep exactly three ' · ' parts and the phrase 'by tracked' because `_codes` uses `note.split(" · ")` and `.replace("by tracked", "by\ntracked")`, and 'coloured by the decoy's angle' is close to the 520 px width at 36 px (it may shrink to 34).
### G42 [polish] s7_labels — frames s7_labels_0336.jpg, s7_labels_0338.jpg

**Problem.** The supervised and hybrid curves reach 720 labels only at about 218.6 s and the scene cuts at 219.6 s, so the complete chart is visible for about 1 s. In s7_labels_0338.jpg they still stop short of the 720 tick. The shaded band from 48 to 720 that carries 'they agree within the margin' has no label.

**Fix.** In video/scenes/s7_labels.py change `stop = mix(stop, right, f.cue(2, .05, .95))` to `f.cue(2, .05, .60)`. Add a short label inside the shaded rectangle drawn at `f.rect((x[1] - 26, top, right + 22, bottom), ACCENT, 12, .07 * meet)`, for example 'difference within 5°'. Claude: add that string to on_screen in video/script.yaml.

**Verifier.** Confirmed: `f.cue(2, .05, .95)` completes the curves at 218.56 s and the scene cuts at 219.63 s (about 1.1 s; s7_labels_0338 still stops short of 720). Changing .95 to .60 gives about 2.3 s; the band label is optional but supported (h3_budget.json first_budget_inside_margin = 48) and fits at about y=570, between the 15° and 19° levels, where the shaded band is empty.
### G43 [polish] s8_decoy — frames s8_decoy_0416.jpg, s8_decoy_0418.jpg, s8_decoy_0420.jpg

**Problem.** A grey bracket joins the 31-copy point (24.3°) to the scrambled-decoy point (5.7°) with no label. This is the visual for the scene's closing claim ('Structure, far more than variance'), yet the viewer has to infer what the bracket means.

**Fix.** In video/scenes/s8_decoy.py put a two-line label beside the bracket, 'same variance, no ring structure', in the DECOY pink of the scrambled point. Claude: add it to on_screen in video/script.yaml. Use no new number unless it comes from a macro.

**Verifier.** Confirmed in s8_decoy_0418/0420: the bracket is unlabelled, though the pink legend line 'Scrambled decoy, equal variance' and the caption already carry the meaning. The fix as written does not fit: the bracket is at x=1752 and the card ends at 1840 (88 px), with the 24.3° and 5.7° labels on its left; either move the chart's `right` from 1660 to about 1500 to free a column for the two-line label, or just draw the bracket in DECOY pink to tie it to the legend line.
### G44 [polish] s3_approach / s5_challenges — frames s3_approach_0130.jpg, s3_approach_0132.jpg, s3_approach_0134.jpg, s3_approach_0136.jpg; s5_challenges_0226.jpg

**Problem.** The decision-rule graphic builds closed → unresolved → open and is complete only at about 1:35. All three examples are therefore on screen together for under 3 s before the cut at 1:38. In s5_challenges_0226.jpg the third failed row ('Decoy break-point…') is visible as a ghost, cut off at the stage bottom just above the caption band while the cards are still shrinking.

**Fix.** In video/scenes/s3_approach.py start the three example intervals earlier in caption 6: closed at about 5%, unresolved at about 25%, open at about 50% of the cue, so the full rule holds for at least 4.5 s. In video/scenes/s5_challenges.py start each row's fade only after the strip has reached the layout position that leaves the row fully inside the stage, or clip the rows to y ≤ 930.

**Verifier.** First half holds: the 'open' example completes at 0.79 of caption 6 (95.4 s) and the scene cuts at 98.3 s, so the full rule holds 2.9 s; starting earlier is fine, but 'open' currently lands on the words 'above five degrees', so about .08/.24/.42 with the same ramp is enough. Second half is a sampling artefact, drop it: in s5_challenges_0226 the third row is at roughly 10% alpha in mid fade while the cards shrink, and by 0228 it sits fully inside the stage.
