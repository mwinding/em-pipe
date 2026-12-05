# Layout relation: render's map across a tile layout change, applied to the whole later layout (Dec 2026)

35h's final volume steps in brightness at its tile layout changes (z 3279: tissue 8.1-9.4 greys, z 12529: 5.5-5.8,
median |step| over 64 nm boxes, near and 48-95 slices away; up to 30-50 at the field's edges;
`dev/2026-12_resin_lines/`). The flat-field and the within-tile shapes are fixed per layout (segment), so the
pattern they leave changes at every layout change. A per-slice patch solve spread the steps into ramps of 100-150
slices (`dev/2026-12_patch_solve/`) and keyframed shading over-corrected the field's edges and left the steps
(`dev/2026-12_keyframed_shading/`). Here the method Janelia used once in render: one relation measured across the
layout change and applied to every slice of the later layout.

| File | What |
|---|---|
| `scripts/noise_check.py` | the relation at every layout change from each of several single slice pairs on its own, from them pooled, and from two pairs of slices within one layout (controls): how noisy one pair (render's choice) is; `test_noise_check.py` runs it on the synthetic run of `tests/test_layoutrel.py` |
| `scripts/prediction_tables.py` | a `predict.py` run's tables side by side per version (steps per range, window and zone, seams, flicker, drift, neuropil standard) |
| `scripts/seam_bins.py` | seam steps patch bin by patch bin per segment, with their spread along each overlap (`test_seam_bins.py`) |
| `../2026-12_patch_solve/scripts/predict.py` | extended: a variant may be a config with `layoutrel.enabled` |
| `pipeline/layoutrel.py` (em-pipe) | the step, off by default; `tests/test_layoutrel.py` |

## What render's code does (read 4 Dec 2026; no code taken, render is GPL-2.0)

saalfeldlab/render, `newsolver` branch, `render-ws-java-client/.../intensityadjust/OcellarCrossZIntensityCorrection.java`
(added 17 Feb 2023, "finalize cross layer intensity correction for ocellar volume" the same day; later commits only
refactor it), with what it calls as of that commit: `AdjustBlock.correctIntensitiesForSliceTiles`,
`intensity/IntensityMatcher.java` and `intensity/RansacRegressionReduceFilter.java`.

- **One dataset, one change, one slice pair.** `main` names one FIB-SEM stack whose layout changed from four tiles
  to one after layer 5827; it takes that layer (p) and the next (q). No other pairs, no averaging.
- **Already corrected.** Both layers are rendered from the aligned, intensity-corrected stack (`..._ic`): the region
  where the two layers' bounding boxes intersect (clipped by 200 px at its left and top edges only), at full
  resolution, as one 8-bit image per layer: the old layer's four tiles as one picture.
- **Solved as two tiles of the in-layer matcher.** The two images go to render's intensity matcher as if they were
  two tiles of one layer: each is cut into 8 x 8 cells (`DEFAULT_NUM_COEFFICIENTS`), each cell gets an affine
  intensity map; pixel pairs at the same place (rendered again at scale 0.1, values 0-1, weighted by the masks) are
  collected per pair of cells; per pair a RANSAC line (1000 iterations, inliers within 0.1, at least 10 inliers and
  10 %) is fitted and reduced to two matches at the lowest and highest inlier value. Neighbouring cells of an image
  are tied to be equal by two matches at 0 and 1, as strong as a cell pair's (the `neighborWeight` 0.1 it is given
  is not used). Each map is an affine pulled 1 % towards a translation and 1 % towards no change (`lambda1`,
  `lambda2` 0.01); both images' maps are free and solved together, iteratively (2000 iterations).
- **The relation.** Per cell, q's map followed by the inverse of p's: what brings q's values onto p's original ones.
  These 64 maps become one `LinearIntensityMap8BitFilter` (8 x 8, interpolated between cells).
- **Applied to the whole later stack.** `addAndSaveRelativeFilter` sets that one filter on every tile of every layer
  from 5828 to the stack's end (one tile per layer there, so the filter's grid is the tile's). The call is commented
  out in the committed `main` ("uncomment to actually apply the derived filter spec to all single tiles"), with
  `visualizeData = true`: it reads as run once and then left so it would not run again. Whether the filter was
  written to that stack cannot be seen from the code (not verified).

## em-pipe's step (`pipeline/layoutrel.py`, off by default)

Followed as written, with these differences (each stated in the module):

- **Which slices.** At every layout change (35h: 828, 3279, 12529, 13771, 15378) the last selected slice before
  and the first after: render's pair. The restarts within a layout (15057, 17670) are not layout changes and get
  none. `layoutrel.pairs: k` would pool k pairs (each pair with a level of its own); not used (below).
- **Already corrected.** The two slices on the values render corrects a tile to (flat-field and the segment's
  within-tile shape), each slice's tiles balanced within the slice from their overlaps (intensity's per-slice
  solve, mean gain 1, mean offset 0), the earlier slice with its own segment's relation applied, so the relations
  chain: the relation at 12529 brings segment 3 onto segment 2 as corrected at 3279.
- **Pixel pairs.** The cross-layout ties of the patch solve (`patchsolve.measure_pair`): from the preview
  thumbnails (128 nm; render: 0.1 of full resolution), every new tile against every old tile it overlaps in the
  aligned volume, each pixel paired with the nearest one, binned by the patch (patchgrid's 8 x 8) on each side, a
  robust line per bin (overlaps.fit_relation: reduced major axis, 3 robust sigmas; render: RANSAC). The old slice
  is several tiles, so its cells do not line up with the new tile's: a new patch has several bins, which weigh 1
  in all (each by its share of the pixel pairs), as one render cell pair.
- **The old slice held fixed.** render solves both images' maps and keeps q's relative to p's; with several old
  tiles there is no one p per new patch. With the same smoothness and pulls on both sides, q relative to p equals
  the map fitted to q alone with half the smoothness and half the pulls (in the least-squares limit; with p = s -
  r/2, q = s + r/2 the penalties split into ones on s and r / 2), so `smooth` 0.5 (a neighbour tie, relative to a
  patch's data) and `pull` 0.005 (relative to everything that holds a patch; twice that on the gain: translation and
  no change).
- **Gain and change.** As em-pipe's other patch solves: the gains first (log), then the change at R given the
  gains, each bin matched at its own centre; a bin's gain weighted by its contrast to noise (none below
  patchgrid.gain_cnr_min), so plain resin pins the brightness, not the gain. render's two matches at the ends of the
  inlier range give the gain a weight that grows with the range, the same in effect; its neighbour ties at 0 and 1
  hold the gains more firmly than the changes (not copied: the gains hardly matter here, the steps are offsets).
- **The level.** render has nothing after the relation. em-pipe sets every slice's window from its neuropil (median
  150, p5-p95 width 130). The relation's map is composed with the tile's patchgrid shape and scaled to mean gain 1
  and mean change 0 per tile, as patchgrid's shapes are: the slices' level is left to the standard and the tiles'
  levels to intensity's balance; the windows restart at each segment as in the final (checked in the prediction
  below: "Shared by the field").
- **Use.** `patchgrid.load` returns the composed shapes and `patchgrid.digest` names them, so zrelations, intensity,
  refstats and render apply them as they apply the per-segment shapes; zrelations has an `output` of its own now so
  its relations can be measured again on the new values beside the final's.

## Unchanged while off (4 Dec 2026)

- Merged settings of the 35h, 37i and A1001 final configs (plain and CLAHE) and of 35h's patch solve v4, before and
  after: they differ only by the new `layoutrel` section (enabled: false) and `zrelations.output: null`.
- `../2026-12_patch_solve/scripts/digest_check.py --unset render.voxel_size_nm --recorded-name` on the six final
  configs (35h, 37i, A1001; plain and CLAHE): every render plan digest is the one in the volume's render.json, and
  every sampled refstats slice is current (286, 286, 299, 299, 17, 17).

## 35h: the relations (work/layoutrel/v1/, qc/layoutrel_v1.png)

```
./run_pipeline.sh <35h layoutrel config> --steps layoutrel                               # 6.5 min
```

Five layout changes, one slice pair each, 813-1305 bins, every patch of every new tile with data. Mismatch at the
bins' centres (robust SD / median, raw units; about 19 raw units per grey): 828 163 / -28 -> 28 / -3; 3279 402 / 1026
-> 87 / 40; 12529 278 / -509 -> 72 / -8; 13771 219 / 36 -> 54 / 6; 15378 126 / -315 -> 32 / -7.

## Is one slice pair enough? (qc/resin_lines/layout_relation/noise_check/)

```
sbatch --mem=48G dev/2026-12_resin_lines/scripts/tool.sbatch dev/2026-12_layout_relation/scripts/noise_check.py \
    --config <layoutrel config> --final <final config> --out <qc>/resin_lines/layout_relation/noise_check \
    --offsets 4 --control-gap 20                                                           # 10 min
```

What each relation would apply (the shape change at R after the per-tile scaling), in greys of the later segment's
final window, over the new tiles' 8 x 8 patches:

| Change | Pattern, robust SD (p95 abs) | Between the 5 single pairs, SD per patch: median (p95) | Pair 0 against pooled, median abs | Controls, robust SD (old / new layout) |
|---|---|---|---|---|
| 828 | 4.9 (9.4) | 0.13 (0.35) | 0.11 | 0.15 / 0.10 |
| 3279 | 7.5 (12.7) | 0.72 (2.5) | 0.69 | 0.11 / 0.25 |
| 12529 | 10.6 (23.8) | 0.18 (0.57) | 0.14 | 0.17 / 0.20 |
| 13771 | 2.6 (4.3) | 0.20 (0.52) | 0.23 | 0.13 / 0.34 |
| 15378 | 3.3 (10.2) | 0.19 (0.53) | 0.13 | 0.13 / 0.20 |

The pairs 1-9 slices apart give the same pattern as render's pair (correlation with the pooled one 0.987-1.0), and two
slices of one layout related the same way give almost none (0.1-0.34 greys): one pair is enough, as render used it;
`pairs` stays 1. The patterns (`patterns.png`): at 12529 the field's outer edges raised against the tiles' middles by
15 greys and more (the edges the final has darker), at 3279 a pattern of +-10 greys across the four tiles, at 828 and
15378 smaller ones.

## 35h: z relations, neuropil statistics and levels on the new values

```
./run_pipeline.sh <35h layoutrel config> --steps zrelations,refstats,intensity   # zrelations 30 tasks of ~6 min,
                                                                                 # refstats, intensity 39 s
```

intensity: refstats current (286 sampled slices on the new scale); the neuropil standard as the final holds it (QC,
sampled slices): median grey p5-p95 148.8-151.4 (final 149.0-151.2), width 128.3-132.0 (128.4-131.7), 100 % and
99.6 % within 5 % (the same), steps across the segment changes at most 0.18 grey and 0.44 width (final 0.61 and 0.89);
tissue clipped at 0 or 255 median 1.47 % (final 1.29 %), at most 2.2 % (2.0 %).

The joint balance's mismatch at the in-slice relations' centres (robust SD, raw units, per block) is where the
relations did harm: segment 1 (3x3) 37-39 -> 29-33, segment 2 (2x2, z 3279-12528) 37-43 -> 100-108, segment 3
29.5 -> 49.7, segment 4 28-29 -> 31-34, segment 5 22 -> 20. In segments 2 and 3 the new tiles' maps do not agree where
the tiles overlap.

## The prediction (qc/resin_lines/layout_relation/predict_v1/)

```
sbatch --mem=64G dev/2026-12_resin_lines/scripts/tool.sbatch dev/2026-12_patch_solve/scripts/predict.py \
    --final <final config> --variant lr=<layoutrel config> --work-levels --fixed-window --far 48:48,150:150 \
    --classes --measured <qc>/resin_lines/steps_s3_g16 --out <qc>/resin_lines/layout_relation/predict_v1   # 43 min
python dev/2026-12_layout_relation/scripts/prediction_tables.py <qc>/resin_lines/layout_relation/predict_v1
```

Median |step| over 64 nm boxes, greys, final -> layout relation (near: 32 slices either side; far48: slices 48-95
either side; far150: 150-299):

| Boundary | Tissue near | far48 | far150 | Neuropil far48 | Other tissue far48 | Resin near | far48 | far150 |
|---|---|---|---|---|---|---|---|---|
| 828 | 3.7 -> 1.0 | 3.7 -> 1.3 | 3.8 -> 2.2 | 2.4 -> 1.4 | 4.1 -> 1.7 | 2.7 -> 0.8 | 2.8 -> 1.0 | 3.7 -> 1.4 |
| 3279 | 9.4 -> 3.9 | 8.1 -> 3.5 | 8.8 -> 4.6 | 2.8 -> 1.6 | 8.8 -> 4.4 | 9.0 -> 8.6 | 8.2 -> 7.3 | 7.6 -> 4.4 |
| 12529 | 5.8 -> 1.9 | 5.8 -> 2.1 | 5.7 -> 2.7 | 4.5 -> 1.7 | 8.4 -> 2.9 | 12.1 -> 3.8 | 12.2 -> 3.9 | 10.9 -> 2.5 |
| 13771 | 1.4 -> 1.4 | 2.0 -> 2.0 | 2.6 -> 2.6 | 1.2 -> 1.3 | 2.3 -> 2.6 | 0.9 -> 3.0 | 1.0 -> 3.5 | 1.3 -> 4.1 |
| 15378 | 2.3 -> 1.4 | 2.7 -> 2.0 | 3.1 -> 2.8 | 3.5 -> 2.2 | 2.8 -> 2.2 | 3.2 -> 1.7 | 3.4 -> 1.9 | 2.6 -> 2.2 |
| 15057 (restart) | 1.2 -> 1.2 | 1.5 -> 1.5 | 3.0 -> 2.3 | 1.0 -> 0.9 | 1.9 -> 1.8 | 2.6 -> 3.1 | 0.8 -> 1.2 | 1.7 -> 1.2 |
| 17670 (restart) | 0.9 -> 0.7 | - | - | - | - | 4.7 -> 4.7 | - | - |

- Field edges against the middle (far48, tissue): 3279 edge 8.1 -> 4.5, inner 8.0 -> 3.0; 12529 edge 14.8 -> 3.4,
  inner 4.3 -> 1.3. The relation holds for the whole later layout, so the far steps fall as much as the near ones:
  no ramp.
- Shared by the field (signed median, near / far48): tissue 3279 +3.6 / +0.6 -> +2.0 / -0.8, 12529 -4.4 / -4.9 ->
  -1.1 / -1.0; resin 3279 +4.2 / +1.4 -> +8.6 / +6.1, 12529 -12.1 / -12.2 -> -3.8 / -3.9, 13771 +0.6 / +0.5 ->
  -3.0 / -3.4. The windows restart at each segment (the neuropil standard sets each segment's level and width; the
  balance's common scale itself restarts per block: through one fixed window its shared step is +25 greys at 3279,
  -50 at 12529, -7 to -10 at 13771 and 15378, in both versions, so joined windows are not an option here): tissue keeps a shared step of 1-2 greys, the resin one of up to +8.6 (3279) and -3 (13771), a
  difference of contrast between the segments that the neuropil standard does not see.
- Drift over segment 2 (last minus first 400 slices, median over boxes): tissue 11.6 -> 9.9, neuropil 1.7 -> 1.5,
  resin 18.4 -> 20.1 (spread over boxes 4.8 -> 8.0; edge boxes 21.5 -> 26.7, inner 14.2 -> 9.9). The drift stays, as
  expected of one map per layout.
- Seams (each in-slice relation's step between the two tiles at its centre, median per overlap, then median / p95 /
  largest over overlaps): all 1.17 / 4.29 / 11.3 -> 1.17 / 4.77 / 11.3; z 12529 +-200 1.30 / 3.78 -> 2.17 / 4.79;
  15057 +-200 p95 4.14 -> 4.97; better at 828 (1.23 -> 0.88), 3279 (1.01 -> 0.77), 13771, 15378, 17670.
- Flicker (robust SD of the residual from a 9-slice running mean, shared by the slice / per box): 12529 tissue
  0.018 / 0.143 -> 0.047 / 0.219, other tissue 0.020 / 0.188 -> 0.045 / 0.270, resin 0.062 / 0.140 -> 0.066 / 0.225;
  3279 tissue 0.013 / 0.112 -> 0.018 / 0.125; from the levels over the whole run 0.033 / 0.082 -> 0.044 / 0.101.

## Seams bin by bin (qc/resin_lines/layout_relation/seam_bins.csv)

```
sbatch --mem=48G dev/2026-12_resin_lines/scripts/tool.sbatch dev/2026-12_layout_relation/scripts/seam_bins.py \
    --version final=<final config> --version lr=<layoutrel config> --every 10 --out <qc>/.../seam_bins.csv   # 1 min
```

The predictor takes each overlap's median step, which hides a seam that is brighter at one end and darker at the
other. Per patch bin (every 10th slice; greys, |step| median / p95, and the bins' spread about their overlap's median,
median / p95):

| Segment (layout) | Final | Layout relation | Spread along the seam, final | Layout relation |
|---|---|---|---|---|
| 0 (3x3, no relation) | 1.29 / 6.00 | 1.28 / 6.00 | 0.52 / 4.49 | 0.52 / 4.49 |
| 1 (3x3) | 0.97 / 3.54 | 0.76 / 3.23 | 0.35 / 2.83 | 0.48 / 2.49 |
| 2 (2x2, z 3279-12528) | 1.71 / 5.42 | 3.64 / 9.36 | 0.74 / 6.47 | 3.07 / 7.57 |
| 3 (2x2) | 1.09 / 4.60 | 1.91 / 6.67 | 0.78 / 4.50 | 1.52 / 6.62 |
| 4 (2x2) | 1.05 / 5.11 | 1.26 / 5.19 | 0.77 / 4.95 | 1.04 / 4.94 |
| 5 (2x2) | 0.82 / 6.50 | 0.74 / 4.83 | 0.58 / 6.47 | 0.54 / 5.12 |

In segment 2, 9,250 slices, the seams would double and vary along their length by about 3 greys (median), up to 7.6
(p95). Why: render's relation was made for a later layout of one tile, so its map never met another tile of the same
layer. Here each new tile's map is fitted on its own to the old slice. Its neighbour ties are as strong as its data, so
the map is smoothed and drawn in towards the tile's middle, and it is held flat beyond the outer patch centres, i.e. in
the overlap strip. So two tiles' maps can differ where the tiles overlap, by whatever the pattern changes over the
half patch to a patch between their patch centres. At 3279 that pattern is strong and patchy, ±10 greys across the four
tiles (`noise_check/patterns.png`). The tile balance can take out only one level per tile and slice, so what remains
varies along the seam, and the noisier balance adds flicker.

**Result: the check fails, and no slabs were rendered.** Two things improve:
- The far (48-95) tissue steps at 3279 and 12529 more than halve (8.1 -> 3.5, 5.8 -> 2.1), with no ramp.
- Most boundaries improve in every class.

Four things get worse:
- The seams within the 2x2 layouts: segment 2 per bin 1.71 -> 3.64 greys median, varying along the seam; segment 3
  1.09 -> 1.91.
- The flicker around 12529 and over the run.
- The resin at 13771: 0.9 -> 3.0 near, 1.0 -> 3.5 far.
- A shared resin step at 3279: +4.2 -> +8.6.

What would make it work without these is not render's method as written. Possibly a relation on one grid over the
whole field: render's cells lie on the intersection of the two layers' bounds, i.e. the field, which fits a later
layout of one tile. Applied to every new tile at its own place, it would be one map for the layer, the same on both
sides of a seam. That is a change to the design, not tried.

## v2: render's grid over the field (5 Dec 2026; `layoutrel.grid: field`)

Built at the user's request (`pipeline/layoutrel.py`, `grid: field`; tests in `tests/test_layoutrel.py`):
- **As render does it:**
  - The 8 x 8 cells lie on the intersection of the two slices' bounds, clipped by 200 px at the left and top.
  - Each slice is one image on that box: its thumbnails, every place taken from the tile whose edges are farthest.
  - Per cell, a RANSAC line as render's filter fits it: 1000 tries, inliers within 0.1 of the range, at least 10
    and 10 %, refitted dropping pairs beyond 3 x the median error, then least squares through the inliers. It is
    reduced to two matches at the inliers' lowest and highest value.
  - Both slices' maps are free and solved together. Neighbours are tied by two matches at 0 and 1 as strongly as a
    cell pair, and each map is pulled 1 % towards a translation and 1 % towards no change.
  - The relation is q followed by the inverse of p, and every new tile takes its part of that one map.
- **Kept from v1, because they are still needed:**
  - The thumbnails, at 128 nm. render matched at 0.1 of full resolution.
  - Each slice's tiles balanced within the slice, as render's stack was corrected layer by layer.
  - Chaining through the corrected earlier slice.
  - Composing into patchgrid's shape at mean 1 / 0 per tile: the slice's level is left to the neuropil standard,
    the tiles' to the balance.
  - render's 0-1 (8-bit) range is taken as the old image's p0.5-p99.5.
- **Unchanged while off:** the render plan digests of the six final volumes (35h, 37i, A1001; plain and CLAHE) are
  unchanged, and all their refstats are current (`digest_check.py`).

Run as v1, own outputs (work/layoutrel/v2/, work/zrelations|refstats|intensity/layoutrel_v2/); prediction
qc/resin_lines/layout_relation/predict_v2/, seams qc/.../seam_bins_v2.csv.

Median |step| over 64 nm boxes, greys, near / far48 / far150, final -> v1 -> v2:

| Boundary | Tissue | Resin |
|---|---|---|
| 828 | 3.7/3.7/3.8 -> 1.0/1.3/2.2 -> 2.0/2.1/2.7 | 2.7/2.8/3.7 -> 0.8/1.0/1.4 -> 2.8/2.8/3.5 |
| 3279 | 9.4/8.1/8.8 -> 3.9/3.5/4.6 -> 4.3/3.8/4.6 | 9.0/8.2/7.6 -> 8.6/7.3/4.4 -> 3.9/4.7/4.1 |
| 12529 | 5.8/5.8/5.7 -> 1.9/2.1/2.7 -> 4.6/4.8/4.9 | 12.1/12.2/10.9 -> 3.8/3.9/2.5 -> 9.3/9.2/10.3 |
| 13771 | 1.4/2.0/2.6 -> 1.4/2.0/2.6 -> 1.8/2.4/3.2 | 0.9/1.0/1.3 -> 3.0/3.5/4.1 -> 6.5/6.7/8.8 |
| 15378 | 2.3/2.7/3.1 -> 1.4/2.0/2.8 -> 2.2/2.9/2.8 | 3.2/3.4/2.6 -> 1.7/1.9/2.2 -> 1.2/1.3/1.1 |
| 15057 (restart) | 1.2/1.5/3.0 -> 1.2/1.5/2.3 -> 1.3/2.0/3.3 | 2.6/0.8/1.7 -> 3.1/1.2/1.2 -> 2.5/0.8/2.8 |
| 17670 (restart) | 0.9 -> 0.7 -> 1.9 | 4.7 -> 4.7 -> 5.0 |

- Shared resin step (signed median, near): 3279 +4.2 -> +8.6 -> -0.5; 13771 +0.6 -> -3.0 -> -6.5.
- Seams per patch bin (median / p95): segment 1 0.97/3.54 -> 0.76/3.23 -> 0.93/3.54; 2 1.71/5.42 -> 3.64/9.36 ->
  2.44/8.78; 3 1.09/4.60 -> 1.91/6.67 -> 3.30/13.39; 4 1.05/5.11 -> 1.26/5.19 -> 2.37/10.48; 5 0.82/6.50 ->
  0.74/4.83 -> 1.24/8.29.
- Flicker (shared by the slice / per box): 12529 tissue 0.018/0.143 -> 0.047/0.219 -> 0.078/0.320; 13771 tissue
  0.029/0.172 -> 0.036/0.204 -> 0.244/0.551; from the levels over the run 0.033/0.082 -> 0.044/0.101 -> 0.074/0.154.
- Neuropil standard: median grey 149.0-151.2 -> 148.8-151.4 -> 148.6-151.4, width 128.4-131.7 -> 128.3-132.0 ->
  128.0-132.1. In band: 100 / 99.6 % in all three. Steps across segment changes at most 1.5 grey and 0.9 width in v2.
  Clipped at most 2.0 -> 2.2 -> 2.8 %.
- The joint balance's mismatch at the in-slice relations (robust SD, raw, per block), final -> v2: segment 2 37-43 ->
  68-76, 3 29.5 -> 87.7, 4 28-29 -> 65-68, 5 22 -> 37; along z, segments 3-5 about 5 -> 19-21.

**Result: v2 fails, so no slabs.** The far tissue step halves at 3279 (8.1 -> 3.8) but not at 12529 (5.8 -> 4.8).
The seams get worse in segments 2-5, and the flicker gets worse around 12529 and after it. The 13771 resin step
grows; the shared resin step at 3279 is gone.

Why, most likely: the cells' least-squares lines (render's) came out with gains of 1.2-1.7 at 3279 and 12529, where
about 1 is right (relations.json, `field_gain`).
- Least squares of the new slice on the old is pulled low wherever the old slice's pixels differ by more than noise.
  Two slices 8 nm apart do at 128 nm: the tissue moves on.
- render's matcher was made for overlaps within one layer, where both sides show the same tissue.
- So the field maps carry strong contrast patterns (±15-25 % across the field), which the scaling per tile cannot
  take out.
- These patterns compound through the chain, which is why segments 3-5 suffer most.

## v2b: the same with a robust reduced major axis (`layoutrel.line: rma`; run, not predicted)

The line through each cell's RANSAC pairs as em-pipe's robust reduced major axis (`overlaps.fit_relation` on the pairs
not far off RANSAC's line): symmetric in the two slices, so not pulled low. This is an em-pipe design, not render's,
and was run (work/layoutrel/v2b/, work/*/layoutrel_v2b/) before it was stopped to put the choice to the user; it has
not been predicted. What its run shows so far (not a check):
- Relation gains about 1 again.
- The balance's in-slice mismatch, final -> v2b: segment 2 37-43 -> 57-65, 3 29.5 -> 36, 4 28-29 -> 32-34, 5 22 -> 24.
- Along z about 5, as the final.
- The neuropil standard as the final's.

`line` is ols (render's) unless a config sets it.
