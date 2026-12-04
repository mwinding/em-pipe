# Keyframed shading: flat-field and within-tile shapes measured along z and interpolated (Dec 2026)

35h's final volume steps in brightness at its tile layout changes (z 3279: tissue 8.7-9.4 greys, z 12529: 5.5-5.8,
median |step| over 64 nm boxes; up to 30-50 at the field's edges) and its field edges brighten by about 20 greys
against the centre over segment 2 (z 3279-12528); the step at 12529 follows that drift
(`dev/2026-12_resin_lines/`). The flat-field (`pipeline/shading.py`) and the within-tile shapes
(`pipeline/patchgrid.py`) are one per tile layout (segment) and tile position, so they cannot follow a shading
that changes within a segment, and at each end of a segment they are off by however far the shading has moved from
the segment's average. A per-slice patch solve (`dev/2026-12_patch_solve/`) only spread the steps into ramps of
100-150 slices. Here the established alternative: the shading measured at keyframes along z and interpolated
linearly between them.

| File | What |
|---|---|
| `scripts/keyframe_check.py` | before building: the flat-field and shapes estimated with the existing estimators on windows of slices along z, per tile position (tissue and resin together, tissue only, resin only), how they change along z, their noise, and tissue against resin; writes keyframes for `predict.py --keyframes` (`test_keyframe_check.py`: on a synthetic drifting run) |
| `../2026-12_patch_solve/scripts/predict.py` | extended here: `--keyframes NAME=NPZ` (keyframes applied with the final's levels), variants with `kfshading.enabled`, far windows (`--far 48:48,150:150`: slices 48-95 and 150-299 either side of a boundary), `--classes` (neuropil and other tissue from the refmask cells) and edge / inner boxes |

## Established practice (survey of 3 Dec 2026)

- **Janelia render, FIB-SEM shading correction** (pull request 197, "Add (interactive) background correction",
  later renamed shading; merged into the `newsolver` branch on 6 Dec 2024;
  https://github.com/saalfeldlab/render/pull/197). Read on 3 Dec 2026 (no code taken; render is GPL-2.0):
  - `render-ws-java-client/.../client/emshading/ShadingModelProvider.java`: a list of keyframes, each a z value, a
    model type (`quadratic`, 6 coefficients; `fourthOrder`, 9) and its coefficients, given as JSON "since the model
    is expected to vary in z". For a z between two keyframes it returns an `InterpolatedShading` of the two with
    weight t = (z_b - z) / (z_b - z_a); before the first keyframe and after the last the end model is held.
  - `render-app/.../alignment/filter/emshading/InterpolatedShading.java`: the two models are evaluated and their
    values blended, a t + b (1 - t) (not their coefficients). `ShadingModel.java`: least squares on the basis of the
    model type in coordinates scaled to [-1, 1]; `normalize()` takes the mean over the square out of the constant
    term.
  - `render-ws-spark-client/.../spark/intensityadjust/ShadingCorrectionClient.java`: applied to a rendered N5
    volume layer by layer, over the whole layer's extent (not per tile), additively (pixel minus model), only
    where a mask is set ("don't apply model to background"). Its class comment still says a model holds "until the
    next z value"; the provider interpolates.
  - The models are fitted by hand: `ShadingCorrection_Plugin.java` fits the chosen model to the pixels of regions a
    person draws on one rendered slice.
- **render pull requests 159 / 162**: a per-image background filter added for a FIB-SEM stack whose shading varied
  from image to image (from the 3 Dec survey; not read again here).
- **Allen Institute piTEAM / asap-modules** (https://github.com/AllenInstitute/asap-modules; Yin et al. 2020,
  Nature Communications 11, 4949): the flat-field is measured again for every aperture, gain change or imaging
  session, as the pixel-wise median of all tiles in a z range, Gaussian-smoothed (from the 3 Dec survey; not read
  again here).
- **msemalign** (multi-beam SEM; https://github.com/elhuhdron/msemalign): shading corrected per section (from the 3 Dec
  survey; not read again here).
- **render's OcellarCrossZIntensityCorrection**: a one-off for one dataset, an 8 x 8 relation measured at a layout
  change and applied to the whole later segment (from the 3 Dec survey; not read again here).

So the shading is re-measured wherever it may have changed (z ranges, sessions, sections), and render's FIB-SEM
correction gives it as low-order polynomial models at keyframes along z, blended linearly between them. em-pipe
differs in how a keyframe's model is obtained: not drawn by hand on one slice but estimated by its existing
estimators (`shading.py`'s per-tile polynomial from the tissue and plain resin of the thumbnails, `patchgrid.py`'s
8 x 8 shapes from the overlaps) on a window of slices around the keyframe, per tile position, and applied per tile
before the windows, as the per-segment ones are. Whether those estimators can be used on windows is what the check
below examines.

## The check before building (3 Dec 2026; qc/resin_lines/keyframed_shading/check/)

```
sbatch --job-name=kf_check_<W> --mem=48G dev/2026-12_resin_lines/scripts/tool.sbatch \
    dev/2026-12_keyframed_shading/scripts/keyframe_check.py --config <35h final config> --out <qc>/keyframed_shading/check \
    --window <W> [--halves]          # W 500, 1000 (with --halves), 2000
```

Each run: 11.5 min to measure the fields (every 10th slice, all tiles), under a minute per weighting for fits and
shapes. Keyframes: W 500: 35, W 1000: 17, W 2000: 10 (segment 2: 18, 9 and 5). Greys below are greys of the
final's median window per segment (1% of the field is 13.6 greys in segments 0-1, 18.6 in segment 2, 19.4-19.9 in
3-5, at R = 36,618 raw).

- **Consistency with the existing flat-field:** where a segment has one keyframe, its field is the segment's own
  (median difference of the pattern 0.00-0.02 greys, mixed weighting); with several, their mean is within 0.1-0.9
  greys of it.
- **Noise:** the same window estimated from its even and its odd measured slices apart (W 1000): median |difference|
  0.01-0.09 greys, p90 at most 0.23. The estimate's noise is negligible; what varies from window to window is the
  data (shading, or tissue moving through the window).
- **(a) Drift within segment 2:** the keyframes change smoothly and mostly monotonically along z, in a bowl shape:
  each tile's edges brighten against its centre (`maps_W*.png`, fitted last / first; `profiles_W*.png`, e.g. tile
  1-0's left and bottom edges by about 2 % from z 3800 to 12000, tile 1-1's right edge from -8.5 % to -4.5 %,
  mostly between z 6000 and 7500). Per tile, on a 9 x 9 grid of positions, a line through the keyframes changes by
  (median / p90 of |change| over the positions, greys, mixed weighting): W 500 7.9-21.7 / 18.6-43.0, W 1000
  7.5-20.5 / 17.5-40.7, W 2000 6.8-18.9 / 15.8-37.1, of the same size as the measured drift (resin 9-25, field edges
  about 20). The three window lengths give the same changes.
- **(c) Tissue:** the measured mean relative brightness of a window (before the fit) shows the anatomy plainly:
  cells, nuclei and tissue borders stay in place for hundreds of slices (`maps_W*.png`). The fit is shading.py's
  degree-2 polynomial per tile, so only the tile-scale part of it can enter, and that part is in the per-segment
  field as well. What a window adds is the change of that part as the tissue moves; an upper bound for it is the
  keyframes' scatter about a line in z (which also holds any non-linear real drift): rms per position, median / p90,
  segment 2, W 500 1.6-2.6 / 2.9-4.5, W 1000 1.3-2.2 / 2.7-4.2, W 2000 1.2-1.7 / 2.4-3.6 greys, against the 7-22
  (median) of the trend. Tissue only (resin weight 0) gives nearly the same keyframes as tissue with resin (changes
  8.1-22.4 against 7.5-20.5 at W 1000; scatter 1.5-2.4). Resin only (uniform material, so shading alone) cannot
  stand on its own in segment 2: on the 9 x 9 grid only 1-13 positions per tile have resin in a third of the
  slices of both end windows; where they do (W 1000, three tiles) the change from the first keyframe to the last
  correlates with the tissue estimate's at 0.51-0.83, its amplitude smaller (slope tissue on resin 1.1-3.1; the
  resin-only fit is pulled towards no change wherever there is no resin). The decisive test is the prediction below:
  the tissue-only keyframes applied to the resin boxes.
- **Outer field edges:** the flat-field is the only estimator that sees them (patchgrid's shapes come from the
  overlaps); the bowl-shaped change above is largest exactly there.
- **Shapes:** solved per window from 25 (W 500) to 100 (W 2000) slices each, in under a minute per weighting.

## The predictor's far measure checked against the patch solve slabs (qc/resin_lines/keyframed_shading/validation_v4/)

`predict.py --variant v4=<v4 config> --work-levels --boundaries 3279,12529 --far 48:48,150:150 --classes`, against
`slab_profiles.py` on the rendered v4 slabs and the final (median |change| over 64 nm boxes between slices 48-95
before and after the boundary, greys; near: 32 slices either side):

| | 3279 resin | 3279 tissue | 12529 resin | 12529 tissue |
|---|---|---|---|---|
| final far, measured / predicted | 7.8 / 8.2 | 8.1 / 8.1 | 12.3 / 12.2 | 5.8 / 5.8 |
| v4 slab far, measured / predicted | 7.5 / 7.6 | 6.9 / 7.1 | 8.7 / 7.8 | 5.8 / 6.1 |
| v4 slab near, measured / predicted | 4.2 / 4.6 | 3.3 / 3.4 | 4.0 / 4.3 | 3.9 / 4.1 |

The predictor reproduces the far change of the slabs (within 0.2 greys, 0.9 for 12529 resin) as well as the near
one, so its far windows can be trusted. Its far windows 150-299 slices either side give, for the final: 3279
tissue 8.8, resin 7.6; 12529 tissue 5.7, resin 10.9 (neuropil 3.1 and 4.2; other tissue 10.1 and 8.1).

## The keyframes applied: the check fails (4 Dec 2026; qc/resin_lines/keyframed_shading/check_predict_a, _b)

```
predict.py --final <final config> --keyframes W500=<check>/W500_mixed/keyframes.npz --keyframes \
    W500_tissue=<check>/W500_tissue/keyframes.npz --keyframes W2000=<check>/W2000_mixed/keyframes.npz --classes \
    --measured <qc>/resin_lines/steps_s3_g16 --out <qc>/keyframed_shading/check_predict_a        # 47 min
predict.py ... --keyframes W1000=... --keyframes W1000_tissue=... --keyframes W1000_resin=... --out .../check_predict_b
```

Each keyframe set applied with the final's levels (so a change shared by a whole slice or side, which new windows
would set again, is not a fault in itself; the pattern over the boxes is). Mixed: tissue with resin at
shading.resin_weight, as the existing flat-field; tissue: resin weight 0; resin: tissue weight 0.

- **Drift over segment 2, resin** (plain resin is uniform material, so its change is shading; boxes that are resin
  in every version: 28 in run a, 16 in run b; median drift, greys, last 400 slices minus first 400):

  | | final | W500 | W1000 | W2000 | W500 tissue | W1000 tissue | W1000 resin |
  |---|---|---|---|---|---|---|---|
  | edge boxes | +21.5 (+24.4 b) | -4.3 | -7.0 | -3.7 | -9.9 | -14.3 | +11.7 |
  | inner boxes | +14.2 (+9.0 b) | +11.5 | +11.5 | +12.0 | +8.7 | +13.2 | +4.2 |
  | spread over boxes (median abs from the median) | 4.4 (7.0 b) | 10.3 | 10.5 | 8.2 | 9.4 | 14.8 | 7.2 |
  | correlation with the final, per box | 1 | -0.31 | -0.53 | -0.32 | -0.64 | -0.71 | 0.30 |

  The resin at the field's edges brightens by 7 (a) to 15 (b) greys more than the inner resin over the segment;
  with the keyframes from tissue it ends 16-28 greys below it: they change the edges against the centre by 23-43
  greys where the resin shows 7-15 (two to three and a half times), and the resin's drift over the boxes spreads
  more, not less.
- **Drift over segment 2, tissue** (208 / 190 boxes): edge minus inner, final +20 (a) / +19 (b), with the keyframes
  -0.5 to +0.8 (tissue only -1.8 to -0.7): the tissue estimator removes the tissue's edge-against-centre change
  completely, although the uniform resin beside it shows only about a third (a) to four fifths (b) of it. The rest
  is most likely the tissue itself changing over 9,250 slices (other tissue moving into the field's edges; not
  traced), which a window estimate counts as shading. Spread over the boxes 12.9 -> 9.3-10.3 greys; neuropil 3.3 -> 2.6-3.0; other tissue 11.6 ->
  10.0-11.2.
- **(b) The steps at the layout changes** (median |step| over boxes, all boxes; near: 32 slices either side,
  far: slices 48-95 and 150-299 either side):

  | Boundary, range | final near / far48 / far150 | W500 | W1000 | W2000 | W1000 tissue |
  |---|---|---|---|---|---|
  | 3279 tissue | 9.4 / 8.1 / 8.8 | 9.4 / 9.5 / 10.1 | 9.0 / 9.0 / 9.8 | 8.3 / 8.0 / 8.5 | 9.6 / 8.7 / 9.0 |
  | 3279 resin | 9.0 / 8.2 / 7.6 | 9.9 / 8.7 / 10.2 | 10.6 / 9.7 / 10.6 | 10.0 / 10.0 / 10.0 | 14.5 / 14.2 / 11.8 |
  | 3279 neuropil | 3.6 / 2.8 / 3.1 | 5.3 / 7.7 / 7.6 | 5.2 / 7.0 / 7.4 | 3.3 / 5.3 / 6.7 | 6.3 / 8.8 / 8.8 |
  | 12529 tissue | 5.8 / 5.8 / 5.7 | 9.4 / 9.8 / 8.5 | 8.8 / 9.0 / 7.6 | 8.5 / 8.4 / 7.1 | 9.2 / 9.0 / 7.8 |
  | 12529 resin | 12.1 / 12.2 / 10.9 | 12.8 / 13.4 / 11.7 | 12.7 / 13.3 / 11.1 | 12.6 / 13.2 / 10.8 | 11.9 / 12.0 / 10.0 |
  | 12529 neuropil | 4.0 / 4.5 / 4.2 | 7.5 / 7.6 / 8.5 | 6.5 / 6.8 / 7.5 | 6.0 / 6.5 / 6.9 | 7.1 / 7.6 / 7.9 |

  Part of the larger numbers is a shift shared by a whole side (the neuropil's signed median step goes from about 0
  to -5 to -9 greys), which new windows would set again. What no window removes, the spread of the boxes' steps
  about their median (far48): 3279 tissue 8.1 -> 7.7-10.7, resin 6.3 -> 8.0-11.4, neuropil 2.9 -> 3.5-4.6; 12529
  tissue 5.8 -> 4.6-5.0, resin 7.1 -> 3.5-4.5, neuropil 4.3 -> 3.2-4.3. So the keyframes do not change across the
  layout changes the way the steps do: at 3279 the pattern of the step grows, at 12529 it shrinks by about a fifth
  in tissue. Nowhere is the far tissue step halved. The other boundaries (mixed and tissue keyframes): the same or
  smaller, except 15378 (neuropil far150 2.2 -> 5.0-5.7 and far48 3.5 -> 3.8-5.1, tissue far150 3.1 -> 3.8-4.5,
  resin far150 2.6 -> 3.6 with W1000; W2000 has one keyframe in that segment and changes nothing there).
- Seams from the in-slice relations with the final's tile levels (median / p95 |step|): 1.17 / 4.29 -> 1.29-2.49 /
  7.6-8.1 (mixed), 3.9-4.1 / 15 (tissue only). Flicker unchanged (0.03 shared, 0.08 between tiles from the levels).
- Resin only (W1000): the resin's own drift drops (edge +24 -> +12, spread 7.0 -> 7.2), but in tissue it gives
  steps and drift far worse than any other (tissue drift spread 19.5, seams median 20): resin covers too little of
  each tile for a field.

**Result:** the window estimates follow a slow change, but on the tissue's terms: they remove the tissue's
edge-against-centre drift where the uniform resin beside it shows only a third to four fifths of that drift, so
they over-correct the resin at the field's edges (16-28 greys below the inner resin by the end of segment 2, where
the final has it 7-15 above), and they leave the
steps at the layout changes as large or larger (far tissue step 3279: 8.1 -> 8.0-9.7; 12529: 5.8 -> 8.4-9.8 with the
final's levels; the box pattern alone 8.1 -> 7.7-10.7 and 5.8 -> 4.6-5.0). With em-pipe's existing estimators the
shading cannot be told from the tissue's own slow change on windows of 500-2000 slices. Not built further: no
whole-run keyframes, no levels, no slabs. `pipeline/kfshading.py` (the estimator, with its tests) stays in em-pipe,
off by default and used by no other step; the code that would apply keyframes in intensity, zrelations, refstats
and render was written and tested but not merged.
