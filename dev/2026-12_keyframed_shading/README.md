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
| `scripts/keyframe_check.py` | before building: the flat-field and shapes estimated with the existing estimators on windows of slices along z, per tile position (tissue and resin together, tissue only, resin only), how they change along z, their noise, and tissue against resin; writes keyframes for `predict.py --keyframes` |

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
