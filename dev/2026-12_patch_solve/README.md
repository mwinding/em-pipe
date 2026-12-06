# Patch solve: per-slice patch maps tied along z and across layout changes (Dec 2026)

35h's final volume steps in brightness at its tile layout changes, in resin and in tissue (z 3279 and 12529: median
|step| over 64 nm boxes 8-14 greys, the largest 30-57), and the field's edges brighten by about 20 greys against
its centre over segment 2 (`dev/2026-12_resin_lines/`). The flat-field and the within-tile patch shapes are fixed
per tile layout, and the joint balance of tiles and slices (`intensity.balance_z_distance`) sets one gain and
offset per tile and slice, from tissue only, block by block. The step `pipeline/patchsolve.py` gives every tile's
8 x 8 patches a gain and offset in every slice and solves them over the whole run at once, as Janelia render's
intensity correction does with `--zDistance` (written from its description; no code taken).

| File | What |
|---|---|
| `scripts/predict.py` | the steps at block boundaries (resin and tissue per box), the drift over a segment, seam steps and flicker predicted from the preview thumbnails for the final volume's levels and for patch-solve variants, without rendering; validated against the steps measured in the final volume |
| `scripts/digest_check.py` | for existing configs: is the render plan digest the code computes now the one in the volume's render.json, and are the refstats current (the step must change nothing while it is off) |
| `scripts/tie_gains.py` | the gain the ties along z carry from slice to slice, by the bins' share of tissue, summed along each segment (found the bias of the first, interpolated pairing) |
| `scripts/slab_seams.py` | tile-seam steps in a rendered test slab against the final, read from both stored volumes at 32 nm on the same pixels (the seams placed by `tools/seam_steps.py`'s ownership render), and the tile corners for views |
| `scripts/slab_profiles.py` | step or ramp: per box, the change across a boundary near it (32 slices either side) and far from it (48-95 slices), and the median profile, in a slab and the final (from `tools/zflicker.py` on both) |
| `scripts/smears.py` | slow brightness and contrast unevenness of a patch-solve volume against the final away from tile overlaps, in resin and tissue: within-slice spread (5 um, and the 5-40 um band), the band along z at fixed places, the local gain of one volume against the other, maps, distance from the field's edge, autocorrelation, and x-z / y-z / x-y views of the difference |
| `scripts/seam_contrast.py` | the tissue contrast step across each tile seam in a patch-solve volume and in the final, each on its own (log ratio of the SD in strips either side, median along the seam), on control lines inside the tiles, and the two volumes' difference on the same pixels; neuropil and resin |

## Design

- **Ties along z:** each patch of a tile against the same place in the next selected slice, from the preview
  thumbnails (128 nm) carried to the values intensity's in-slice patch relations are on (flat-field and patchgrid
  shape): every thumbnail pixel of the later slice is paired with the earlier slice's pixel nearest to the same place
  of the aligned volume (render's tile transforms), pairs binned by the patch they fall in on each side, a robust
  line per bin (as the overlaps step's patch bins). Within a layout the tile is paired with itself. Nearest, not
  interpolated: the first version resampled the earlier slice bilinearly, which blurs it at sub-pixel shifts, and
  every tie's gain came out too high (below).
- **Resin:** included, as in the overlaps' bins. Plain resin is uniform material: a mostly-resin bin pins the
  brightness (offset) of its patch from slice to slice and, having little contrast, hardly its gain (the gain
  weight falls with the bin's contrast-to-noise as in patchgrid). The existing z-ties used tissue only, so resin
  patches were tied along z only through their tile's tissue. `patchsolve.resin_weight` scales a bin by its share of
  pairs off the tissue (1: the same weight as tissue).
- **Across layout changes:** the last slice before a change and the first after are paired by aligned position
  like any two slices, but every tile of the new layout with every tile of the old one whose footprint overlaps it,
  so patches of differently sized and placed tiles are tied where they image the same place. Render's (now
  deprecated) `IntensityMatcher` on the `newsolver` branch pairs tiles in the same way by their world bounding
  boxes, within and across layers, and matches pixel pairs at the same world place per pair of cells (read 1 Dec
  2026; its successor in `newsolver.solvers.intensity` not read).
- **Solve:** c = G (u - R) + R + C per patch and slice; log gains first, then offsets given the gains, as the joint
  balance. In-slice patch bins (weight sqrt(n)), ties along z (0.1 of the median in-slice weight), ties across
  layout changes (the same, times `cross_weight`), weak equality of neighbouring patches (`smooth` 0.01: at
  patchgrid's 1.0, the smoothness held the maps flat against real shading differences and in a synthetic test the
  step at the layout change grew instead of going; render ties neighbouring cells with 0.1 of a point match), and
  pulls towards no change of each tile slice's mean (`prior`) and of each patch's deviation from it
  (`shape_prior`), relative to a z tie. Every relation links one slice or two consecutive slices, so the normal
  matrix is block tridiagonal over the slices and is solved exactly by block elimination along z.
- **Use:** per (z, tile) the maps are composed with the patchgrid shape and split into a shape on the flat-fielded
  raw (mean 1 and 0) and the tile's gain and offset: intensity takes the tile levels in place of its balance, render
  and refstats the per-slice shape in place of the per-segment one. The scale is continuous over the whole run, so
  with `patchsolve.join_windows` (the default) intensity's common window and reference smoothing do not restart at
  segment changes. refstats must be measured on the new scale (its digest includes the solution; intensity refuses
  statistics from another scale).
- **Off by default:** with `patchsolve.enabled: false` nothing is recorded in render's plan or refstats' digests,
  so existing volumes keep their plan digests (`tests/test_render.py`, `tests/test_patchsolve.py`,
  `scripts/digest_check.py` on the lab's final configs).

## How it was run (35h)

```
./run_pipeline.sh <35h patchsolve config> --steps patchsolve,refstats,intensity   # ties, solve, statistics, levels
sbatch --dependency=afterok:<ties job> --cpus-per-task=8 --mem=96G slurm/patchsolve.sbatch <variant config> solve
sbatch dev/2026-12_resin_lines/scripts/tool.sbatch dev/2026-12_patch_solve/scripts/predict.py --final <final config> \
    --variant v1=<config> [...] [--work-levels] [--fixed-window] --out <qc>/resin_lines/patch_solve/<name> \
    --measured <qc>/resin_lines/steps_s3_g16
sbatch dev/2026-12_resin_lines/scripts/tool.sbatch dev/2026-12_patch_solve/scripts/tie_gains.py <config> <out>
sbatch dev/2026-12_resin_lines/scripts/tool.sbatch dev/2026-12_patch_solve/scripts/digest_check.py \
    --unset render.voxel_size_nm --recorded-name <final configs>
```

## The prediction checked against the final volume

`predict.py` on the final config alone (`qc/resin_lines/patch_solve/final_only/`), against the steps
`dev/2026-12_resin_lines/scripts/resin_steps.py` measured in the rendered final volume (64 nm, 16 x 16 boxes):

| Boundary | Boxes resin / tissue | Correlation per box, resin / tissue | Median abs step measured / predicted, resin | Same, tissue |
|---|---|---|---|---|
| 828 | 91 / 191 | 0.997 / 0.997 | 2.82 / 2.70 | 3.53 / 3.66 |
| 3279 | 66 / 196 | 0.998 / 0.997 | 8.94 / 9.03 | 8.79 / 9.36 |
| 12529 | 23 / 186 | 0.997 / 0.999 | 12.01 / 12.11 | 5.47 / 5.79 |
| 13771 | 22 / 166 | 0.988 / 0.992 | 0.83 / 0.88 | 1.41 / 1.35 |
| 15378 | 23 / 122 | 0.999 / 0.996 | 3.19 / 3.22 | 2.24 / 2.32 |
| 15057 (restart) | 27 / 160 | 0.927 / 0.974 | 2.30 / 2.56 | 1.08 / 1.21 |
| 17670 (restart) | 92 / 82 | 0.769 / 0.945 | 3.75 / 4.71 | 0.93 / 0.86 |

Drift over segment 2 (last minus first 400 slices, per box): correlation 0.991 (resin, 32 boxes) and 0.996 (tissue,
208 boxes); median measured / predicted 17.0 / 18.5 (resin) and 11.4 / 11.6 (tissue). The thumbnails, flat-field,
shapes, windows and render's placement therefore account for the steps and the drift the final volume shows,
and the same prediction is used for the variants.

## 35h: the solve

Ties along z: 182 chunks over a 40-task array, the longest task 14.4 min, at most 1.8 GB; 5,575,707 tie bins
(about 4,400-10,000 thumbnail pixel pairs each, residual rms 60-80 raw units, about a fifth of them mostly resin)
and 5,014 across the five layout changes. Solve: 87,151 tile slices x 64 patches (5.6 million unknowns per stage)
from 1,122,990 in-slice bins and those ties, 2.1-2.5 min for the two stages, about 3 min in all, 20.5 GB peak
(8 CPUs). Mismatch at the relations' centres (robust SD, raw units; about 19 raw units per grey), no maps / solved:
in-slice 1699 / 0.15, along z 155 / 1.7, across layout changes 618 / 16 (v1, first round). refstats on a variant's
scale: 60 tasks, the longest 18 min, at most 9.4 GB.

## First round: ties paired by interpolation (1 Dec 2026)

Variants, all on the same ties (`prior` the tile levels' pull, `shape_prior` the within-tile maps'):
v1 0.01 / 0.01 (the defaults); v2 0.01 / 0.001; v3 0.01 / 0.0001; v4 0.001 / 0.001; v5 0.0001 / 0.0001
(numerically unstable: mismatches of 1e16, now refused by the solve); v6 as v1 with `resin_weight` 0;
v1r and v1rn: v1's solution with the windows placed from the neuropil (`reference.brightness: reference`),
v1rn also without adaptive smoothing; v1s and v4s: v1's and v4's solutions with the windows restarting at segment
changes (`patchsolve.join_windows: false`). v1, v2 and v3 differ by at most 22 raw units in the within-tile maps
(median 4): the within-tile prior hardly matters, the ties set the maps. Outputs: qc/resin_lines/patch_solve/
v1_v2_v3, windows, v4_v6, segment_windows.

Median |step| over 64 nm boxes, greys, resin / tissue (32 slices either side; v2 and v3 within 0.1 of v1):

| Boundary | Final | v1 |
|---|---|---|
| 828 (layout, 3x3) | 2.7 / 3.7 | 1.9 / 1.8 |
| 3279 (3x3 to 2x2) | 9.0 / 9.4 (p95 18 / 20) | 2.8 / 2.8 (p95 7 / 11) |
| 12529 (layout) | 12.1 / 5.8 (p95 31 / 26) | 3.1 / 4.9 (p95 11 / 13) |
| 13771 (layout) | 0.9 / 1.4 | 3.3 / 1.8 |
| 15378 (layout) | 3.2 / 2.3 | 3.4 / 1.9 |
| 15057 (restart) | 2.6 / 1.2 | 7.0 / 2.4 |
| 17670 (restart) | 4.7 / 0.9 | 4.3 / 2.5 |

- Drift over segment 2 (median over boxes, last minus first 400 slices): resin 18.4 -> 22.1, tissue 11.6 -> 10.8
  (p10-p90 resin 6.9 to 25.6 -> -3.6 to 32.1): not removed.
- Seam steps predicted from the in-slice relations (median / p95 of |step|): 1.17 / 4.29 -> 0.02 / 1.37 greys (the
  solve fits the same relations, so this shows the maps keep the tiles matched, not an independent measure).
- Flicker, from the levels over the whole run (each tile's tissue median in its window, against a 9-slice running
  mean): shared by the slice 0.033 -> 0.023 greys, between tiles 0.082 -> 0.034; from the predicted boxes in the
  128 slices around each boundary, at most 0.10 greys shared and 0.11 per box (final 0.11 and 0.18).
- Neuropil standard with the predicted statistics: median grey p5 / p50 / p95 147.9 / 150.0 / 152.1, p5-p95 width
  116.6 / 130.0 / 143.6.
- At the layout changes 3279 and 12529 the solve takes out most of the step; what is left at 12529 and the new steps
  at 13771 and at the restarts go opposite ways in resin and tissue (e.g. 15057: resin -7.0, tissue +0.9): a change of
  contrast.
- On each version's own scale through one fixed window (`--fixed-window`, no window changes along z), median |step|
  in tissue: v1 2.3 (828), 3.3 (3279), 4.7 (12529), 1.5-2.2 elsewhere; v4 3.1 (3279), 2.9 (12529), 0.06-0.9 elsewhere.
- Windows placed from the neuropil (v1r, v1rn) or restarting at segment changes (v1s, v4s) were worse than v1's
  (e.g. 12529 resin 9-11 greys; v1s at 3279 resin -10 uniformly).
- The cause of the contrast changes: refstats measured on v1's and v4's scales (not predicted) gave neuropil p5-p95
  widths of 116.6-143.6 and 106.7-144.4 greys at p5-p95 of the sampled slices (the final: 128.4-131.7), the same as
  the predicted statistics had shown: the gains wander along z. `tie_gains.py` showed why: every tie carried a gain of
  about +0.7 % per slice pair in tissue bins (0.58-0.89 % per segment; resin bins 0.3-1.4 %), because the earlier
  slice was resampled bilinearly onto the later one's pixels, which blurs it at sub-pixel shifts and lowers its
  spread. A constant bias cancels inside a long run of ties, but its variations (content, layout changes, restarts,
  the run's ends) became gain changes over ~1 / prior slices. Fixed by pairing each pixel with the nearest one
  (`tests/test_patchsolve.py`: a 0.4 px shift leaves the gains at 1; the interpolated pairing gave +3 % on that
  texture); the ties are measured again.

## Second round: ties paired by nearest pixel (2 Dec 2026; qc/resin_lines/patch_solve/nearest/)

New ties (182 chunks, as before); `tie_gains.py` on them (qc/resin_lines/patch_solve/tie_gains_nearest/): tissue
bins +0.05 to +0.08 % per slice pair (was +0.6 to +0.9 %), mixed bins within +-0.04 %, resin -0.15 to +0.02 %.
v1 (prior 0.01) and v4 (prior 0.001) solved again (2 min each; mismatch along z 1.3 and 0.9 raw units, across
layout changes 13.5 and 11.5), refstats measured on each scale (not predicted) and levels set from them, then
`predict.py --work-levels --fixed-window`.

Neuropil standard (intensity's reference QC, sampled slices): v1 median grey p5-p95 148.2-151.8, width 128.0-132.0
(99.3 % within 5 % of 130); v4 148.7-151.3 and 128.1-132.0 (100 %); the final 149.0-151.2 and 128.4-131.7 (99.6 %).
Neuropil steps across the segment changes (QC, 300 slices either side), grey / width: v4 at most 2.7 / 1.2 greys
(12529: +2.7 / -0.2); v1 up to 2.6 / -4.4 (3279); the final at most 0.6 / 0.9 (it sets each segment's window apart).

Median |step| over 64 nm boxes, greys, resin / tissue (32 slices either side; p95 of |step| in brackets):

| Boundary | Final | v1 | v4 |
|---|---|---|---|
| 828 (layout, 3x3) | 2.7 / 3.7 (9.7 / 11.5) | 2.0 / 1.8 (6.8 / 7.0) | 1.8 / 1.9 (6.6 / 7.0) |
| 3279 (3x3 to 2x2) | 9.0 / 9.4 (18.1 / 20.0) | 2.9 / 3.4 (8.9 / 8.9) | 4.6 / 3.4 (8.9 / 9.2) |
| 12529 (layout) | 12.1 / 5.8 (30.9 / 25.8) | 2.9 / 4.8 (12.2 / 13.3) | 4.3 / 4.1 (13.5 / 13.0) |
| 13771 (layout) | 0.9 / 1.4 (3.4 / 4.7) | 1.2 / 1.2 (2.7 / 4.2) | 1.0 / 1.4 (3.5 / 4.5) |
| 15378 (layout) | 3.2 / 2.3 (15.3 / 8.8) | 2.1 / 2.0 (12.9 / 8.4) | 2.3 / 1.7 (12.9 / 8.2) |
| 15057 (restart) | 2.6 / 1.2 (4.1 / 5.0) | 0.9 / 0.8 (1.6 / 2.3) | 1.0 / 0.6 (1.9 / 2.4) |
| 17670 (restart) | 4.7 / 0.9 (6.2 / 2.8) | 0.8 / 0.6 (2.8 / 2.8) | 0.5 / 0.4 (1.1 / 1.2) |

- Largest box: lower than the final's everywhere except 13771 (resin / tissue 4.2 / 7.8 -> v1 5.9 / 9.9, v4
  3.9 / 9.6) and 15378 in resin (16.4 -> 18.3, 17.5).
- Maps (maps.png): the final's left-right pattern at 3279 (about +-15-20 greys) is mostly gone; at 12529 the dark field
  edges are much reduced and a weaker pattern of up to about +-10 greys in tissue remains.
- Drift over segment 2 (median over boxes): resin 18.4 -> 18.7 (v1), 18.2 (v4); tissue 11.6 -> 11.1, 11.2: unchanged.
  The ties along z keep slow changes (as intended: slow content and real changes cannot be told from slow drift by
  ties between neighbouring slices), and the windows follow the neuropil over 2001 slices.
- Seam steps from the in-slice relations (median / p95 / largest |step|): 1.17 / 4.29 / 11.3 -> 0.02 / 1.40 / 4.8
  (v1, v4 alike; fitted from the same relations, so not an independent measure).
- Flicker: from the levels over the whole run (tissue median in its window against a 9-slice running mean), shared by
  the slice 0.033 -> 0.018 greys, between tiles 0.082 -> 0.030 (v1, v4 alike); from the predicted boxes in the 128
  slices around each boundary, shared by the slice at most 0.105 -> 0.029 (resin) and 0.035 -> 0.010 (tissue), per box
  at most 0.184 -> 0.087.
- On each scale through one fixed window (no window changes), tissue median |step| v4: 2.1 (828), 3.2 (3279), 4.6
  (12529), 0.35-1.7 elsewhere.
- Chosen for the test slabs: v4 (its config in the lab's 35h configs): both variants cut the big
  steps and leave no boundary, seam or flicker measure worse in the median; v4 keeps the neuropil's contrast
  continuous at the layout changes (QC steps at most 1.2 greys, v1 -4.4 at 3279), has the smaller changes at 13771
  and the restarts, and holds the standard as the final does. The code defaults stay at 0.01 (prior 0.0001 was
  numerically unstable on 35h; 0.001 was not).

## The test slabs, rendered (2 Dec 2026; qc/resin_lines/patch_solve/slabs/)

Variant v4, 256 slices across each of the layout changes 3279 and 12529 (slices 3151-3406 and 12401-12656), on the
final volume's canvas. Read-only comparisons with the final:

```
old_vs_final.py align|measure --final <final> --old <slab> --boundary <b - 96> --boundary <b> --boundary <b + 96> \
    --z-guess -<z0> --z-search 4 --align-gap 24 --view-planes 16 --old-label slab --out <slabs>/old_vs_final_z<b>
neuropil_split.py --config <final config> --volume <final> --boundary <b> --control-offset 96 --control-offset -96 \
    --label final --second slab=<slab> --second-dz -<z0> --out <slabs>/neuropil_z<b>
tools/zflicker.py --scale 0 --grid 6 --box-px 512 --min-frac 0.25 --grey-range resin:200:254 \
    --grey-range tissue:60:195 --z-range final=<z0>:<z0 + 255> final=<final> slab=<slab>     # and --scale 3 --grid 16
slab_profiles.py --zflicker <slabs>/zflicker_s3_z<b> --boundary-plane 16 --z0 <z0> --out <slabs>/profiles_z<b>
slab_seams.py --config <final config> --final <final> --slab <slab> --slab-z0 <z0> --boundary <b> \
    --planes 2,10,20,29,34,44,54,61 --out <slabs>/seams_z<b>
tools/ortho_views.py <spec with "z_offset": z0 for the slab> <slabs>/views_z<b>_{s2,s0,corners}
```

- **Same geometry:** at all 12 places (each boundary and the two controls, either side) the slab's slice is the
  final's slice minus z0 exactly (ncc 0.999 at 8 nm, the next slice 0.05-0.32), no x-y shift, none in the
  quadrants. (The first run found no match at 2 of them: the scale-0 search took its x-y offset from a slice one
  off; `old_vs_final.py` now registers every candidate slice on its own.)
- **Steps at the boundary, 32 slices either side** (median |step| over 64 nm boxes, greys; p95 in brackets; each
  volume's own grey ranges, as the prediction):

| | 3279 final | predicted v4 | slab | 12529 final | predicted v4 | slab |
|---|---|---|---|---|---|---|
| resin | 8.9 (18.2) | 4.6 (8.9) | 4.4 (9.7) | 12.0 (29.3) | 4.3 (13.5) | 4.1 (12.5) |
| tissue | 8.7 (20.0) | 3.4 (9.2) | 3.3 (9.1) | 5.5 (24.9) | 4.1 (13.0) | 3.9 (12.8) |

  On the final's pixels (classes from the final, the same pixels in both; `neuropil_split.py`, boxes with 10 % of the
  class): neuropil 3.7 -> 3.0 (3279) and 4.8 -> 6.6 (12529: signed median -0.4 -> +6.6, a uniform brightening of
  the neuropil where the final's steps went both ways); other tissue 11.9 -> 4.1 and 12.0 -> 5.3; resin 11.6 -> 5.2
  and 13.6 -> 4.6. Controls 96 slices before and after each boundary: at most 1.6 greys in both volumes and every
  class.
- **The change is spread, not removed** (`profiles_z<b>/profiles.png`): the final's change is a step from one slice
  to the next; the slab's is a ramp over about 100-150 slices around the boundary (3279: from about 3200 to 3310;
  12529: from about 12450, in tissue to about 12600, in resin still rising at the slab's end, with a step of about
  2.5 greys at the boundary itself). Between the slices
  48-95 before and 48-95 after the boundary (median |change| over boxes) the slab changes nearly as much as the
  final, in the same direction: 3279 resin 7.8 -> 7.5, tissue 8.1 -> 6.9; 12529 resin 12.3 -> 8.7, tissue 5.8 ->
  5.8. The 32-slice measure (and the prediction, which uses it) sees only the part of the ramp inside its windows.
- **Seams** (`slab_seams.py`, 8 planes of 4 slices per slab, median / p95 of |step| over seams): 3279 before
  resin 1.0 / 2.5 -> 0.5 / 2.0, tissue 2.5 / 5.8 -> 2.0 / 5.8; after resin 2.0 / 7.1 -> 1.0 / 2.0, tissue 2.3 -> 2.0;
  12529 medians 0.5-2 in both, p95 after the boundary resin 3.0 -> 5.0, tissue 6.8 -> 9.3 (the measure's
  resolution is 0.5 greys; a few seams read 30-65 in both volumes, not looked into).
- **Flicker** (slice level: 6 x 6 squares of 512 px at 8 nm through the 256 slices, robust SD of the residual from a
  9-slice running mean): 3279 resin shared / own 0.13 / 0.31 -> 0.15 / 0.34, tissue 0.06 / 0.24 -> 0.05 / 0.20;
  12529 resin 0.19 / 0.40 -> 0.12 / 0.24, tissue 0.07 / 0.32 -> 0.06 / 0.30. No new flicker.
- **By eye** (x-z and y-z at the places of the earlier views, whole width at 32 nm and 2048 px at 8 nm through all
  256 slices; x-y of the whole plane at 32 nm and 16 um at tile corners; as stored and resin 190-250 stretched): the
  sharp line at the boundary is gone in tissue and resin; stretched, the resin shows a soft gradient over the
  slices around it instead. Tile seams and corners in plain resin are much fainter than in the final (3x3 corner at
  3233, 2x2 corner at 3329). No 8 x 8 patch grid, block edges, halos at tissue edges or slice stripes; at the first
  slice after 3279, stretched, the resin shows broad soft brightness differences of a few greys across the field.
- **Links:** qc/resin_lines/patch_solve/view_slab_z<b>.txt (`tools/view_link.py --offset`: the slab placed at its
  slices; layers final, the slab, and both with resin 190-250, opening at the boundary).

## Smears in the half volume (5 Dec 2026; qc/resin_lines/patch_solve/half/smears/)

The half volume (z 3151-12656, variant v4) against the final, at 128 nm (594 planes; the final interpolated along z
to the half volume's planes), resin taken 2 um clear of tissue and of the tile overlaps:

```
smears.py --config <final config> --final <final> --patch <half volume> --patch-z0 3151 --boundary 3279 \
    --boundary 12529 --xy-z 3400,3579,7904,12429 --out <qc>/resin_lines/patch_solve/half/smears
smears.py ... --z-sigma 600 --near 600 --xz-y "" --yz-x "" --xy-z "" --out <qc>/.../smears/zsigma600
```

Away from the layout changes (more than 300 slices; 540 planes), final / patch solve (median plane, p95 plane):

| Measure | Final | Patch solve |
|---|---|---|
| resin, within-slice p5-p95 smoothed 5 um | 27.8 / 36.4 | 28.6 / 38.1 (higher in 65 % of planes) |
| resin, the same in the 5-40 um band | 16.0 / 21.4 | 16.4 / 21.9 (higher in 69 %) |
| resin, SD along z at fixed places, minus a Gaussian of 150 slices (keeps changes shorter than about 800 slices; median / p95 place) | 0.35 / 0.73 | 0.46 / 0.71 (higher at 74 %) |
| resin, the same minus a Gaussian of 600 slices (shorter than about 3200 slices) | 0.53 / 0.94 | 0.80 / 1.34 (higher at 80 %) |
| resin within 10 um of the field's edge, mean abs deviation | 8.9 | 9.7 |

- The difference (patch solve - final), within-slice p5-p95 at 5 um: resin 3.7 (p95 6.9), tissue 5.6 (9.8); 5-40 um
  band 1.7 (3.0) and 2.9 (4.3). Local gain of the patch solve against the final in tissue (5 um windows): p5-p95 6.4 %
  (p95 plane 14.8 %), 10-19 % over z ~5300-7900 and ~10800-12500; tile by tile in the maps (which volume carries it
  is not known yet).
- What the difference looks like: smooth, tile-scale areas of 3-8 greys, 15-50 um wide, strongest along the tile
  seams (a ramp over one to three patches on one side of a seam) and at the field's edges, and changing along z in
  bands of about 500-1500 slices, independently per tile. They do not follow the 8 x 8 patch grid (resin
  autocorrelation half width 17 um against a patch spacing of 12.8-13.9 um, no negative lobe).
- Near z 3279 (to 300 slices after it) the patch solve is the more even: 5-40 um band 15.3 against 15.9 (lower in 26
  of 27 planes), along z 1.37 against 1.50. The darker resin after 3279 seen in the earlier views is in the
  difference: about 2-3 greys over the whole slice from 3279 to ~6000 (5-6 at ~5700-5900, tissue 1-4), and 4-7 greys
  more over one tile and the four-tile corner at 3579 (views/xy_z3579.png).

## Contrast steps at the tile seams, each volume on its own (6 Dec 2026; qc/resin_lines/patch_solve/half/seam_contrast/)

The smears check found that the tissue contrast of the half volume against the final changes tile by tile, but a
ratio cannot say which volume carries it. `seam_contrast.py` measures each volume on its own at the tile seams: at
32 nm (scale 2) every 16 slices (593 planes; planes holding slices of both sides of 3279 or 12529 left out), the seams
from the ownership render of the final's plan (the render blends cut: no blend zone), strips 0.2-1.6 um either side,
1 um stretches along the seam; per stretch the SD of the tissue greys on each side, the step c = log(SD second tile /
SD first tile); per seam and plane the median over the stretches. Control: the same across lines inside each tile,
3.2 um from the seam and parallel to it. Both volumes are measured on the same pixels, so the tissue content's part of
c is the same in both and cancels in their difference (patch solve - final: the step of their contrast ratio).

```
sbatch --array=0-37 --mem=24G dev/2026-12_resin_lines/scripts/tool.sbatch dev/2026-12_patch_solve/scripts/seam_contrast.py \
    measure --config <final config> --final <final> --patch <half volume> --patch-z0 3151 --boundary 3279 \
    --boundary 12529 --every 4 --neuropil --out <qc>/resin_lines/patch_solve/half/seam_contrast
seam_contrast.py summarise --zone-edges 3151,3279,5300,7900,10800,12529,12657 --flagged 5300:7900 \
    --flagged 10800:12500 --boundary 3279 --boundary 12529 --out <qc>/.../seam_contrast
```

38 tasks of 16 planes, about 8 s a plane, at most 7 GB. 100 |c| (about %), tissue, over seam-planes (median / p95);
blocks: the median over the 16 planes of one task (256 slices) per seam:

| Zone (z) | Seam-planes | Final | Patch solve | Control lines, final | Patch - final | Blocks, final / patch | Blocks where the patch solve's step is the smaller |
|---|---|---|---|---|---|---|---|
| all | 2379 | 4.5 / 19.1 | 4.3 / 18.9 | 3.5-4.0 / 17-18 | 0.64 / 2.8 | 3.5 / 2.9 | 59 % |
| 3151-3278 (3x3) | 88 | 4.6 / 13.1 | 4.2 / 12.8 | 4.5-4.8 | 0.49 / 1.3 | 3.7 / 3.2 | 55 % |
| 3279-5299 | 508 | 4.3 / 17.3 | 4.2 / 16.6 | 4.0-4.8 | 0.77 / 3.0 | 3.7 / 2.9 | 66 % |
| 5300-7899 | 615 | 4.4 / 21.9 | 4.2 / 24.4 | 3.8-4.4 | 0.96 / 4.2 | 3.4 / 2.1 | 63 % |
| 7900-10799 | 708 | 4.7 / 17.9 | 4.6 / 17.9 | 3.3-3.4 | 0.50 / 1.9 | 3.6 / 3.4 | 58 % |
| 10800-12528 | 432 | 4.3 / 23.8 | 4.5 / 23.2 | 3.1-3.6 | 0.48 / 1.8 | 2.3 / 2.6 | 50 % |
| 12529-12656 | 28 | 5.5 / 12.6 | 4.9 / 13.4 | 2.1-3.6 | 0.78 / 2.1 | 6.8 / 5.2 | 75 % |

- In both volumes the seam steps are hardly larger than on the control lines without a seam: the tissue content sets
  them (the large excursions, e.g. -40 % at seam 1-0|1-1 near z 6100, are the same in both volumes; that seam has
  few tissue stretches). Neither volume has contrast steps at the seams that stand out from the content.
- On the same pixels the two volumes' seam contrast differs by a median 0.64 % (p95 2.8 %), against 0.25 % on the
  control lines, smoothly along z: up to 3-4 % at seam 0-0|0-1 over z ~6200-7600, about 2 % at 1-0|1-1 over
  ~6300-7000, +3 % at 0-0|0-1 near 4000 (seam_contrast.png, bottom). The difference is largest in the zone the smears
  check flagged first (5300-7899: 0.96 / 4.2) but not in the second (10800-12528: 0.48 / 1.8, as 7900-10799). It is
  far smaller than the smears' within-slice spread of the local gain (6.4 %, 10-19 % in those zones), so most of the
  tile-by-tile contrast ratio lies inside the tiles, not as steps at the seams. Inside a tile there is no seam to
  compare across, so this measure cannot say which volume carries that part.
- Where the volumes differ most (seam 0-0|0-1, z ~6000-7600), the final's step is +4 to +10 % and the patch solve's
  0 to +5 %: the patch solve takes out part of a step in the final there (inferred: the content's share of the
  final's step is not known, only that it is the same in both). Over all seam blocks the patch solve's step is the
  smaller in 59 % (median |patch| - |final| -0.25 points): a slight lean, not a clear difference.
- Neuropil only (tissue inside the refmask): seams 4.0 / 3.9 (final / patch solve), patch - final 0.89; in
  5300-7899 4.7 / 3.7, in 10800-12528 3.9 / 4.1 (blocks 1.6 / 2.5).
- Resin (SD of the resin greys, mostly noise at 32 nm, either side; resin at seams lies at the field's edges): seams
  3.0 / 3.6 (p95 8.3 / 9.7), control lines about 1 %; the patch solve's step is the smaller in only 29 % of blocks
  (3279-5299: 15 %, 10800-12528: 11 %). The patch solve may step more in gain where the seams meet the plain resin at
  the field's edges, in line with the smears there; not checked further (the resin SD at 32 nm is a few greys, so
  8-bit rounding and clipping near 255 can enter).

## Unchanged while off (1 Dec 2026)

- The merged settings of the 35h and 37i final configs (plain and CLAHE) before and after the change differ only by
  the new `patchsolve` section (enabled: false).
- Their render plans: the digest the new code computes equals the one in each volume's render.json, once the two
  config changes made after those renders are undone for the check (`render.voxel_size_nm: 8`, added 1 Dec, and the
  volume name, as render.json records it: the volumes were renamed on 27 Nov); tiles.csv identical. Their refstats: every sampled slice current (286 of 286 for
  35h, 299 of 299 for 37i).
