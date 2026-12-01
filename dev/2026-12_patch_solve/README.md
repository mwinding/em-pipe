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

## Design

- **Ties along z:** each patch of a tile against the same place in the next selected slice, from the preview
  thumbnails (128 nm) carried to the values intensity's in-slice patch relations are on (flat-field and patchgrid
  shape): every thumbnail pixel of the later slice is paired with the earlier slice's value at the same place of the
  aligned volume (render's tile transforms), pairs binned by the patch they fall in on each side, a robust line per
  bin (as the overlaps step's patch bins). Within a layout the tile is paired with itself.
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
  intensity's common window and reference smoothing do not restart at segment changes. refstats must be measured on
  the new scale (its digest includes the solution; intensity refuses statistics from another scale).
- **Off by default:** with `patchsolve.enabled: false` nothing is recorded in render's plan or refstats' digests,
  so existing volumes keep their plan digests (`tests/test_render.py`, `tests/test_patchsolve.py`,
  `scripts/digest_check.py` on the lab's final configs).

## How it was run (35h)

```
./run_pipeline.sh <35h patchsolve config> --steps patchsolve          # ties along z (array), then the solve
sbatch --dependency=afterok:<ties job> --cpus-per-task=8 --mem=96G slurm/patchsolve.sbatch <variant config> solve
sbatch dev/2026-12_resin_lines/scripts/tool.sbatch dev/2026-12_patch_solve/scripts/predict.py --final <final config> \
    --variant v1=<config> [...] --out <qc>/resin_lines/patch_solve/<name> --measured <qc>/resin_lines/steps_s3_g16
sbatch dev/2026-12_resin_lines/scripts/tool.sbatch dev/2026-12_patch_solve/scripts/digest_check.py \
    --unset render.voxel_size_nm --recorded-name <final configs>
```

## Unchanged while off (1 Dec 2026)

- The merged settings of the 35h and 37i final configs (plain and CLAHE) before and after the change differ only by
  the new `patchsolve` section (enabled: false).
- Their render plans: the digest the new code computes equals the one in each volume's render.json, once the two
  config changes made after those renders are undone for the check (`render.voxel_size_nm: 8`, added 1 Dec, and the
  volume name, as render.json records it: the volumes were renamed on 27 Nov); tiles.csv identical. Their refstats: every sampled slice current (286 of 286 for
  35h, 299 of 299 for 37i).
