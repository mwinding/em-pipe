# render's own intensity correction on two 35h test slabs (Dec 2026)

Every brightness correction tried on 35h's layout-change steps so far (`dev/2026-12_patch_solve/`,
`dev/2026-12_keyframed_shading/`, `dev/2026-12_layout_relation/`) was em-pipe's own Python version of a method
read in Janelia's render. Here render itself, unmodified, corrects the two 256-slice test slabs of the patch
solve (slices 3151-3406 across the tile layout change at 3279, 12401-12656 across 12529). em-pipe then renders
the slabs with render's coefficients and everything else as the final volume, and the slabs are compared with the
final volume and the patch solve slabs.

| File | What |
|---|---|
| `scripts/setup_render.sbatch` | render, unmodified: the published render-ws + MongoDB image (by digest), a Maven/JDK 21 image, render cloned at the pinned commit and its clients built there |
| `scripts/export_tiles.py` | a slab's tiles as render reads them: decurtained and flat-fielded as em-pipe's render does, 8-bit through one fixed window, full resolution; render tile specs that place them as em-pipe does |
| `scripts/render_ic.sbatch` | one Slurm job: MongoDB and render-ws inside the job (127.0.0.1, free ports), render's own clients import the tile specs and run the intensity correction, the corrected tile specs written out, both servers stopped |
| `scripts/import_coefficients.py` | render's per-tile 8 x 8 coefficients as em-pipe patch maps (the patch solve's maps.npz format), for refstats, intensity and render |
| `scripts/slab_tables.py` | the final, the patch solve slab and the render slab side by side at a boundary: near, far48 and far96 steps (slab_profiles.py's measures), the ramp, flicker, seams, neuropil |
| `scripts/raw_follow.py` | how much of the raw tiles' slice-to-slice and slow level changes each rendered slab keeps |
| `scripts/test_*.py` | the tile spec places a tile as em-pipe does; render's maps carried to em-pipe's values give what render's filter gives; slab_tables' and raw_follow's measures on synthetic series |

render is GPL-2.0: it is run, never copied or vendored. References are by URL and commit:
https://github.com/saalfeldlab/render, branch `newsolver`, commit `75c63a18b911da345619e0262d1b5410c97a3ae1`
(3 Dec 2026, the branch head on 5 Dec 2026). `newsolver` is render's working branch: 2,257 commits ahead of
`master`, 17 behind.

## What render runs (read 5 Dec 2026 at that commit)

The entry point is `org.janelia.render.client.newsolver.DistributedIntensityCorrectionSolver` (render-ws-java-client;
the Spark client `spark.intensityadjust.IntensityCorrectionClient` hands the same blocks to Spark executors and
otherwise does the same). The older `intensityadjust.IntensityCorrectionClient` path was deprecated in July 2026.

- **Input.** A render stack: tile specs (image, size, transforms to the stack's world) in render-ws, which keeps
  them in MongoDB. The clients read tile specs over HTTP from render-ws and the images from disk; they write the
  result as a new stack, the same tile specs with one `LinearIntensityMap8BitFilter` each.
- **Blocks.** The stack is cut into blocks (`--blockSizeX/Y/Z`, at least one required, no default); blocks are solved
  apart and then joined by a translation per block and linear blending. One block here: the whole slab.
- **Pairs.** Every two tiles whose world bounding boxes overlap and whose z differ by a value in `--zDistance`
  (0 always included). So with `--zDistance 1` every tile is paired with the tiles of its own slice it overlaps and
  with every tile of the next slice it overlaps: itself within a tile layout, and across a layout change every
  new tile with every old tile it overlaps.
- **Pixel pairs.** Both tiles are rendered into the intersection of their bounding boxes at `--renderScale` (0.1;
  `--crossLayerRenderScale` for pairs across slices, by default the same): the tile's full-resolution image is
  loaded, downsampled by whole mipmap levels (level 3 for 0.1) and mapped through its transforms; values 0-255 are
  taken as 0-1 (16-bit images are not rescaled: render expects 8-bit). Each tile is cut into `--numCoefficients` x
  `--numCoefficients` (8 x 8) equal cells; the pixel pairs are sorted by the cell they fall in on each side.
- **Matches.** Per pair of cells, by default (`HistogramMatchFilter`) the two sides' values are sorted, matched by
  percentile (as many percentiles as pixel pairs, at least 100), a line fitted, and reduced to two matches at the lowest and highest value
  of the first side, weight 1 each, whatever the number of pixels (`--useRansacMatching`: a RANSAC line through
  the raw pairs instead; `--tetherCrossLayers`: only cross-slice matches where the values already agree).
- **Model.** Each cell has an affine map of its values, regularised as mpicbg's `InterpolatedAffineModel1D`: the
  affine fitted to its matches, interpolated 1 % (`--lambda1` 0.01) towards the best translation and then 1 %
  (`--lambda2` 0.01) towards no change. Neighbouring cells of a tile are tied by two matches (0 -> 0, 1 -> 1), as
  strong as one cell pair's data. One cell is held fixed: the one that already agrees best with its neighbours across
  tile edges (`--equilibrationWeight` > 0 would instead pull every cell's mean towards 0.5).
- **Solve.** mpicbg-style iterative relaxation (`IntensityTileOptimizer`): every tile's cells refitted to their
  matches in random order, at least `--maxPlateauWidth` (500) iterations, until the mean error is below
  `--maxAllowedError` (0.1) and no longer falling, at most `--maxIterations` (10,000).
- **Output.** Per tile `LinearIntensityMap8BitFilter` 8,8,2,a0,b0,...: value v (0-255) -> a v + 255 b per cell,
  bilinear between cell centres and held at the border.
- **Memory.** The matcher keeps, per tile pair being matched, 64 x 64 match arrays (p, q, weight, 8 bytes each), each
  as long as the pair's overlap in pixels at the render scale. A tile against itself in the next slice overlaps
  almost wholly: 35h's 3 x 3 tiles (8,833 x 8,626 px) need about 75 GB per pair, the 2 x 2 tiles of segment 2
  (13,875 x 12,751) about 175 GB and those of segment 3 (12,250 x 11,126) about 134 GB, for the few seconds the pair
  takes. The job therefore runs on a whole-memory node (1 TB, 4 pairs at a time).

## Settings, and where each value comes from

| Setting | Value | Source |
|---|---|---|
| `--zDistance` | 1 | the brief (slices tied, >= 1); render's FIB-SEM test (`render-ws-spark-client` `IntensityCorrectionClientTest`, a CellMap FIB-SEM stack) and its multi-SEM pipeline example (`msem_alignment_pipeline.json`) both use 1 |
| `--blockSizeZ` | 256 (one block, the whole slab) | required, no default; render's FIB-SEM test also solves its whole z range as one block |
| `--lambda1`, `--lambda2` | 0.01, 0.01 | render's defaults (`AffineIntensityCorrectionStrategy.DEFAULT_LAMBDA`), also in the multi-SEM example |
| `--renderScale`, `--crossLayerRenderScale` | 0.1, 0.1 | defaults (the second defaults to the first), also in the example |
| `--numCoefficients` | 8 | default (`AdjustBlock.DEFAULT_NUM_COEFFICIENTS`), also in the example |
| `--equilibrationWeight` | 0 | default (none), also in the example |
| matching | histogram percentiles | default (no `--useRansacMatching`, no `--tetherCrossLayers`) |
| `--maxAllowedError`, `--maxIterations`, `--maxPlateauWidth` | 0.1, 10,000, 500 | defaults |
| `--maxPixelCacheGb`, `--cacheRenderedTiles` | 1, off | defaults (speed and memory only) |
| `--threadsWorker`, `--threadsGlobal` | 4, 1 | threads only; the solve's random update order makes repeated runs differ slightly in any case |
| `--completeTargetStack` | on | the result stack marked complete, as in render's examples |
| client JVM | `-Xmx900g`, JDK 21 of the render-ws image | memory (above) |

## What render corrects, and how its result is applied

- **Its input: the same values the patch solve corrects.** The tiles as em-pipe's render has them just before the
  within-tile shape and the window: raw, decurtained (EsB swap and fills, as the final volume), divided by the
  tile position's flat-field. render's 8 x 8 maps per tile and slice then take over exactly what the patch solve took
  over: the patchgrid shapes and intensity's tile balance. Without the flat-field, render's maps would also have to
  carry the flat-field's fall-off, which the final and the patch solve slabs both have from em-pipe; without
  decurtaining the tiles would not be the final volume's.
- **8-bit.** render reads 0-255 (above), so the values go through one linear map for the whole slab, from em-pipe's
  fixed raw window (`render.intensity: false`): the 1st percentile of the tile slices' preview p0.5 to the 99th
  percentile of their p99.5 (z 3279: 26,253-40,286 raw, about 55 raw units per step, about 3 greys of the final's
  windows; under 0.1 % of a tile at 0 or 255). How Janelia turns its FIB-SEM data into 8-bit tiles was not looked
  up.
- **Geometry.** Each tile's transform is em-pipe's (align after stitch, as em-pipe's render places it), so render
  pairs the tiles that overlap in em-pipe's volume, at the places where they overlap there.
- **Applied by em-pipe.** render's per-cell (a, b) are carried to em-pipe's values (`import_coefficients.py`; exact,
  as the map is affine) and imported as patch maps: refstats and intensity measure and set the neuropil windows on
  render's scale over the slab, render applies flat-field, render's map and the window in one pass, then blending,
  canvas and pyramid as for the final volume. render's own renderer was not used: it would need render's whole
  rendering path (and its 8-bit output) instead of em-pipe's, so the slabs would differ from the final and the patch
  solve slabs in more than the brightness correction.
- **Windows.** Over the slab only, joined across the change as for the patch solve slabs (`patchsolve.join_windows`),
  so that what carries across the change is render's scale; the final volume's windows restart at each segment.

## Resources

Each slab was solved as one render job on one node, as one block (`--blockSizeZ 256`). Each job took most of a
large-memory node for 7-8 hours; that should not be repeated without asking first.

| Solve | Wall time | CPUs allocated | CPU use | Memory requested / used |
|---|---|---|---|---|
| 4-slice trial (65834633) | 6 min | 20 | 38 % | 500 GB / 449 GB |
| z 3279 (65834831) | 7 h 15 min | 70 | 40 % (203 CPU-hours) | 1.9 TB / 1.69 TB |
| z 12529 (65834832) | 8 h 30 min | 70 | 37 % (222 CPU-hours) | 1.9 TB / 1.69 TB |

- **CPUs.** 16 were asked for; Slurm gave 70 because the partition allows at most 28 GB per CPU (1.9 TB / 28 GB).
  render used 8 matching threads (`--threadsWorker 8`) plus the JVM's own threads, about 28 cores on average.
- **Why the memory.** Almost all of it is render's tile-pair matcher at the default scale (0.1) on 35h's large
  tiles: for every pair being matched it allocates 64 x 64 match arrays (p, q, weight; 8 bytes each), each as long as
  the pair's overlap in pixels at that scale, whether or not the cells overlap. A tile against itself in the next
  slice overlaps almost wholly: 762,000 pixels for a 3 x 3 tile, about 75 GB; 1.77 million for a 2 x 2 tile of
  segment 2, about 175 GB. With 8 pairs at a time that is up to 1.4 TB, plus what the garbage collector has not yet
  freed. The memory scales with the square of `--crossLayerRenderScale`: 0.05 would need a quarter (not tried; a
  change from render's defaults).
- **Time.** Matching took almost all of it; render's iterative solve took 40 s (z 3279) and 24 s (z 12529). z 3279:
  11,217 tile pairs, median 3.3 s per pair, 78 s at the 90th percentile, up to 217 s; z 12529 (all 2 x 2 tiles):
  4,850 pairs, median 10.7 s, 204 s at the 90th percentile, up to 506 s. The long ones are the pairs of a tile with
  itself in the next slice. With 8 pairs at a time a 2 x 2 tile's took 80-500 s, against 51-58 s with 2 at a time in
  the trial: the work seems bound by allocating and clearing the arrays (memory bandwidth), not by computing (not
  verified by profiling).

**How render's own tools split the work.** `DistributedIntensityCorrectionSolver` cuts the stack into blocks
(`--blockSizeZ`, and `--blockSizeX/Y`); with more than one block in z each block is grown to twice its size about its
centre, so neighbouring blocks overlap by half and every slice is solved in two blocks. Each block is solved on its
own (its matching and its iterative solve); then one translation per block is solved from the tiles the blocks
share (`GlobalSolver`, `SameTileMatchCreatorAffineIntensity`; read from the solver's setup, not in detail), and each
tile's coefficients are blended linearly between the blocks that hold it, weighted by distance from the block's z
ends. The Java client runs the blocks on
`--threadsGlobal` threads in one JVM; the Spark clients (`spark.newsolver.DistributedIntensityCorrectionBlockSolverClient`,
also a step of render's alignment pipeline, and `spark.intensityadjust.IntensityCorrectionClient`) hand one block to
each Spark task, so the blocks run on many nodes, and the driver does the global solve. Render has no mode that runs
blocks as separate Slurm array tasks and joins them afterwards (not found in the code; the block results are passed
in memory). On a Slurm cluster that means a Spark cluster started inside a multi-node Slurm job (not tried).

**A full 35h run that way (rough, not verified).** Blocking does not lower the memory per worker thread: a block
still matches whole tile pairs, so each matching thread needs about 75-175 GB at the default scale, and the CPUs
Slurm allocates follow the memory (28 GB per CPU). From the two slabs, a 1.9 TB node with 8 matching threads
takes about 8.5 h per 256 slices of 2 x 2 tiles (z 12529) and about 6 h per 256 slices of 3 x 3 tiles (from z 3279,
half of each). 35h has 17,689 slices (3,279 of 3 x 3 tiles, 14,410 of 2 x 2): about 560 node-hours for one pass
over every slice, and about twice that with render's overlapping z blocks, i.e. about 1,100 node-hours (about
80,000 allocated CPU-hours at 70 CPUs per node): for example 45 such nodes for about a day.
With `--crossLayerRenderScale 0.05` (a change from render's defaults) the matcher's memory and, if it is bound by
memory traffic as above, its time would fall roughly fourfold (not tried).

## How it was run (35h; commands with paths in the lab's job notes)

```
sbatch scripts/setup_render.sbatch RENDER_DIR                                     # images, clone, client build
sbatch --array 0-39 --cpus-per-task 4 --mem 48G ../2026-12_resin_lines/scripts/tool.sbatch \
    scripts/export_tiles.py --config <slab config> --out <work>/render_ic/z<b>   # tiles, tile specs, window
RENDER_IC_XMX=1700g sbatch --export=ALL --mem 1900G --cpus-per-task 16 scripts/render_ic.sbatch RENDER_DIR \
    <work>/render_ic/z<b> z<b> --zDistance 1 --blockSizeZ 256 --threadsWorker 8 --threadsGlobal 1
sbatch ../2026-12_resin_lines/scripts/tool.sbatch scripts/import_coefficients.py --config <slab config> \
    --export <work>/render_ic/z<b> --stack z<b> --setup RENDER_DIR/setup.json   # -> work/patchsolve/render_z<b>/
./run_pipeline.sh <slab config> --steps refstats,intensity                      # own outputs: render_z<b>
./run_pipeline.sh <slab config> --steps render,pyramid
```

- **Setup** (14 min): the server image `ghcr.io/janeliascicomp/render-ws-with-mongodb:1.0.9`, pulled by digest
  `sha256:f60e494c...`, built by Janelia on 4 Dec 2026 from the `newsolver` branch, whose head was 75c63a18 then and
  is now (the image keeps no git data, so that its render-ws is exactly 75c63a18 is not verified); Maven 3.9.9 with
  JDK 21 (`maven@sha256:4f991cd0...`) to build render-app and render-ws-java-client at 75c63a18, tests skipped as in
  render's Dockerfile. The clients run in the server image's JDK (Zulu 21.0.12).
- **Export**: 1,664 tile slices (z 3279; 167 GB) and 1,024 (z 12529; 150 GB), 15-50 s per tile; windows 26,253-
  40,286 and 26,446-40,347 raw; at 0 at most 0.02 % of a tile, at 255 on average 0.09 % and 0.27 %, at most 1.1 %
  and 2.8 % (resin-rich tiles).
- **render's job**: on a compute node, MongoDB and render-ws started from the image (Apptainer) on 127.0.0.1 with
  free ports, then render's `StackClient` (create), `ImportJsonClient` (the tile specs), `StackClient` (complete),
  `DistributedIntensityCorrectionSolver`, and the result read back with render-ws's `resolvedTiles` request. A
  4-slice trial across 3279 ran end to end in 6 min (a 2 x 2 tile against itself in the next slice: 51-58 s per
  pair, against 0.2-3 s for pairs that overlap in a strip; most likely the allocation of its match arrays, not
  verified).
- **Solves**: z 3279 7 h 15 min (11,217 tile pairs), z 12529 8 h 30 min (4,850); render's optimizer then took 40 s
  and 24 s and stopped by its default plateau test after about 500 iterations, at a mean error of 0.0095 and 0.0083
  of the 0-1 range (about 2 steps of the 8-bit tiles). Gains a p1/p50/p99: 0.928/0.997/1.028 and 0.947/0.990/1.007;
  offsets b: -0.066/-0.003/0.133 and -0.097/-0.004/0.160.
- **em-pipe**: neuropil statistics on render's scale from the slab's 6 sampled slices, levels, render (4 tasks, about
  1 h each) and pyramid, as the patch solve slabs.

## Results (5-6 Dec 2026; qc/resin_lines/render_intensity/)

```
bash <lab repo>/jobs/35h_render_intensity_measure.sh 3279|12529     # the jobs below, per slab
tools/zflicker.py (scale 3, 16 x 16 boxes; scale 0, 6 x 6 squares of 512 px; resin 200-254, tissue 60-195), on the
    final, the patch solve slab and the render slab in one run
dev/2026-12_patch_solve/scripts/slab_profiles.py, slab_seams.py; dev/2026-12_resin_lines/scripts/neuropil_split.py
tools/ortho_views.py (x-z, y-z and x-y at the patch solve slabs' places, plain and resin 190-250 stretched)
scripts/slab_tables.py -> tables_z<b>.md; scripts/raw_follow.py -> raw_follow_z<b>.csv
```

Median |step| over 64 nm boxes, greys, final -> patch solve slab -> render slab, on the boxes all three have (resin
56 and 23 boxes, tissue 189 and 197; so the final's and the patch solve's numbers differ a little from
`dev/2026-12_patch_solve/`'s). near: 32 slices either side; far48: slices 48-95; far96: slices 96-127, the farthest
a 256-slice slab holds (150-299 lies outside it).

| Boundary | Class | near | far48 | far96 |
|---|---|---|---|---|
| 3279 | tissue | 9.4 -> 3.4 -> 14.2 | 8.8 -> 7.5 -> 10.1 | 9.6 -> 8.2 -> 7.8 |
| 3279 | resin | 7.5 -> 3.5 -> 12.4 | 5.5 -> 5.8 -> 10.2 | 4.7 -> 5.6 -> 13.8 |
| 12529 | tissue | 5.2 -> 4.0 -> 11.7 | 5.7 -> 5.8 -> 7.4 | 5.8 -> 5.6 -> 10.3 |
| 12529 | resin | 17.0 -> 4.6 -> 25.0 | 18.5 -> 12.3 -> 7.3 | 19.6 -> 13.9 -> 36.0 |

- **The line at the boundary**: from the last slice before to the first after (scale 0, median over squares, signed
  by the final's far step): 3279 tissue 9.4 -> -0.3 -> -0.2, resin 8.9 -> -1.0 -> 1.0; 12529 tissue 5.1 -> 1.1 -> 1.1,
  resin 6.1 -> 1.4 -> -0.6. render removes the one-slice step, as the patch solve does.
- **Ramp**: the final steps within one 8-slice plane; the patch solve spreads its change over 50-83 slices (10-90 %,
  scale 3). The render slab has no ramp to measure: its profile across the boundary (`profiles_render_z<b>/`) moves
  by several greys from plane to plane over the whole slab. render's own correction (its maps: the slice-wide change
  at the reference value, median over tiles) reaches about 10-20 slices either side: at 3279 +270 raw units 2 slices
  before, -1,074 at the first slice after, -204 at +8, -135 at +16 (about 23 raw units per grey of the windows). The
  code reading had predicted a shorter ramp than the patch solve's; that holds for render's correction, but beyond
  it the slab is dominated by the wander below.
- **Flicker** (robust SD of the residual from a 9-plane running mean; shared by the plane / per box): single slices
  (scale 0), tissue 0.061 / 0.244 -> 0.049 / 0.198 -> 0.177 / 0.357 (3279) and 0.074 / 0.324 -> 0.058 / 0.304 ->
  0.307 / 0.491 (12529); resin shared 0.133 -> 0.145 -> 0.181 and 0.188 -> 0.119 -> 0.287. 8-slice planes (scale 3),
  tissue shared 0.12 -> 0.17 -> 1.33 and 0.13 -> 0.21 -> 2.35, resin 0.13 -> 0.17 -> 1.22 and 0.24 -> 0.33 -> 1.76:
  waves over tens of slices, ten times the final's.
- **The raw levels come through** (`raw_follow.py`; per slice, the slab's tissue level against the raw tiles'
  median tissue level, each side of the boundary apart): waves of about 10-60 slices: correlation with the raw level
  final -0.00 / 0.53, patch solve 0.13 / 0.11, render 0.68 / 0.73 (3279 / 12529), render's slope 1.6 / 1.1 greys per
  100 raw units (keeping the raw level fully would be about 4.3), robust SD 0.39 / 0.32 -> 0.49 / 0.41 -> 1.69 / 1.72
  greys; slice to slice: render 0.40 / 0.36, the others at most 0.12. The render slabs keep about a quarter to a third
  of the raw tiles' slow level changes, which the final's joint balance and the patch solve remove.
- **Seams** (`slab_seams.py`, median / p95 of |step| over seams, greys): 3279 before the change tissue 2.5 / 5.8 ->
  2.0 / 5.8 -> 2.0 / 6.0, resin 1.0 / 2.5 -> 0.5 / 2.0 -> 1.0 / 2.0; after it tissue 2.2 / 59.1 -> 2.0 / 65.1 ->
  2.0 / 69.3, resin 2.0 / 7.0 -> 1.0 / 2.0 -> 2.5 / 6.0. 12529 before tissue 1.0 / 30.5 -> 1.2 / 36.5 -> 2.5 / 36.0,
  resin 0.5 / 1.8 -> 1.0 / 1.5 -> 2.0 / 4.0; after tissue 2.0 / 6.8 -> 2.0 / 9.2 -> 3.0 / 8.8, resin 1.0 / 3.0 ->
  1.0 / 5.0 -> 2.0 / 5.0 (the measure's resolution is 0.5 greys; the large p95s are a few seams that read 30-70 in
  every volume, as before). render's seams are about as the final's, slightly worse in 12529's medians.
- **Neuropil** (`neuropil_split.py`, on the final's pixels; median |step| over boxes, signed median in brackets):
  3279 neuropil 3.7 (+2.6) -> 3.0 (+1.9) -> 21.3 (+21.3), other tissue 11.9 -> 4.1 -> 12.5, resin 11.6 -> 5.2 ->
  18.3 (-18.3); 12529 neuropil 4.8 (-0.4) -> 6.6 (+6.6) -> 13.2 (-4.9), other tissue 12.0 -> 5.3 -> 22.4, resin
  13.6 -> 4.6 -> 19.3. Controls 96 slices away, where nothing changes: final and patch solve at most 1.6, render
  1.8-15.9 (12529 +96: 11.7-15.9). At 3279 the render slab's tissue brightens and its resin darkens by over 20 greys
  in large parts of the field (`neuropil_render_z3279/render_maps.png`).
- **Neuropil standard** (intensity's QC at the slab's 6 sampled slices, on render's scale): 3279 median grey
  p5/p50/p95 135 / 150 / 158, width 124 / 132 / 140, at the change grey +1.8 and width -10.4; 12529 143 / 150 / 156,
  width 118 / 130 / 131, at the change +1.2 and +0.3 (the final over the whole run: 149.0-151.2 and 128.4-131.7).
  At 3279 part of the step is a contrast difference: on render's scale the neuropil's p5-p95 width falls from 3,174
  raw units (slice 3278) to 2,925 (3279) and 2,549 (3343); render's gains stay near 1, and the windows, joined
  across the change, pass that on. The final's windows, which restart at each segment, would take out its
  whole-field part (not rendered).
- **By eye** (x-z at full resolution at two of the places, plain and resin 190-250 stretched): at 3279 (y 20276) a
  faint line remains at the boundary in the render slab; at 12529 (y 2784) the render slab shows horizontal bands
  every few slices through the whole slab, plain in resin, a step at the boundary and another about 80-90
  slices later; the final shows its one sharp step and the patch solve its soft gradient.

**Result.** render's own intensity correction, unmodified with its defaults and slices tied (`--zDistance 1`),
removes the one-slice line at the layout change but leaves the step 16 or more slices away as large as the final's
or larger, and adds brightness waves along z of 1-2 greys (8-slice planes) that the final and the patch solve do
not have. On these two slabs it is worse than the final volume on the near and far steps (except resin at 12529's
far48), on flicker and in the neuropil, and it does not hold the neuropil standard as well.

Why, most likely (not verified):
- render pulls every cell's map 1 % towards no change at every update (`--lambda2` 0.01, besides 1 % towards a
  translation), so a correction carries only some 10-20 slices along z; 35h's raw tile levels move from slice to
  slice and in waves (robust SD of the waves 65-300 raw units, 3-13 greys, in these slabs), and render keeps a
  quarter to a third of them. em-pipe's joint balance and the patch solve tie the slices more strongly than they
  pull towards the raw levels.
- render's optimizer stops by its default plateau test (the error falling by less than 0.0001 of the 0-1 range per
  iteration) after about 500 iterations; an iterative relaxation along 256 slices converges slowest for slow
  changes, so the solution may not be converged.
- render weighs every pair of cells the same (two matches each, whatever the number of pixel pairs), within a slice
  and across slices alike.

What could be tried next, each the user's decision and each needing large-memory nodes (ask first): render with a
longer solve (`--maxPlateauWidth`, `--maxIterations`) or a weaker pull (`--lambda2`); `--crossLayerRenderScale 0.05`
to cut the matcher's memory about fourfold; the render slabs with the windows restarting at each segment
(`patchsolve.join_windows: false`), as the final's do (two more slab renders, ordinary nodes).

## Not render as-is (every deviation)

- **Input**: em-pipe's decurtained, flat-fielded tiles through one fixed linear 8-bit window (render reads 8-bit;
  Janelia's own conversion of FIB-SEM data to 8-bit was not looked up). Tile transforms are em-pipe's.
- **Server**: the published render-ws-with-mongodb image (built 4 Dec 2026 from `newsolver`, not rebuilt at
  75c63a18; that it is that commit is not verified), run with Apptainer instead of Docker, MongoDB and Jetty started
  directly (the image's start script edits /etc/mongod.conf, which a read-only image does not allow) on 127.0.0.1 and
  free ports; render-ws's database address set in its render-db.properties.
- **Clients**: built from source at 75c63a18 (no published client image was found), run in the server image's JDK.
- **Solve range**: each 256-slice slab as one block, not a whole stack in overlapping z blocks.
- **Applying the result**: em-pipe imports render's coefficients (exact, the maps are affine) and renders with them,
  on the float values, not on render's 8-bit output; render's cell centres (integer division) differ from em-pipe's
  by up to 7 px; then em-pipe's neuropil windows (over the slab, joined across the change), blending, canvas and
  pyramid. render's own renderer was not used.

## Unchanged while off

No em-pipe pipeline code was changed: the importer writes the patch solve's maps format, read only by configs with
`patchsolve.enabled` (the two slab configs). `../2026-12_patch_solve/scripts/digest_check.py --unset
render.voxel_size_nm --recorded-name` on the six final configs (35h, 37i, A1001; plain and CLAHE): every render
plan digest is the one in the volume's render.json (job of 5 Dec 2026).

## Outputs

- Volumes (final canvas, 5 scales, about 138 GB each): `<prefix>35h_test_render_z3279_8nm.ome.zarr` and
  `..._z12529_8nm.ome.zarr` in the 35h output folder (named in the slab configs); link files `qc/resin_lines/render_intensity/view_slab_z<b>.txt`
  (`tools/view_link.py --offset`, port 8000: final, patch solve, render, each also with resin 190-250).
- render's results: `work/render_ic/z<b>/` (tile specs, resolved tile specs of both stacks with the coefficients,
  export.json, solve_z<b>.json, the servers' logs); the imported maps `work/patchsolve/render_z<b>/` (maps.npz,
  solve.json, maps.png); statistics and levels `work/refstats|intensity/render_z<b>/`.
- The exported 8-bit tiles, `work/render_ic/z<b>/tiles/` (167 + 150 GB) and a 4-slice trial (2.6 GB), are only
  needed to run render again.
