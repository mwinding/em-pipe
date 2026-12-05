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
| `scripts/test_render_intensity.py` | the tile spec places a tile as em-pipe does; render's maps carried to em-pipe's values give what render's filter gives |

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

Each slab was solved as one render job on one node, as one block (`--blockSizeZ 256`). That was a mistake of
scale: each job took a whole large-memory node for 7-8 hours.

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
