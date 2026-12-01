# Brightness steps and stripes in plain resin (1 Dec 2026)

In x-z and y-z views of 35h (decurtained, tiles and slices balanced together, contrast standard neuropil median
150 / p5-p95 width 130), the plain resin shows blocks of another grey with straight edges, thin stripes at
single z positions, and fine streaks along z at the right edge. These scripts measure where the steps are, how
large they are in resin and in tissue at the same places, and what they line up with. Nothing here changes a
volume.

| File | What |
|---|---|
| `scripts/tool.sbatch` | one em-pipe Python script as a Slurm job (for tools without an sbatch of their own) |
| `scripts/resin_steps.py` | from a `tools/zflicker.py --grey-range resin:... --grey-range tissue:...` run: each box's tile (from the render plan), steps at every plane boundary and at seams, layout changes and day-file changes, the window-or-raw split of the resin-minus-tissue difference, drift within segments and within tiles, maps |
| `scripts/raw_resin_contrast.py` | the bright end of each raw tile against its tissue, from the preview statistics |
| `scripts/old_vs_final.py` | the same steps in an earlier render (the first delivery) against the final, on the same pixels; `test_old_vs_final.py` checks it on synthetic volumes |

The tools used: `tools/zflicker.py --grey-range` (resin and tissue measured apart), `tools/ortho_views.py` with
`scale` and `stretch` (views with plain resin stretched), `tools/view_link.py --contrast` (a link with a
resin-stretched layer).

## How it was run (35h; 37i the same)

```
sbatch slurm/zflicker.sbatch --out <qc>/resin_lines/zflicker_s3_g16 --scale 3 --grid 16 --min-frac 0.25 \
    --grey-range resin:200:254 --grey-range tissue:60:195 35h=<volume>
sbatch dev/2026-12_resin_lines/scripts/tool.sbatch dev/2026-12_resin_lines/scripts/resin_steps.py \
    --zflicker <qc>/resin_lines/zflicker_s3_g16 --slices <work>/check/slices.csv \
    --plan <work>/render/<volume stem> --out <qc>/resin_lines/steps_s3_g16
sbatch dev/2026-12_resin_lines/scripts/tool.sbatch tools/ortho_views.py SPEC.json OUT_DIR
```

Scale 3: 64 nm, each plane the mean of 8 slices; 16 x 16 boxes of about 13 x 14 um; a step is the mean of the 4
planes (32 slices) after a boundary minus the 4 before. Resin: greys 200-254, tissue: 60-195 (at 64 nm neuropil
lies at about 130-170; bright tissue such as gut lumen content counts as resin).

## Results (35h)

- **Background:** a box's step between any two planes has a robust SD of 0.41 greys (resin) and 0.79 (tissue);
  the step shared by the whole plane, 0.27 and 0.22.
- **Layout changes** (segment changes; the flat-field and the patch shapes are also fixed per segment, so they
  change here too): the largest steps, in resin and in tissue alike. Median |step| over boxes, resin / tissue:
  z 828: 2.8 / 3.5; z 3279 (3x3 to 2x2): 8.9 / 8.7 (largest 22 / 34); z 12529: 12.0 / 5.5 (largest 32 / 43);
  z 13771: 0.9 / 1.4; z 15378: 3.2 / 2.2. They are regional: at z 3279 the left half of the volume darker and the
  right half brighter (about +-15-20 greys), at z 12529 the edges of the field darker by about 20.
- **Drift within a segment:** over segment 2 (z 3279-12528, 15 days) the resin brightened by 9 to 25 greys
  (median +21 in tile 0-1, +15 in tile 1-0). The window narrowed by 4-5 % over the segment, which accounts for
  about +4; the rest is in the data, and it differs between boxes of one tile by up to 15 greys, which a window
  that is one linear map per tile and slice cannot make: a spatial brightness change over time. Tissue boxes at
  the edges of the field brightened by about 20 as well (content changes over the segment too, so tissue drift is
  less certain). The step at z 12529 follows the drift: correlation 0.56 (resin) and 0.61 (tissue) with
  -(drift before + drift after) / 2, what a correction fixed per segment leaves where the true shading drifts.
- **Seams** (restarts within one layout): resin / tissue steps of -0.4 / +0.6 (z 158), -1.1 / -0.7 (2678),
  -0.2 / +0.4 (5832), -1.2 / -1.2 (8594), -1.1 / -1.0 (10822), +2.3 / -0.5 (15057), +3.7 / -0.5 (17670).
- **Day-file changes:** 0.0-0.9 greys in resin (median over boxes), mostly within the background; not a source.
- **Short-range flicker** (against a 9-plane running mean): resin 0.10 greys shared by the plane, 0.11 per box;
  the window width's part of the resin-minus-tissue flicker 0.12. Slow bands (against a 51-plane running mean,
  about 400 slices): resin 0.36 shared, 0.28 per box.
- **Right edge** (volume x about 27600-28124, y about 12250-25000, segment 2): the first 350-500 columns of tile
  0-0 (its left edge in the acquisition, as the volume is stored rotated 180 degrees). The tissue darkens into a
  shadowed strip, then a smooth band without tissue, with fine lines along y that stay in place over z: streaks
  along z in x-z. The edge of tile 1-0 (x about 27206) lies on tissue and shows none of it. Most likely the side of
  the milled face (not checked against the raw tile or the milling geometry).
- **The tissue steps are visible** in the plain volume at z 3279 (x-z at y 9600, x 1900-10100: a darker block
  from about x 4000 to 7500, its edges in x not at tile seams; not traced further) and at z 12529 (y 1400-3400,
  x 15600-17600, resin and tissue).
- **CLAHE volume** (same measures): tissue steps at the layout changes smaller, median 0.75-2.9 greys (largest
  boxes still 16-45); resin steps remain (z 12529: -4.8, z 15378: -8.1, seams 15057 / 17670: +4.1 / +5.8).
- **37i** shows the same: layout-change steps of 2-11 greys (resin) and 1-10 (tissue) median over boxes, seams
  0.0-2.4, day-file changes mostly under 0.5 (one of 2.1; those within a few slices of a layout change take its
  step).
- `raw_resin_contrast.py` (the raw bright end against the tissue median, in units of the tissue spread) changes
  by -18 to +26 % per tile over segment 2, with no common direction; tile content changes over the segment as
  well, so this measure does not settle the drift either way.

## The first delivery against the final (35h)

The first delivery of 35h (per-slice overlap balance, flat-field and patch shapes fixed per tile layout, tissue
1-99 % display windows per tile and slice, not decurtained, no z-balance) read from its precomputed copy, against
the final volume:

```
python dev/2026-12_resin_lines/scripts/old_vs_final.py align|measure --final <volume> --old gs://bucket/prefix \
    --credentials <key> --boundary 3279 --boundary 12529 --boundary 15057 --boundary 17670 \
    --drift 3279:12528 --out <qc>/resin_lines/old_vs_final
```

- **Correspondence:** the same canvas and slices. Both volumes have the same size at every scale; at all eight
  places measured (64 slices either side of each boundary, as near as the end allows at 17670) the offset is
  dz 0, dy 0, dx 0 (scale-0 correlation 0.99 at the matching slice, at most 0.35 at any other; no residual shift
  in the four quadrants).
- **Method:** resin and tissue pixels are taken from the final only (median over the 8 planes around the
  boundary in 200-254 or 60-195, data in both) and the same pixels are read in both volumes; scale 3, 16 x 16
  boxes, 4 planes either side, as above. With each volume's own grey ranges instead, the final's numbers are those
  of the section above (8.9 / 8.7, 12.0 / 5.5, +2.3 / -0.5, +3.7 / -0.5).

| Boundary | Resin median step, final / old | Resin median abs, final / old (largest) | Tissue median step, final / old | Tissue median abs, final / old (largest) | Per-box correlation, resin / tissue |
|---|---|---|---|---|---|
| 3279 (3x3 to 2x2) | +2.8 / +0.1 | 11.5 / 10.7 (28 / 33) | +3.8 / +10.7 | 10.3 / 14.0 (39 / 35) | 0.999 / 0.993 |
| 12529 (layout) | -14.3 / -7.3 | 14.3 / 8.0 (45 / 40) | -6.5 / -1.7 | 8.2 / 7.9 (57 / 54) | 0.999 / 0.999 |
| 15057 (restart) | +3.2 / +3.5 | 3.2 / 3.5 (20 / 19) | -0.2 / +2.0 | 1.6 / 2.4 (23 / 27) | 0.98 / 1.00 |
| 17670 (restart, 3 planes after) | +4.0 / 0.0 | 4.0 / 0.6 (8 / 5) | +0.6 / -1.1 | 1.1 / 2.1 (11 / 13) | 0.96 / 0.99 |

- **Layout changes:** the steps were in the first delivery, with the same pattern over the field (per-box
  slopes old on final 1.02-1.08). What differs is a part shared by the whole plane: at 3279 the final's tissue
  step is 7 greys smaller and its resin step 3 greys larger; at 12529 the final's step is 7 (resin) and 5
  (tissue) greys more negative.
- **Restarts:** at 15057 the resin step is the same in both (+3.2 / +3.5, per box within 0.9); the first delivery
  also had +2.0 in tissue there, which the final no longer has. At 17670 the first delivery has no step
  (resin 0.0, tissue -1.1); the final's +4.0 in resin is new.
- **Drift over segment 2** (z 3279-12528, the first and last 50 planes, pixels from the final over each window):
  resin final +14.6 (p10-p90 +2.5 to +23.2), first delivery -4.7 (-18.3 to +4.9); tissue final +12.8, first
  delivery -4.3. Per box, first delivery minus final is -20.2 in resin (p10-p90 -21.5 to -18.4) and -16.9 in tissue
  (-18.9 to -13.8), with correlations of 0.98 and 1.00 between the volumes: the differences between boxes are in
  both; a brightening of about 20 greys shared by the field is in the final only. The tissue windows of the first
  delivery hold its tissue level per slice by construction, so this does not show which of the two is true to the
  raw data (not checked).
- **Resin greys** (final / first delivery, on the final's resin pixels): at scale 3 the median is 215 / 229 (3279),
  220 / 216 (12529), 221 / 231 (15057), 227 / 237 (17670); at 255 at most 1.4 % (15057, first delivery), elsewhere
  under 0.1 %. At scale 0, in 512 x 512 px crops in the 4 boxes with the most resin (32 slices either side), the
  first delivery's share at 255 is 0.1 % (3279), 1.1 % (12529), 15.3 % (15057) and 0.5 % (17670), against 0.0, 1.4,
  2.5 and 0.0 % in the final; at or above 250: 2.3, 7.2, 37.1, 4.3 % against 0.1, 9.4, 13.6, 0.1 %. The first
  delivery's resin was brighter than the final's at three of the four places but not white, and clipped only in
  part near 15057: it did not hide the layout steps.
- Views (`z<boundary>_{xz,yz}_*.png`: final and first delivery as stored and with greys 190-250 stretched, a tick
  at the boundary) show the blocks at 3279 and 12529 in both, and more single-slice stripes in the first delivery.
