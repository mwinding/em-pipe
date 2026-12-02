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
| `scripts/neuropil_split.py` | the steps at boundaries in the neuropil against the other tissue, on one set of pixels per boundary, by grey band, with a control place; `test_neuropil_split.py` checks the measuring parts on synthetic planes |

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

## Neuropil against the other tissue (35h final, 2 Dec 2026)

Whether the steps at the layout changes and restarts are in the neuropil too, or mainly in the other tissue (cell
bodies, gut, muscle):

```
sbatch dev/2026-12_resin_lines/scripts/tool.sbatch dev/2026-12_resin_lines/scripts/neuropil_split.py \
    --config <config> --volume <volume> --boundary 828 --boundary 3279 --boundary 12529 --boundary 13771 \
    --boundary 15057 --boundary 15378 --boundary 17670 --xz 3279:9600 --xz 3279:auto --xz 12529:2400 \
    --xz 12529:auto --out <qc>/resin_lines/neuropil_split
```

and once more with `--grid 32 --no-overlay --out <qc>/resin_lines/neuropil_split/grid32`.

- **Method:** scale 3, 16 x 16 boxes, 4 planes either side, steps on one set of pixels for both sides, as above.
  The neuropil mask is the dataset's own (work/refmask, the mask the contrast standard is measured on: yes/no per
  ~2 um cell of each tile slice's 128 nm preview thumbnail), placed in the volume with the render plan (tile
  transforms, the 180 degree turn; as `tools/refmask_check.py` does) for the middle slice of each of the 8 planes.
  Neuropil: tissue greys (60-195, median over the 8 planes) inside the mask in all 8 slices and more than 1 um
  inside its edge. Other tissue: tissue greys the mask scores as tissue (not background) in all 8 slices, more than
  1 um from the neuropil in all of them. The margins and the places where the slices disagree (3-9 % of the
  tissue) are in neither. Neuropil is 12-35 % of the tissue at these places; at 17670 the field holds none.
- **Mask check** (`overlay_z<Z>.png`, by eye): the mask lies on the brain's neuropil; the cell-body rind, the gut
  and the tissue around them are other tissue. A few rind patches that the mask calls neuropil in some slices fall
  in neither class. A first version also counted smooth resin-like areas with greys under 200 as other tissue;
  requiring the mask's tissue score removed them. After 12529 the tiles are smaller (the field shrinks), so the
  outer frame has data on one side only and is left out.
- **Control:** the same measure 160 slices before each boundary, where nothing changes: median |step| 0.7-1.1
  (neuropil), 0.8-1.2 (other tissue), 0.2-0.9 (resin).

Per boundary: boxes, median |step| (95th percentile of |step|), signed median; greys.

| Boundary | Neuropil | Other tissue | Resin |
|---|---|---|---|
| 828 (layout) | 35: 2.5 (14.8), -0.6 | 173: 5.4 (13.9), -0.5 | 113: 4.1 (10.7), +0.4 |
| 3279 (3x3 to 2x2) | 28: 3.7 (8.8), +2.6 | 189: 11.9 (24.2), +4.7 | 84: 11.6 (22.8), +4.0 |
| 12529 (layout) | 78: 4.8 (13.0), -0.4 | 134: 12.0 (40.6), -12.0 | 35: 13.6 (35.6), -13.6 |
| 13771 (layout) | 52: 1.2 (3.9), +0.8 | 133: 2.6 (8.0), -0.7 | 33: 1.5 (3.9), +1.1 |
| 15057 (restart) | 30: 1.1 (3.1), -0.9 | 155: 1.6 (5.3), 0.0 | 45: 3.0 (10.7), +3.0 |
| 15378 (layout) | 26: 2.0 (5.0), +0.5 | 125: 3.1 (9.1), +0.6 | 35: 3.8 (14.1), +0.8 |
| 17670 (restart) | no neuropil | 91: 1.2 (6.6), +0.7 | 100: 4.0 (6.2), +4.0 |

In the boxes holding both (at least 10 % of the box each):

| Boundary | Boxes | Median abs, neuropil / other | Correlation | Slope other on neuropil (principal axis) |
|---|---|---|---|---|
| 828 | 12 | 3.2 / 2.7 | 0.90 | 0.50 (0.52) |
| 3279 | 7 | 5.1 / 7.9 | 0.85 | 1.28 (1.60) |
| 12529 | 22 | 3.3 / 7.0 | 0.91 | 1.24 (1.40) |
| 13771 | 8 | 1.0 / 1.1 | -0.12 | - |
| 15057 | 15 | 1.0 / 1.5 | -0.12 | - |
| 15378 | 17 | 1.6 / 2.7 | 0.41 | 0.41 (0.99) |

- **The neuropil steps too**, at 3.5-7 times the control at 828, 3279 and 12529, and by region: at 12529 from -16
  to +13 over the neuropil (the outer part of the left lobe brighter, the outer edge of the right lobe darker;
  `maps.png`), at 3279 from -8 to +10. At 13771, 15057 and 15378 its steps are 1-2.6 times the control.
- **Over all boxes, the other tissue steps 2-3 times as much** at 3279 and 12529, and most of that is where it
  lies: the neuropil is in the middle of the field, the largest steps are at the field's edges (12529) and in its
  top corners (3279), where there is only other tissue. Other tissue in the boxes shared with neuropil steps 7.0
  and 7.9 (median |step|) against 12.0 and 11.9 over all its boxes. In the shared boxes the two follow each other
  (correlation 0.85-0.91 at 828, 3279, 12529), the other tissue by 1.2-1.4 times the neuropil's step at 3279 and
  12529 and 0.5 times at 828 (7-22 boxes). Within a box the other tissue lies on the outer side of the neuropil,
  toward the larger steps, so part of that ratio may be place rather than tissue (not separated; a 32 x 32 grid
  leaves fewer boxes with both, 2-15).
- **Not a gain about the neuropil's grey:** per box, the steps of the tissue grey bands 60-120, 120-140, 140-160,
  160-175 and 175-195 are nearly the same (`bands.png`): the steps are an offset shared by all greys. A line
  c + g (grey - 150) per box: median |c| 11.1 (3279), 8.7 (12529), 4.6 (828); the grey-dependent part over 45
  greys, median |45 g|, 2.4-2.6, against 1.6-1.9 at the controls. Where it is above the control (3279, 828) it has
  the step's sign and grows with the grey (steps in proportion to grey + 150 at 3279, grey + 60 at 828: brighter
  greys step a little more, darker ones a little less); at 12529 there is none. The fitted gain does not predict a
  box's other-minus-neuropil difference (correlation -0.07 to -0.34 at 828, 3279 and 12529). The two classes have
  about the same mean grey
  here (neuropil 143-147, other tissue 141-159), so a gain could not separate them much in any case.
- At 15057 (a restart) the darkest band (60-120) steps by -5.3 (median over 94 boxes, down to -20) where the
  other bands hardly step (`bands.png`); not traced further.
- **Views:** `z3279_xz_y9600.png`, `z3279_xz_y20276.png` (through the neuropil), `z12529_xz_y2400.png`,
  `z12529_xz_y8020.png` (through the neuropil): x-z at scale 3, 100 planes either side, as stored and with the
  mask's edge in yellow. Also `maps.png` (per box: neuropil, other tissue, their difference, resin),
  `neuropil_vs_other.png` (per box, the two steps), `summary.csv`, `boxes.csv`.
