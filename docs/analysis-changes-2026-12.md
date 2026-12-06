# Changes to CellQuant's analysis, December 2026

This note is for the people who use CellQuant's numbers. It covers the
problems found in how the app measured cells: what the app did before, what it
does now, which of your past results are affected, and whether to re-run.

**Background is now measured away from every segmented cell, including the
cells that QC or edge removal leaves out (section 12).** This one change
moves almost everyone's numbers a little, default runs included, because a
default run removes the cells touching the image edge. On the lab's test
dataset the median CTCF went up by about 6 %; most of the change is in dim
cells. Do not mix results from before and after this change in one
comparison.

**Apart from that background change: if you never ticked a QC filter, never
marked a channel "Mito" and never asked for JC-1, your numbers do not
change.** We checked this. A standard run with the old background rule
(default settings, Cellpose-SAM, no filters ticked) gives exactly the same
results table and the same masks, to the last digit, before and after these
changes.

**If you used the mitochondrial ("Mito") correction, your corrected numbers
change** (section 6). The old correction took too much away. Its "MCF" column
is now replaced by a mean over the cytoplasm only, `<marker>_MCF_Cyto`
(section 10).

**New:** a channel can now also be measured inside the nucleus only and in the
cytoplasm only (section 11). This adds columns; it changes no existing number.

The examples below come from a small artificial test image of ten cells, not
from real data. They show what kind of change to expect and in which
direction, not what will happen to your experiment.

## How to tell which of your past runs are affected

Until now the app kept **no record** of which QC filters were ticked, which
channels were marked "Mito", or which button started the run. A biologist
cannot read that back from the results table. What does exist:

- **The run log** (Logs page, or the log saved with the app). A
  quantification run prints one QC line per image, such as
  `QC ctrl/img 01: kept 8, rejected 2 (border=1, eccentricity=1)`. The words in
  brackets name the filters that removed cells. Mito runs printed a line about
  "nuclear engine for mito correction".
- **Mask file names.** Segmentation writes `<image>_masks_<model>.tif`, for
  example `..._masks_cyto3.tif` (see section 5).
- If neither helps and the run matters, re-run it.

From now on every run is recorded: see "The run record" at the end.

---

## 1. Area Filter (IQR factor) now removes cells

**Before.** On the Quantification page, under QC Filters, ticking "Area Filter
(IQR outlier fences)" did nothing. It never removed a cell, whatever the IQR
factor was set to.

**Now.** When the box is ticked, the filters run in this order, image by image:

1. cells touching the image edge are removed (if that box is ticked);
2. cells failing any ticked shape filter (solidity, eccentricity, circularity,
   aspect ratio) are removed;
3. from the areas of the cells that are left, the app finds the middle half
   (from the quarter mark Q1 to the three-quarter mark Q3);
4. any of those cells whose area is much smaller or much larger than that is
   removed: below Q1 minus k times the width of the middle half, or above Q3
   plus k times that width. k is the IQR factor (1.5 is the usual choice; a
   larger value removes fewer cells).

If fewer than four cells are left at step 3, the area filter does nothing for
that image, and the run log now says so ("Area filter skipped for ...").
Removed cells appear in the QC counts as "area_small" or "area_large".

Careful: this removes the largest cells of each image. Where enlarged cells
are the effect you are measuring (senescence, for example), it can remove the
cells you care about.

**Which past results are affected.** Any run with "Area Filter" ticked. Those
runs kept every cell, so their tables are the same as with the box unticked.

**Re-run?** Only if you meant to remove cells of unusual size.

**Removing a cell used to change the cells that stay.** The app measured each
cell's background from the image around the cells it kept. A removed cell was
no longer "a cell", so its pixels counted as background for its neighbours. If
the removed cell was bright, the neighbours' background went up and their
CTCF went down. The automatic background method could even switch to a
different method. This was also true of edge cells. **Fixed in section 12:**
background is now measured away from every segmented cell, kept or removed.
The table below shows the old rule.

**Example (old background rule).** An image with nine cells away from the
edge, 9 to 709 pixels. With the factor at 1.5 the limits are 1 to 409.5
pixels, so the 709-pixel cell is removed. Under the old background rule the
cells that stay changed too (with the new rule they do not; section 12):

|                                   | before (box ticked) | now (box ticked, 1.5) |
|-----------------------------------|--------------------:|----------------------:|
| cells kept                        | 9                   | 8                     |
| mean green CTCF                   | 80,903              | 49,563                |
| neighbouring cell 2: background   | 107                 | 171                   |
| neighbouring cell 2: green CTCF   | 57,920              | 41,790 (−28 %)        |
| background method chosen by Auto  | Voronoi             | polynomial surface    |

---

## 2. A ticked shape filter now works at the value shown

**Before.** The Solidity, Eccentricity, Circularity and Aspect Ratio filters
start at 0.80, 0.90, 0.40 and 3.0. If you ticked one but left its slider at
that starting value, the app treated the filter as off and removed nothing.
Any other value worked as expected.

**Now.** Only the tick box decides whether a filter is on. A ticked filter
removes cells at whatever value is shown, including the starting value.

**Which past results are affected.** Runs in which one of those four filters
was ticked **and** its slider sat at exactly 0.80, 0.90, 0.40 or 3.0. That
filter was not applied. In the run log, such a run's QC lines have no
`solidity=`, `eccentricity=`, `circularity=` or `aspect_ratio=` count. Runs
with any other value are correct and do not change.

**Re-run?** Yes, if you relied on one of those filters at its starting value.

**Example.** The same image, Eccentricity Filter ticked at 0.90. One elongated
cell (eccentricity 0.95) is now removed, and, as in section 1, the cells next
to it change a little:

|                                 | before (ticked at 0.90) | now (ticked at 0.90) |
|---------------------------------|------------------------:|---------------------:|
| cells kept                      | 9                       | 8                    |
| mean green CTCF                 | 80,903                  | 79,491               |
| neighbouring cell 2: green CTCF | 57,920                  | 54,136 (−6.5 %)      |

The Segmentation page's "Run Quantification After" has always removed only the
cells touching the image edge; it never used the shape filters, although its
description said "QC filters on". It still works the same way, and its
description now says so.

Scripts or older copies of the app that send settings the old way are still
read the old way, so they keep giving the results they always gave.

---

## 3. "Batch Size" removed from the Segmentation page

**Before.** The Segmentation page had a Batch Size setting. It had no effect:
the app always segments images one at a time.

**Now.** The setting is gone. Segmentation works exactly as before.

**Which past results are affected.** None. **Re-run?** No.

---

## 4. "Nuc" and "Cyto" columns hidden in the channel table

*(Superseded on 2026-12-04: the measurements now exist; see section 11.)*

**Before.** The channel table on the Experiment page had two tick-box columns,
"Nuc" (quantify the nuclear region) and "Cyto" (quantify the cytoplasm, that
is the whole cell minus the nucleus). Nothing in the analysis ever read them:
every channel was always measured over the whole cell, whatever these boxes
said. No earlier version of the app measured this either, so we cannot tell
exactly what was planned, and we have not guessed.

**Now.** The two columns are hidden, so the app no longer offers a choice that
does nothing. Your saved channel settings keep the values, in case the feature
is built later. Measurements are unchanged: whole cell, as always.

**Which past results are affected.** None; these boxes never changed a number.
If you ticked them expecting nucleus-only or cytoplasm-only values, your tables
contain whole-cell values. **Re-run?** No.

---

## 5. Segmentation models: the app now says which model really ran

**Before.** The model lists (Segmentation and Training pages) offered
Cellpose-SAM, Cyto3, Cyto2, Nuclei and TissueNet. The version of Cellpose
inside this app (Cellpose 4) contains only Cellpose-SAM, and choosing any
other model quietly ran Cellpose-SAM. The same was true of the "nuclei" step
used for the mitochondrial correction and the nucleus preview: it was
Cellpose-SAM run on the nuclear (DAPI/Hoechst) channel, not a dedicated
nucleus model. Fine-tuned models recorded "Cyto3" (or whatever was chosen) as
their starting model, though they started from Cellpose-SAM.

**Now.** The lists offer only models that really exist: Cellpose-SAM and your
lab's own fine-tuned models. If your saved settings name an old model, it is
shown as, for example, "Cellpose-SAM (was: Cyto3)" and runs exactly as before.
Fine-tuned models now record their real starting model; older ones are shown
as "Cellpose-SAM (recorded as: cyto3)". The run log and the run record (end of
this note) name the model actually used.

**File names.** Mask and overlay files are still named after the model that
was *asked for* (for example `..._masks_cyto3.tif`,
`..._outline_overlay_cyto3.png`), because other tools and your own scripts
rely on those names. A file named `_cyto3` made by this app was made by
Cellpose-SAM. That name is also the easiest way to spot such runs.

**Which past results are affected.** No number changes. Runs made **with this
version of the app** (with its bundled Cellpose 4) whose settings say Cyto3,
Cyto2, Nuclei or TissueNet were in fact Cellpose-SAM runs; please describe them
that way in methods sections. Older versions of CellQuant (the earlier desktop
and web apps) may have had an older Cellpose that really ran Cyto3; we cannot
check that from here. **Re-run?** No.

---

## 6. Mitochondrial correction: now correct, and works from both Run buttons

There were two problems.

**Before (1): the correction took too much away.** Marking a channel "Mito"
asks the app to remove that channel's signal inside the nucleus, so that only
the signal in the cytoplasm (where mitochondria are) is reported. The app did
this by subtracting the raw brightness inside the nucleus. But the cell's
value had already had background removed over its whole area, nucleus
included. Subtracting the raw nuclear brightness removed the nucleus's share
of background a second time. Every corrected cell came out too low by
"nucleus area × background". This is larger for cells with big nuclei and for
images with high background, so it differs between conditions; for example a
treatment that enlarges nuclei (as in senescence) would look like it lowers
the signal even if it did not. Earlier CellQuant versions had the same error.

**Before (2): only one button applied it.** The correction was applied only
when quantification was started from the Segmentation page ("Run
Quantification After"). The Quantification page's Run button ignored it. A
"Mito" channel with an empty Name was never corrected from either button.

**Now.** The app subtracts the nucleus's own background-corrected signal, so
what remains is exactly the cytoplasmic signal. Both buttons apply the
correction. Two new columns show what happened to each cell:
`<marker>_NuclearSignal` (how much was subtracted) and `mito_corrected` (yes or
no). A cell with no nucleus found, an image where no nuclei were found, and an
image whose nuclear channel is missing are marked "not corrected" and named in
the run log; they are never silently left uncorrected. The "MCF" of a
corrected marker now divides by the cytoplasm area, in a new column
(section 10).

**Which past results are affected.** Every past run that used the correction:
the corrected values were too low. Also runs started from the Quantification
page's Run button while a channel was marked "Mito", and runs where a "Mito"
channel had no name: those contain uncorrected, whole-cell values.

**Re-run?** Yes, every run that used or should have used the correction. The
new values will differ from your earlier corrected values, because the earlier
correction over-subtracted. Do not compare old corrected values between
conditions.

**Example, checked by hand.** One cell of 400 pixels on a background of 100:
its nucleus (36 pixels) at 500, the rest of the cell (364 pixels) at 300.

|                                   | value   |
|-----------------------------------|--------:|
| whole-cell CTCF (no correction)   | 87,200  |
| true cytoplasmic signal           | 72,800  |
| old correction                    | 69,200 (too low by 36 × 100 = 3,600) |
| new correction                    | 72,800  |

**Example on the test image** (green marked "Mito"):

| cell        | not corrected | old correction | new correction |
|-------------|--------------:|---------------:|---------------:|
| 1           | 37,425        | 28,829         | 31,903         |
| 2           | 57,920        | 48,191         | 51,294         |
| image mean  | 80,903        | 69,579         | 72,185         |

The red channel, not marked, is the same in all three.

---

## 7. JC-1 ratio in a quantification run

**Before.** Asking the analysis engine for the JC-1 red/green ratio as part of
quantification made the run fail with an error. The JC-1 tab on the Results
page, which computes its own ratio for display, was not affected, and the
app's buttons never asked the engine for it.

**Now.** The ratio is computed. Cells whose red or green CTCF is zero or
negative are removed first, because a ratio with such a value means nothing;
so are cells under 50 pixels. When JC-1 is on, those cells are left out of the
whole results table, and the run reports how many. They are removed before the
outlier flags are computed, so the flags of the cells that stay depend only on
cells that are in the table.

**Which past results are affected.** None; such runs never produced results.
**Re-run?** No.

**Example, checked by hand.** Background 100 in both channels:

| cell | pixels | red | green | red CTCF | green CTCF | JC-1 ratio |
|-----:|-------:|----:|------:|---------:|-----------:|-----------:|
| 1    | 64     | 300 | 200   | 12,800   | 6,400      | 2.00       |
| 2    | 64     | 150 | 250   | 3,200    | 9,600      | 0.33       |
| 3    | 64     | 100 | 180   | 0        | 5,120      | removed    |
| 4    | 64     | 220 | 100   | 7,680    | 0          | removed    |
| 5    | 36     | 300 | 200   | 7,200    | 3,600      | removed (too small) |

---

## 8. Dark-frame and flat-field "Browse" now picks an image file

**Before.** In the Preprocessing section of the Quantification page,
"Browse..." for the dark frame and the flat field opened a folder picker, but
the app needs an image file. Choosing a folder always failed with an unclear
message, and no correction was applied.

**Now.** "Browse..." opens a file picker for TIFF images. If a folder is given
anyway, the app says plainly that it is a folder and that the image file
itself is needed, and applies nothing.

**Which past results are affected.** None. With a folder no correction was
ever applied, and the page never showed "Loaded". **Re-run?** No.

---

## 9. Fine-tuned models: segmentation now really uses them

**Before.** When you picked one of the lab's fine-tuned models on the
Segmentation page, the app sent the model's name and its file to the engine,
but the engine dropped the file on the way to Cellpose and passed on only the
name. Cellpose did not know that name, so it ran **Cellpose-SAM** instead (it
only wrote a warning to the log). This was so from the day fine-tuning was
added to this app (February 2026) until now. So every past run "with a
fine-tuned model" made by this app was in fact a plain Cellpose-SAM run, and its
masks show nothing of what the model was trained to do.

**Now.** The engine looks the model up by name in the model library, checks
that its weights file is inside that model's own folder, and loads exactly
that file. A model file sent from anywhere else is refused. The run record
(`results/analysis_runs.json`) names the fine-tuned model, its weights file
and a fingerprint of that file (`sha256`), so you can always tell which weights
made a set of masks.

**How to recognise an affected run.** Any of these:

- the mask files are named after your model, for example
  `..._masks_senescent_v2.tif` (the name of the model you picked);
- the run log has a Cellpose warning "pretrained model ...\models\cpsam not
  found, using default model" (Cellpose prints the Cellpose-SAM path there, not
  your model's name, so look for it next to a run where you picked a fine-tuned
  model), or (since section 5) "model: Cellpose-SAM (was: senescent_v2)";
- in `results/analysis_runs.json`, the segmentation entry says
  `"used": "cpsam"` and `"substituted": true` for the fine-tuned model's name
  (only output folders made with a test build from December 2026 have this
  file; for older folders the mask file name above is the sign to look for).

So: if a mask file carries the name of one of the lab's fine-tuned models and
was made before this version, it was made by Cellpose-SAM.

**Re-run?** Yes, if the run was meant to use a fine-tuned model: segment again
with this version, then quantify again. Masks you edited by hand afterwards
are your own work, not the model's, and the app asks before replacing them.

---

## 10. Mitochondrial markers: mean intensity over the cytoplasm (`MCF_Cyto`)

**Before.** For a channel marked "Mito", the corrected CTCF is the signal in
the cytoplasm only (section 6), but its "MCF" (mean corrected fluorescence)
still divided that by the **whole cell's** area, nucleus included. So the
"mean" was too low by the share of the cell the nucleus takes up, and cells or
conditions with bigger nuclei looked dimmer than they are.

**Now.** For a channel marked "Mito" the results table has, in place of
`<marker>_MCF`:

- `<marker>_CytoArea`: the cytoplasm area, cell area minus nucleus area
  (pixels);
- `<marker>_MCF_Cyto`: corrected CTCF divided by that cytoplasm area, the true
  mean cytoplasmic intensity above background.

`<marker>_MCF` is **no longer written for "Mito" channels** (it stays, as
before, for every other channel). A cell that was not corrected (no nucleus
found) or whose nucleus covers the whole cell has these two cells **empty**,
never 0. The CTCF itself does not change in this step.

**Example, checked by hand.** A cell of 400 pixels (20 × 20) on a background
of 100; its nucleus 100 pixels (10 × 10) at 500; the rest of the cell, 300
pixels, at 300. Corrected CTCF = 300 × (300 − 100) = 60,000.

| | value |
|---|---:|
| old `MCF` = 60,000 / 400 | 150 |
| new `MCF_Cyto` = 60,000 / 300 | 200 |

On the test image (cell 1, green marked "Mito"; 197 pixels, nucleus 29):
CTCF 31,903; old MCF 31,903 / 197 = 161.94; new `MCF_Cyto` 31,903 / 168 = 189.90.

**Which past results are affected.** Every run with a channel marked "Mito"
(its results table has a `<marker>_NuclearSignal` column; from December 2026
`results/analysis_runs.json` lists `mitochondrial_markers`). Their MCF of that
channel divided by the whole cell.

**Re-run?** Only if you use the MCF of a "Mito" channel (you will be re-running
those for section 6 anyway). **Do not compare** an old `<marker>_MCF` with a
new `<marker>_MCF_Cyto`: they divide by different areas. A spreadsheet or
script that reads `<marker>_MCF` for a "Mito" channel must switch to
`<marker>_MCF_Cyto`.

---

## 11. Nucleus-only and cytoplasm-only measurements per channel

**Before.** The "Nuc" and "Cyto" boxes measured nothing (section 4); every
channel was measured over the whole cell only.

**Now.** The channel table on the Experiment page has two columns again,
**Nucleus** ("Measure this channel inside the nucleus") and **Cytoplasm**
("Measure this channel in the cell outside the nucleus"). Both are **off for
every channel** until you tick them; they apply to channels ticked "Quant".
They need a nuclear channel (DAPI / Hoechst): without one they are greyed out
and the table says why, and the engine refuses such a run with a plain message.

The nuclei come from the same place as for the "Mito" correction: a nuclear
mask you corrected in the editor for that image, otherwise the automatic
nuclei pass on the nuclear channel (with the installed Cellpose this is
Cellpose-SAM; the run record names the model actually used). The whole-cell
columns do not change. New columns, for a marker with background b:

| column | meaning | written when |
|---|---|---|
| `<marker>_Nuc_Area` | nucleus area inside the cell (pixels) | Nucleus or Cytoplasm ticked |
| `<marker>_Nuc_CTCF` | nuclear signal − nucleus area × b | Nucleus |
| `<marker>_Nuc_Mean` | Nuc_CTCF / nucleus area | Nucleus |
| `<marker>_Cyto_Area` | cell area − nucleus area | Cytoplasm |
| `<marker>_Cyto_CTCF` | cytoplasm signal − cytoplasm area × b | Cytoplasm |
| `<marker>_Cyto_Mean` | Cyto_CTCF / cytoplasm area | Cytoplasm |
| `<marker>_NucCyto_Ratio` | Nuc_Mean / Cyto_Mean | both |
| `has_nucleus` | a nucleus was found in this cell | any |

Rules worth knowing:

- These values are **not cut off at zero**. A negative value means that part
  of the cell is at or below background; cutting it to zero would push means
  up. (The whole-cell CTCF keeps its old rule.)
- A cell **without a nucleus** keeps its row, is tagged `has_nucleus = No`
  (shown as a flag in the Results table), and has all these values **empty**,
  never 0. A cell whose nucleus covers it entirely has empty cytoplasm values.
  The ratio is empty when the cytoplasm mean is not above zero.
- Two nuclei in one cell are added together; a nucleus lying across two cells
  gives each cell the part inside it; nuclear pixels outside every cell are
  ignored.
- With "Mito" on the same channel, `Cyto_CTCF` equals the corrected CTCF
  before it is cut off at zero.
- Outlier flags are still computed on each marker's whole-cell CTCF only.
- Editing a nuclear mask in the editor marks that image's results out of date;
  "Update" recomputes it with the edited mask.

**Example, checked by hand** (same cell as in section 10, background 100,
both boxes ticked): Nuc_CTCF = 100 × (500 − 100) = 40,000, Nuc_Mean 400;
Cyto_CTCF = 300 × (300 − 100) = 60,000, Cyto_Mean 200; ratio 2.0.
On the test image (cell 1, red, background 106 by the Voronoi method, nucleus
29 of 197 pixels): Nuc_CTCF 32,184 (mean 1,109.79), Cyto_CTCF 186,482 (mean
1,110.01), ratio 0.9998 — the red signal is flat across that cell, as drawn.

**Saved channel settings.** Earlier versions saved "Nuc" ticked on the
nuclear stain and "Cyto" on brightfield **by default**. Those were never your
choice, so they are switched off once when the settings are read; the saved
file then records that this was done, and your later choices are kept.

**Which past results are affected.** None: this is new. If you ticked "Nuc" or
"Cyto" before, your tables hold whole-cell values (section 4).
`results/analysis_runs.json` lists `nuclear_quant_markers` and
`cyto_quant_markers` per run, and `nuclei_source` per image.

---

## 12. Background is measured away from every segmented cell

**Before.** Each cell's background was measured from the image around the
cells the run **kept**. Cells left out by QC (a ticked filter) or by edge
removal ("Remove border objects", on by default) were no longer treated as
cells, so their pixels were used as background for their neighbours. A bright
removed cell raised its neighbours' background and lowered their CTCF; the
automatic method could even switch to another method (section 1). Because a
default run removes the edge cells, this touched almost every run.

**Now.** The app measures background away from **every cell that was
segmented**, whether it is kept or not, and reports only the kept cells.
Every background method follows this: the ring around a cell, the Voronoi
area, the fitted surfaces and the global value never use a pixel of any
segmented cell, and the automatic method choice counts every segmented cell.
So removing a cell, by a filter or at the edge, no longer changes the other
cells' values. A manual background value or a negative-control image is used
as before.

The segmentation used is the mask as saved, including your corrections in the
editor, before edge removal and QC.

**Example on the test image** (ten cells; "ctrl / img 01", green channel;
cell 2 is the neighbour of the large cell 7 that the Area Filter removes):

| | old rule, filter off | old rule, Area Filter on | new rule, filter off | new rule, Area Filter on |
|---|---:|---:|---:|---:|
| cells kept | 9 | 8 | 9 | 8 |
| cell 2: background | 107 | 170.75 | 106 | 106 |
| cell 2: green CTCF | 57,920 | 41,790 | 58,173 | 58,173 |
| method chosen by Auto | Voronoi | polynomial surface | Voronoi | Voronoi |
| mean green CTCF of the image | 80,903 | 49,563 | 80,931 | 52,938 |

With the new rule cell 2 keeps exactly the same values whether the filter is
on or off. (The image mean still changes with the filter on, because the large
bright cell 7 is no longer in it, which is what the filter is for.)

**On the lab's test dataset** (6 images, 4,121 cells, default settings,
masks from the live web app, re-measured with both rules): the background
changed for 2,485 cells, by a median of −0.12 grey levels (from −12.5 to
+4.0). The CTCF of 1,403 cells changed by more than 1 % and of 888 by more
than 5 %; these are mostly dim cells, where a small change of background is a
large share of the signal. The median CTCF went from 5,686 to 6,044 (+6.3 %).
15 cells changed their outlier flag. Areas, pixel sums and everything else
about the cells are unchanged.

**Which past results are affected.** Every run made before this version in
which any cell was left out: by edge removal (on by default) or by a QC
filter. A run with edge removal and every filter off had nothing left out
and gives the same numbers under both rules (checked). How to tell:

- `results/analysis_runs.json` now records `"background_scope"` for every
  quantification run: `"all_objects"` is the new rule, `"kept_cells"` the old
  one. A run without that entry (or a folder without that file) used the old
  rule.
- In the run log, a QC line with any removed cells ("rejected 1" or more,
  including `border=`) means the old rule moved some neighbours.

**Re-run?** If you will compare those results with new ones, yes: re-run the
whole experiment with this version. **Do not compare** results measured
under the old rule with results measured under the new one. Within one old
experiment, all conditions used the same rule, but conditions where more
cells were removed (for example more crowded images, with more edge cells)
were affected more, so a re-run is the safe choice for anything you will
publish.

Scripts or older copies of the app that send settings without
`background_scope` get the old rule, so they keep giving the results they
always gave. The app itself always asks for the new rule.

---

## The run record (new)

Each output folder now gains **one new file**, `results/analysis_runs.json`.
Nothing else in the output folder changes. Every segmentation and
quantification run adds an entry, with the time, and nothing is ever
overwritten:

- segmentation: the model actually used for each image (images kept from an
  earlier run are marked "existing mask — model not recorded by this run"),
  and the model used for the nucleus preview;
- quantification: the QC filters actually applied and their values (including
  the area-filter factor), how many cells each filter removed in each image,
  the background method, the markers, the channels corrected for mitochondria
  and the model that found the nuclei; and, for **every** image it processed,
  how many cells were segmented, how many passed QC and how many are in the
  results table. An image whose cells were all removed by QC is listed with
  0 measured, so it can be told apart from an image that was never quantified.
- from 2026-12-04 also: `measurement_rules` (which version of the measurement
  rules made the numbers), `nuclear_quant_markers` and `cyto_quant_markers`
  (section 11), and per image `nuclei_source` (`edited_mask`, `automatic` with
  the model actually used, or `none`).
- `background_scope`: which background rule the run used (section 12).

It is a plain text file; any text editor can open it.

---

## Decisions (2026-12-04)

- **Should background ignore every segmented object?** Until this version, cells removed by
  QC (including edge cells, on every default run) counted as background for
  their neighbours (section 1). Measuring background away from *all*
  segmented objects, and only reporting the kept cells, would make filters
  stop changing the other cells' values. It would change everyone's numbers
  slightly, including default runs, so it needs its own announced change.
  *Decided 2026-12-04: yes. Done in this version: section 12, with a
  before/after comparison.*
- *Decided 2026-12-04:* MCF of mitochondria-corrected cells divides by the
  cytoplasm area (section 10); nucleus / cytoplasm measurements are built
  (section 11).

"Start Fresh" overwriting masks corrected in the editor is being fixed
separately.
