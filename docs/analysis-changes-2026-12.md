# Changes to CellQuant's analysis, December 2026

This note is for the people who use CellQuant's numbers. It covers eight
problems found in how the app measured cells: what the app did before, what it
does now, which of your past results are affected, and whether to re-run.

**If you never ticked a QC filter, never marked a channel "Mito" and never
asked for JC-1, your numbers do not change.** We checked this. A standard run
(default settings, Cellpose-SAM, no filters ticked) gives exactly the same
table, to the last digit, before and after these changes.

The examples below come from a small artificial test image of ten cells, not
from real data. They show what kind of change to expect and in which
direction, not what will happen to your experiment.

---

## 1. Area Filter (IQR factor) now removes cells

**Before.** On the Quantification page, under QC Filters, ticking "Area Filter
(IQR outlier fences)" did nothing. It never removed a cell, whatever the IQR
factor was set to.

**Now.** When the box is ticked, the app looks at the areas of all the cells in
each image. It finds the middle half of them, from the quarter mark (Q1) to
the three-quarter mark (Q3), and removes any cell whose area is much smaller
or much larger than that range: below Q1 minus k times the width of the middle
half, or above Q3 plus k times that width. k is the IQR factor you set; 1.5 is
the usual choice, and a larger value removes fewer cells. Each image is judged
on its own. Images with fewer than four cells are left alone. Removed cells
appear in the QC counts as "area_small" or "area_large".

**Which past results are affected.** Any run with "Area Filter" ticked. Those
runs kept every cell, so their tables are the same as with the box unticked.

**Re-run?** Only if you meant to remove cells of unusual size.

**Example.** An image with nine cells of 9 to 709 pixels. With the factor at
1.5 the limits are 1 to 402 pixels, so the 709-pixel cell is now removed.

|                          | cells kept | mean green CTCF | median green CTCF |
|--------------------------|-----------:|----------------:|------------------:|
| before (box ticked, 1.5) | 9          | 80,903          | 57,920            |
| now (box ticked, 1.5)    | 8          | 49,563          | 44,364            |

With the factor at 0.5 the limits become 61 to 288 pixels, and the 9-pixel
cell is removed as well.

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
filter was not applied. Runs with any other value are correct and do not
change.

**Re-run?** Yes, if you relied on one of those filters at its starting value.

**Example.** The same image, Eccentricity Filter ticked at 0.90. One elongated
cell (eccentricity 0.95) is now removed.

|                         | cells kept | mean green CTCF |
|-------------------------|-----------:|----------------:|
| before (ticked at 0.90) | 9          | 80,903          |
| now (ticked at 0.90)    | 8          | 79,491          |

The Segmentation page's "Run Quantification After" has always removed only the
cells touching the image edge; it never used the shape filters, although its
description said "QC filters on". It still works the same way, and its
description now says so.

---

## 3. "Batch Size" removed from the Segmentation page

**Before.** The Segmentation page had a Batch Size setting. It had no effect:
the app always segments images one at a time.

**Now.** The setting is gone. Segmentation works exactly as before.

**Which past results are affected.** None. **Re-run?** No.

---

## 4. "Nuc" and "Cyto" columns hidden in the channel table

**Before.** The channel table on the Experiment page had two tick-box columns,
"Nuc" (quantify the nuclear region) and "Cyto" (quantify the cytoplasm, that
is the whole cell minus the nucleus). Nothing in the analysis ever read them:
every channel was always measured over the whole cell, whatever these boxes
said. No earlier version of the app measured this either, so we cannot tell
exactly what was planned (which channels, which outputs, how the nucleus would
be found), and we have not guessed.

**Now.** The two columns are hidden, so the app no longer offers a choice that
does nothing. Your saved channel settings keep the values, in case the feature
is built later. Measurements are unchanged: whole cell, as always.

**Which past results are affected.** None; these boxes never changed a number.
If you ticked them expecting nucleus-only or cytoplasm-only values, your tables
contain whole-cell values. **Re-run?** No.

---

## 5. Segmentation models: the app now says which model really ran

**Before.** The model list offered Cellpose-SAM, Cyto3, Cyto2, Nuclei and
TissueNet. The version of Cellpose inside CellQuant contains only
Cellpose-SAM, and choosing any other model quietly ran Cellpose-SAM. The same
was true of the "nuclei" step used for the mitochondrial correction and for
the nucleus preview: it was Cellpose-SAM run on the nuclear (DAPI/Hoechst)
channel, not a dedicated nucleus model.

**Now.** The list offers only models that really exist: Cellpose-SAM and your
lab's own fine-tuned models. If your saved settings name an old model, it is
shown as, for example, "Cellpose-SAM (was: Cyto3)" and runs exactly as before.
The run log names the model actually used, and each output folder gets a small
file, `results/models_used.json`, that records it for segmentation and for the
nucleus step.

**Which past results are affected.** No number changes. But every past run
whose settings say Cyto3, Cyto2, Nuclei or TissueNet was in fact a
Cellpose-SAM run; please describe it that way in methods sections.
**Re-run?** No.

---

## 6. Mitochondrial correction now works from both Run buttons

**Before.** Marking a channel "Mito" (subtract that channel's signal inside the
nucleus) was honoured only when quantification was started from the
Segmentation page ("Run Quantification After"). The Quantification page's Run
button always ignored it. Separately, a "Mito" channel with an empty Name was
never corrected from either button.

**Now.** Both buttons send the same channel list, built in one place from the
channel table, so the "Mito" setting applies either way.

**Which past results are affected.** Runs started from the Quantification
page's Run button while a channel was marked "Mito", and runs where a "Mito"
channel had no name. Those tables contain uncorrected, whole-cell values for
that channel.

**Re-run?** Yes, for those runs, if you want the correction.

**Example.** The test image, green channel marked "Mito", run from the
Quantification page:

| cell       | green CTCF before | green CTCF now |
|------------|------------------:|---------------:|
| 1          | 37,425            | 28,829         |
| 2          | 57,920            | 48,191         |
| image mean | 80,903            | 69,579         |

The red channel, not marked, is the same before and after.

---

## 7. JC-1 ratio in a quantification run

**Before.** Asking the analysis engine for the JC-1 red/green ratio as part of
quantification made the run fail with an error. The JC-1 tab on the Results
page, which computes its own ratio for display, was not affected, and the
app's buttons never asked the engine for it.

**Now.** The ratio is computed. Cells whose red or green CTCF is zero or
negative are removed first, because a ratio with such a value means nothing;
so are cells under 50 pixels. When JC-1 is on, those cells are left out of the
whole results table.

**Which past results are affected.** None; such runs never produced results.
**Re-run?** No.

**Example, checked by hand.** Background 100 in both channels, three cells of
64 pixels each:

| cell | red | green | red CTCF | green CTCF | JC-1 ratio |
|-----:|----:|------:|---------:|-----------:|-----------:|
| 1    | 300 | 200   | 12,800   | 6,400      | 2.00       |
| 2    | 150 | 250   | 3,200    | 9,600      | 0.33       |
| 3    | 100 | 180   | 0        | 5,120      | removed    |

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

## Not covered here

"Start Fresh" overwriting masks corrected in the editor is being fixed
separately.
