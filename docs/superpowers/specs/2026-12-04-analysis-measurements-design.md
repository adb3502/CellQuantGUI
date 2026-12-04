# Analysis measurements: background scope, cytoplasmic MCF, nuclear and cytoplasmic measurements

Design for three changes to what CellQuant measures. The owner decided all three on 2026-12-04.

## Why

A review of the analysis fixes (2026-12-02/03) found three places where the numbers the lab reports are wrong, misleading or missing:

1. **Background is contaminated by removed cells.** Background is estimated outside the cells that are *kept*. A cell removed by a QC filter or by edge removal therefore counts as background for its neighbours. Measured on a synthetic image: ticking the Area Filter raised a kept neighbour's background from 107 to 171 and lowered its CTCF by 28 %. Edge-touching cells cause the same effect on every default run.
2. **MCF of mitochondria-corrected cells divides by the wrong area.** After the nuclear signal is subtracted, the remaining signal is cytoplasmic, but it is still divided by the whole-cell area.
3. **The channel table's "Nuc" and "Cyto" columns never measured anything.** They were added to the screen only.

## Owner's decisions (verbatim choices)

- Background: **"Fix it"** — measure background away from all segmented objects; ships as its own announced change with a before/after comparison.
- MCF for mitochondria-corrected cells: **"Cytoplasm area"** — in a clearly named column so it cannot be confused with the old value.
- Nuc / Cyto columns: **"Build real measurements"** — nucleus-only and cytoplasm-only measurements per channel.

## Goals

- Background for a kept cell never includes pixels of any segmented object, kept or removed.
- A mitochondria-corrected cell has a mean cytoplasmic intensity that is correct by construction.
- A channel flagged Nuc gets per-cell nucleus-only measurements; flagged Cyto gets cytoplasm-only measurements; both flagged also gets a nucleus/cytoplasm ratio.
- Every run records which rules it used, so any result can be traced to them.
- A plain-language note tells the lab what changed, which past runs are affected, and what not to compare.

## Non-goals

- No change to segmentation, to the seven background *methods* themselves, to outlier flagging, or to JC-1.
- No retroactive recomputation of old results. Old results stay as they are until re-run.
- No significance testing.

## Anti-goals

- Numbers changing silently. Every change here is visible in the run record, the results columns and the lab note.
- A request from an older client or a saved script changing meaning. Requests that do not name the new rule keep the old rule.
- Measurements that look valid for cells where they are not (no nucleus found): those cells get an explicit flag and empty values, never zeros.

## Constraints

- The comparison against the live Docker app (`scripts/baseline.py`, `tests/desktop/test_baseline_regression.py`) must be captured **before** change 1 lands and must keep passing afterwards: it compares old-rule numbers, so it runs with the old rule named explicitly.
- The existing bit-for-bit reference (`tests/test_analysis_regression.py`) stays as the "kept cells" reference; a second reference is added for the new default.
- Output folder layout is unchanged. New results columns are additive, except the MCF column of mitochondrial markers (see below).
- Base branch: `desktop/resegment-guard` (contains the analysis fixes, the run record `results/analysis_runs.json`, stale-results tracking and partial update). Partial update must reproduce a full run bit-for-bit for the new columns too.

## Approaches considered

**Background scope**

| Approach | Trade-off |
|---|---|
| A. Pass the full segmentation as an exclusion mask to the existing estimators (chosen) | Smallest change; each method keeps its own logic and only its "what counts as background" pixel set changes. |
| B. Re-estimate background before QC and reuse it | Changes per-cell methods' behaviour for cells later removed; harder to reason about; no benefit over A. |
| C. Leave it and document | Rejected by the owner. |

**Old-rule compatibility**

| Approach | Trade-off |
|---|---|
| A. New request field `background_scope`, default for requests that omit it = old rule; the app always sends the new rule (chosen) | Same pattern the analysis fixes used for `use_*`. Old clients, saved scripts and the Docker baseline keep their meaning; the old reference test stays valid. |
| B. Flip the default for everyone | Breaks the baseline comparison and silently changes scripted runs. |

**Nuclear masks for Nuc/Cyto**

| Approach | Trade-off |
|---|---|
| A. Reuse the nuclei source mitochondrial correction already uses: the person's edited nuclear mask for that image if one exists, else the automatic nuclei pass on the nuclear channel (chosen) | One source of nuclei per image for every measurement that needs them; honours the earlier ruling that edited nuclear masks are used for edited images. |
| B. A separate nuclei pass per flagged channel | More GPU time, and two measurements of one cell could disagree about where its nucleus is. |

## Design

### 1. Background scope

- `estimate_background(image, masks, method, *, exclude=None, ...)`: `masks` are the cells being measured; `exclude` is an optional label or boolean array of additional objects whose pixels may never be used as background. With `exclude=None` behaviour is exactly as today.
- Per method, "background pixels" become "pixels in no kept cell and in no excluded object":
  - annular ring and masked annular ring: ring pixels inside an excluded object are dropped; a ring left with too few pixels falls back as it does today when crowded.
  - Voronoi: a cell's territory minus all object pixels.
  - rolling ball, white top-hat, polynomial surface, global ROI: fitted or sampled on non-object pixels.
  - `auto_detect_method`: coverage and background variation are computed with all objects, so removing a cell can no longer switch the method.
- Worker: for each image the exclusion mask is the segmentation as saved (before edge removal and QC). Request field `background_scope: "all_objects" | "kept_cells"`; omitted means `"kept_cells"`. Both Run buttons send `"all_objects"` through the shared request builder. A manual background value or a negative control is unaffected.
- Run record: each quantification entry records `background_scope`.

### 2. Cytoplasmic MCF

- For a mitochondrial marker, a corrected cell gets `{marker}_CytoArea = A − A_n` and `{marker}_MCF_Cyto = CTCF_corrected / (A − A_n)`.
- The whole-cell `{marker}_MCF` column is **not written for mitochondrial markers** any more; it stays for all other markers. This is the one non-additive column change.
- Uncorrected cells (`mito_corrected = False`) and cells whose nucleus covers the whole cell get empty `MCF_Cyto` and `CytoArea`, never zero.
- Applies under both background scopes.

### 3. Nuclear and cytoplasmic measurements

For a marker with background `b` (per-cell where the method is local), cell area `A`, summed intensity `I`, nuclear area `A_n` and summed nuclear intensity `I_n` inside that cell:

| Column | Definition | Written when |
|---|---|---|
| `{marker}_Nuc_Area` | `A_n` | Nuc or Cyto flagged |
| `{marker}_Nuc_CTCF` | `I_n − A_n·b` | Nuc flagged |
| `{marker}_Nuc_Mean` | `Nuc_CTCF / A_n` | Nuc flagged |
| `{marker}_Cyto_Area` | `A − A_n` | Cyto flagged |
| `{marker}_Cyto_CTCF` | `(I − I_n) − (A − A_n)·b` | Cyto flagged |
| `{marker}_Cyto_Mean` | `Cyto_CTCF / (A − A_n)` | Cyto flagged |
| `{marker}_NucCyto_Ratio` | `Nuc_Mean / Cyto_Mean` | both flagged |
| `has_nucleus` | `A_n > 0` | any marker flagged |

- Values are not clamped at zero (a negative value is information about the background, and clamping biases means); the existing whole-cell CTCF keeps its existing clamp.
- Empty (NaN), never zero, when: the cell has no nucleus; the cytoplasm area is zero; the ratio's denominator is not positive.
- Several nuclei in one cell are summed. Nuclear pixels outside every cell are ignored. A nucleus spanning two cells contributes to each cell the pixels inside that cell.
- `Cyto_CTCF` equals the mitochondria-corrected CTCF before its clamp; a test pins that identity.
- Request fields `nuclear_quant_markers` and `cyto_quant_markers` (lists of marker names), built by the shared request builder from the channel table. Omitted means none.
- Needs a nuclear channel. Without one the two columns in the channel table are disabled with the reason shown, and the engine refuses a request that names such markers with a plain message.
- Channel table: the two columns are shown again, both off by default for every channel. Values saved by earlier versions (Nuc ticked on the nuclear stain, Cyto on brightfield) were defaults, not choices, and are reset to off once; a marker in the saved session records that the reset happened.
- Run record: lists the markers measured per region and the nuclei source per image (edited mask, or automatic pass with the model actually used).
- Stale-results tracking: editing a nuclear mask marks that image's results stale when any Nuc/Cyto or mitochondrial marker was measured.

### 4. Shared nuclear-region statistics

The per-cell loop in `_calculate_nuclear_signal` is replaced by one vectorised helper returning nuclear area and summed nuclear intensity per cell; mitochondrial correction, cytoplasmic MCF and the Nuc/Cyto measurements all use it. It never allocates by label value.

### 5. What the lab is told

`docs/analysis-changes-2026-12.md` gains a section per change: what the app did, what it does now, which past runs are affected and how to recognise them from the run record, what to re-run, and what not to compare (old and new background scope; old `MCF` and new `MCF_Cyto`). Each has a small before/after example with numbers taken from the tests.

The assistant's parameter reference gets entries for the two channel-table columns and the background scope, so explanations match the behaviour.

## Left to the builder

- The exact fallback order when an annular ring has too few usable pixels, provided it is the existing one and tested.
- How the one-time reset of saved Nuc/Cyto values is recorded in the session file.
- Wording of on-screen help and the lab note, within plain language a biologist can follow.
