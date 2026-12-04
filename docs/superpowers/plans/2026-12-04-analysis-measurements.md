# Analysis Measurements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure background away from every segmented object, give mitochondria-corrected cells a correct mean cytoplasmic intensity, and build real nucleus-only and cytoplasm-only measurements per channel.

**Architecture:** `estimate_background` gains an optional exclusion mask and the worker passes the full segmentation when the request asks for `background_scope: "all_objects"` (the app always does; requests that omit it keep the old rule). One vectorised helper computes nuclear area and intensity per cell and feeds mitochondrial correction, cytoplasmic MCF and the new Nuc/Cyto columns. Every run records the rules it used in `results/analysis_runs.json`.

**Tech Stack:** Python 3.12 (numpy, scipy.ndimage, pandas, pytest), SvelteKit 2 / Svelte 5 (vitest), existing FastAPI engine and task worker.

**Spec:** `docs/superpowers/specs/2026-12-04-analysis-measurements-design.md`

## Global Constraints

- Work on a branch from `origin/desktop/resegment-guard`. All paths below are under `cellquant-v3/`.
- Requests that omit `background_scope`, `nuclear_quant_markers` and `cyto_quant_markers` must produce results bit-for-bit identical to before this plan. `tests/test_analysis_regression.py` is the proof and its reference file is not regenerated.
- The only non-additive results change: `{marker}_MCF` is not written for mitochondrial markers; `{marker}_MCF_Cyto` and `{marker}_CytoArea` replace it.
- Empty values are `NaN`, never `0`, wherever the spec says "empty".
- Column names exactly as in the spec: `{marker}_Nuc_Area`, `{marker}_Nuc_CTCF`, `{marker}_Nuc_Mean`, `{marker}_Cyto_Area`, `{marker}_Cyto_CTCF`, `{marker}_Cyto_Mean`, `{marker}_NucCyto_Ratio`, `has_nucleus`, `{marker}_MCF_Cyto`, `{marker}_CytoArea`.
- Request values exactly: `background_scope` is `"all_objects"` or `"kept_cells"`.
- No GPU and no real dataset folders in tests: synthetic images in temp directories whose path contains a space; Cellpose replaced by the existing stub fixtures.
- Never allocate by label value (use the labels present).
- Partial update (stale images only) must equal a full run bit-for-bit, including the new columns.
- Python: `D:/Users/adb/dev/lab-tools/CellQuantGUI/.venv/Scripts/python.exe`, from `cellquant-v3` with `PYTHONPATH="$PWD/src"`, `pytest -p no:cacheprovider`. Report every command's real exit code, captured before any pipe.
- Frontend: never `npm ci`; `npm run check` error and warning counts must not grow.

## Review Focus

1. A kept cell with a removed neighbour touching it: its background must not move when the neighbour is removed (test in Task 2).
2. A cell with no nucleus on a Nuc/Cyto or mitochondrial marker: flagged, values empty, row still present (Tasks 3, 4).
3. A nucleus that covers its whole cell: cytoplasm area zero gives empty cytoplasm values, not a division error (Tasks 3, 4).
4. An older request without the new fields after this plan: identical output (Task 2, Task 4).
5. A saved session carrying old default Nuc/Cyto ticks: reset once, never measured by surprise (Task 5).

---

### Task 1: Capture the comparison against the live app

**Files:**
- Modify: none (generates the git-ignored baseline that `tests/desktop/test_baseline_regression.py` reads)

**Interfaces:**
- Consumes: `scripts/baseline.py` (existing), the live app at `http://localhost:7860`, login `admin`.
- Produces: the baseline file at the path `scripts/baseline.py --help` names; later tasks must leave `test_baseline_regression.py` passing against it.

- [ ] **Step 1:** Copy the dataset to a fresh temp directory whose path contains a space (never scan a folder under the main checkout in place).
- [ ] **Step 2:** Run `python scripts/baseline.py` against the live app with the copied dataset and the `admin` login (password from the owner, passed by environment variable, never written to a file or a log).
- [ ] **Step 3:** Run `pytest tests/desktop/test_baseline_regression.py -p no:cacheprovider -v`. Expected: the test runs (not skipped) and passes on the unmodified branch. If it fails here, stop: the new app already differs from the old one and that must be understood first.

### Task 2: Background away from all segmented objects

**Files:**
- Modify: `src/cellquant/core/quantification/background.py` (`estimate_background`, the seven `_background_*` functions, `auto_detect_method`, `_cell_coverage`, `_bg_cv`)
- Modify: `src/cellquant/tasks/worker.py` (the `estimate_background(` call near line 832; request parsing near line 545; the run entry)
- Modify: `src/cellquant/api/schemas/` quantification request schema; `frontend/src/routes/quantification/request.ts` and its test
- Test: `tests/test_background_scope.py` (new), `tests/test_analysis_regression.py` (unchanged, must pass)

**Interfaces:**
- Produces: `estimate_background(image, masks, method="auto", *, exclude: Optional[np.ndarray] = None, ...) -> BackgroundResult`. `exclude` is a label or boolean array the same shape as `image`; `None` means today's behaviour exactly.
- Produces: request field `background_scope: Literal["all_objects", "kept_cells"] = "kept_cells"`; run-record key `background_scope` on each quantification entry.

- [ ] **Step 1: Write the failing tests** in `tests/test_background_scope.py`:

```python
def test_removed_neighbour_does_not_change_background(two_touching_cells):
    image, all_masks, kept_masks = two_touching_cells   # kept = cell 1 only; cell 2 is bright
    for method in METHODS:                               # all seven
        with_neighbour = estimate_background(image, all_masks, method)
        scoped = estimate_background(image, kept_masks, method, exclude=all_masks)
        assert _bg_for(scoped, 1) == pytest.approx(_bg_for(with_neighbour, 1), rel=1e-12), method

def test_exclude_none_is_unchanged(two_touching_cells):
    image, _, kept = two_touching_cells
    for method in METHODS:
        assert _same(estimate_background(image, kept, method),
                     estimate_background(image, kept, method, exclude=None))

def test_auto_method_does_not_switch_when_a_cell_is_removed(dense_field): ...
def test_ring_with_no_usable_pixels_falls_back_as_before(crowded_cell): ...
def test_worker_old_request_is_bit_identical(stub_cellpose, tiny_project): ...   # no background_scope
def test_worker_all_objects_records_scope_and_differs_where_expected(stub_cellpose, tiny_project): ...
def test_partial_update_equals_full_run_with_all_objects(stub_cellpose, tiny_project): ...
```

- [ ] **Step 2:** Run `pytest tests/test_background_scope.py -p no:cacheprovider -v`. Expected: FAIL (`exclude` is an unexpected keyword).
- [ ] **Step 3: Implement.** In each method the set of usable background pixels becomes `(masks == 0) & ~(exclude > 0)`; coverage and variation in `auto_detect_method` use `masks > 0 | exclude > 0`. In the worker, when the request says `"all_objects"`, pass the segmentation as loaded (before edge removal and QC) as `exclude`. Add `background_scope` to the schema (default `"kept_cells"`), to `quantRunChoices` (always `"all_objects"`) and to the run entry.
- [ ] **Step 4:** Run `pytest tests/test_background_scope.py tests/test_analysis_regression.py tests/test_analysis_fixes.py -p no:cacheprovider`. Expected: PASS. Run `npx vitest run src/routes/quantification`. Expected: PASS.
- [ ] **Step 5:** Add a second committed reference for the new default: extend `tests/test_analysis_regression.py` with a `"all_objects"` case generated from this commit (the existing `"kept_cells"` reference file stays untouched).
- [ ] **Step 6:** Commit: `feat(analysis): measure background away from every segmented object`

### Task 3: Shared nuclear statistics and cytoplasmic MCF

**Files:**
- Modify: `src/cellquant/core/quantification/ctcf.py` (`_calculate_nuclear_signal`, `calculate_ctcf_vectorized`, `QuantificationResult`, `results_to_dataframe`)
- Test: `tests/test_nuclear_regions.py` (new), `tests/test_analysis_fixes.py` (mitochondrial tests updated for the column change)

**Interfaces:**
- Produces: `nuclear_region_stats(marker_image: np.ndarray, cell_masks: np.ndarray, nuclear_masks: np.ndarray, cell_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]` returning `(nuclear_intensity, nuclear_area)` per entry of `cell_labels`, float64. Replaces `_calculate_nuclear_signal` (keep the old name as an alias).
- Produces: `QuantificationResult.cyto_area: Optional[np.ndarray]`, `QuantificationResult.mcf_cyto: Optional[np.ndarray]`.

- [ ] **Step 1: Write the failing tests** in `tests/test_nuclear_regions.py`:

```python
def test_stats_match_the_per_cell_loop_on_random_masks(rng): ...      # old loop kept in the test as the oracle
def test_two_nuclei_in_one_cell_are_summed(): ...
def test_nucleus_spanning_two_cells_is_split_by_cell(): ...
def test_nuclear_pixels_outside_every_cell_are_ignored(): ...
def test_sparse_huge_labels_use_little_memory():                       # labels {1, 2_000_000_000}
    ...; assert peak_bytes < 16 * 2**20

def test_mcf_cyto_is_corrected_ctcf_over_cytoplasm_area():
    # 20x20 cell, 10x10 nucleus, uniform background 100, cytoplasm 300, nucleus 500
    r = calculate_ctcf_vectorized(img, cells, 100.0, "TMRM", nuclear_masks=nuc, is_mitochondrial=True)
    assert r.cyto_area[0] == 300
    assert r.mcf_cyto[0] == pytest.approx(200.0)                       # (300-100)

def test_uncorrected_cell_has_empty_mcf_cyto(): ...                    # no nucleus -> NaN, mito_corrected False
def test_nucleus_covering_whole_cell_has_empty_mcf_cyto(): ...         # cyto area 0 -> NaN
def test_dataframe_has_mcf_cyto_and_no_mcf_for_mito_marker(): ...
def test_dataframe_keeps_mcf_for_ordinary_marker(): ...
```

- [ ] **Step 2:** Run `pytest tests/test_nuclear_regions.py -p no:cacheprovider -v`. Expected: FAIL (`nuclear_region_stats` not defined).
- [ ] **Step 3: Implement** `nuclear_region_stats` with `scipy.ndimage` sums over `np.where(nuclear_masks > 0, cell_masks, 0)` indexed by the labels present; set `cyto_area` and `mcf_cyto` in `calculate_ctcf_vectorized`; in `results_to_dataframe` write `{marker}_MCF_Cyto` and `{marker}_CytoArea` and omit `{marker}_MCF` when `is_mitochondrial`.
- [ ] **Step 4:** Run `pytest tests/test_nuclear_regions.py tests/test_analysis_fixes.py tests/test_analysis_regression.py -p no:cacheprovider`. Expected: PASS (regression reference has no mitochondrial marker, so it is unchanged).
- [ ] **Step 5:** Commit: `feat(analysis): mean cytoplasmic intensity for mitochondria-corrected cells`

### Task 4: Nuclear and cytoplasmic measurements in the engine

**Files:**
- Create: `src/cellquant/core/quantification/regions.py`
- Modify: `src/cellquant/core/quantification/ctcf.py` (`quantify_multiple_markers`, `results_to_dataframe`), `src/cellquant/tasks/worker.py` (request parsing; when nuclei are needed; run entry), quantification request schema, `src/cellquant/editor/stale.py` (nuclear-mask edits make results stale when region markers were measured)
- Test: `tests/test_region_measurements.py` (new)

**Interfaces:**
- Consumes: `nuclear_region_stats` (Task 3); the worker's existing nuclei source for mitochondrial correction (edited nuclear mask, else the automatic pass).
- Produces: `region_measurements(marker_image, cell_masks, nuclear_masks, cell_labels, background, *, per_cell_backgrounds=None, nuclear=False, cyto=False) -> dict[str, np.ndarray]` with keys among `Nuc_Area`, `Nuc_CTCF`, `Nuc_Mean`, `Cyto_Area`, `Cyto_CTCF`, `Cyto_Mean`, `NucCyto_Ratio`, `has_nucleus`.
- Produces: `quantify_multiple_markers(..., nuclear_quant_markers: Optional[List[str]] = None, cyto_quant_markers: Optional[List[str]] = None)`; request fields of the same names (default: none); run-record keys `nuclear_quant_markers`, `cyto_quant_markers`, and per image `nuclei_source`.

- [ ] **Step 1: Write the failing tests** in `tests/test_region_measurements.py`:

```python
def test_hand_computed_cell():
    # 20x20 cell (A=400), 10x10 nucleus (A_n=100), background 100, cytoplasm pixels 300, nuclear pixels 500
    m = region_measurements(img, cells, nuc, labels, 100.0, nuclear=True, cyto=True)
    assert m["Nuc_Area"][0] == 100 and m["Cyto_Area"][0] == 300
    assert m["Nuc_CTCF"][0] == pytest.approx(100 * (500 - 100))
    assert m["Cyto_CTCF"][0] == pytest.approx(300 * (300 - 100))
    assert m["Nuc_Mean"][0] == pytest.approx(400.0) and m["Cyto_Mean"][0] == pytest.approx(200.0)
    assert m["NucCyto_Ratio"][0] == pytest.approx(2.0)

def test_values_are_not_clamped_below_zero(): ...
def test_cell_without_nucleus_is_flagged_and_empty(): ...               # has_nucleus False, NaN, row kept
def test_nucleus_covering_whole_cell_has_empty_cyto_and_ratio(): ...
def test_ratio_empty_when_cyto_mean_not_positive(): ...
def test_per_cell_background_is_used(): ...
def test_cyto_ctcf_equals_mito_corrected_ctcf_before_clamp(): ...
def test_worker_request_without_region_fields_is_bit_identical(stub_cellpose, tiny_project): ...
def test_worker_refuses_region_markers_without_a_nuclear_channel(stub_cellpose, tiny_project): ...
def test_worker_uses_edited_nuclear_mask_when_present(stub_cellpose, tiny_project): ...
def test_run_record_lists_region_markers_and_nuclei_source(stub_cellpose, tiny_project): ...
def test_editing_a_nuclear_mask_marks_results_stale_when_region_markers_were_measured(...): ...
def test_partial_update_equals_full_run_with_region_markers(stub_cellpose, tiny_project): ...
```

- [ ] **Step 2:** Run `pytest tests/test_region_measurements.py -p no:cacheprovider -v`. Expected: FAIL (module `regions` not found).
- [ ] **Step 3: Implement** `regions.py` per the spec's table (NaN rules included); thread the two marker lists through `quantify_multiple_markers` into `results_to_dataframe`; in the worker, obtain nuclei whenever a mitochondrial, Nuc or Cyto marker is requested (one source per image), refuse with a plain message when no nuclear channel is configured, and record the fields in the run entry; extend staleness as tested.
- [ ] **Step 4:** Run `pytest tests/test_region_measurements.py tests/test_analysis_regression.py tests/editor -p no:cacheprovider`. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(analysis): nucleus-only and cytoplasm-only measurements per channel`

### Task 5: Channel table and results screens

**Files:**
- Modify: `frontend/src/routes/experiment/+page.svelte` (lines ~250: stop defaulting `isNuclearQuant` / `isCytoQuant` from the channel role; show the two columns), `frontend/src/lib/api/types.ts`, `frontend/src/routes/quantification/request.ts`, the session model that stores channel settings (one-time reset marker), results table flag/column handling
- Test: `frontend/src/routes/experiment/*.test.ts`, `frontend/src/routes/quantification/request.test.ts`, `tests/test_session_migration.py` (new)

**Interfaces:**
- Consumes: request fields from Tasks 2 and 4.
- Produces: `quantRunChoices(...)` returns `nuclear_quant_markers`, `cyto_quant_markers` (names of channels ticked) and `background_scope: "all_objects"`.

- [ ] **Step 1: Write the failing tests:**

```ts
it('new channels start with Nuc and Cyto off whatever their role', ...)
it('Nuc and Cyto are disabled with the reason shown when no nuclear channel is set', ...)
it('both Run buttons send the ticked channels and all_objects', ...)
it('a channel ticked Nuc and Cyto appears in both lists', ...)
```

```python
def test_saved_session_with_old_default_ticks_is_reset_once(tmp_path): ...
def test_reset_does_not_run_again_and_keeps_later_choices(tmp_path): ...
```

- [ ] **Step 2:** Run `npx vitest run src/routes/experiment src/routes/quantification` and `pytest tests/test_session_migration.py -p no:cacheprovider`. Expected: FAIL.
- [ ] **Step 3: Implement.** Column headers "Nucleus" and "Cytoplasm" with help text: "Measure this channel inside the nucleus" / "Measure this channel in the cell outside the nucleus"; the Results table shows the new columns and `has_nucleus` as a tag like the other flags.
- [ ] **Step 4:** Run the same commands plus `npm run check`. Expected: PASS; check counts not above the branch baseline.
- [ ] **Step 5:** Commit: `feat(frontend): choose nucleus and cytoplasm measurements per channel`

### Task 6: Lab note, parameter reference and end-to-end check

**Files:**
- Modify: `docs/analysis-changes-2026-12.md`
- Modify (only if the branch contains it): `src/cellquant/ai/kb/params.toml` and its generated files via `scripts/make_ai_kb.py`
- Test: `tests/test_analysis_measurements_e2e.py` (new)

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Write the failing end-to-end test:** a synthetic two-condition project with a nuclear channel, one mitochondrial marker and one marker ticked Nucleus and Cytoplasm, run through the worker with the app's request; assert the exact column set, the hand-computed values for one cell, `background_scope == "all_objects"` in the run record, and that a second identical run is bit-identical.
- [ ] **Step 2:** Run it. Expected: FAIL until Tasks 2 to 5 are merged on the branch, then PASS.
- [ ] **Step 3:** Write the three sections of the lab note (what it did, what it does now, which past runs are affected and how to tell from `results/analysis_runs.json`, what to re-run, what not to compare), each with the before/after numbers from the tests above.
- [ ] **Step 4:** Run the full suites: `pytest tests -p no:cacheprovider`, `npx vitest run`, `npm run check`, and `pytest tests/desktop/test_baseline_regression.py` (must still pass against the Task 1 capture, because that comparison uses the old rule). Expected: all PASS.
- [ ] **Step 5:** Commit: `docs(analysis): what changed in background, cytoplasmic MCF and region measurements`
