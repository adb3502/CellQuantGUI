# Regression baseline

The reference for "the Windows app gives the same answers as the Docker app".
It is captured **from the live Docker app**, which needs a CellQuant login, so it
is not captured by the build or by the tests. Until a capture is committed here
`tests/desktop/test_baseline_regression.py` skips.

Do not capture the reference from the Windows `.venv` or desktop engine and
present it as the Docker reference: it would only prove the engine agrees with itself.

## Capture (once, from the Docker app)

Copy the dataset to a scratch folder first (a scan writes `session.json` and lock
files into the sibling `_output` folder), mount or copy it where the container sees
it, then, with the Docker app running on port 7860:

    python scripts/baseline.py capture \
        --url http://127.0.0.1:7860 --user <user> --password <password> \
        --folder "<dataset folder as the container sees it>" \
        --torch-version "<torch version inside the container>" \
        --out tests/fixtures/baseline/<name>

It scans the folder, assigns channel roles the way the experiment page does,
runs segmentation then quantification with the app's default parameters, and saves

    <name>/masks/<condition>/<image>.npy    label mask per image
    <name>/results.parquet                  quantification table (from the CSV export, read back with round-trip float precision)
    <name>/params.json                      every parameter sent, engine version, torch version, scanned conditions

Segmentation needs the GPU and takes minutes. Keep the dataset small, since masks
and table are committed. The images themselves are not (keep your own copy).

## Check

    # identity (G7), no GPU: quantify the baseline masks again, every column must be exactly equal (except `*_StdIntensity`, see below)
    python scripts/baseline.py compare --baseline tests/fixtures/baseline/<name> \
        --images "<local copy of the dataset>" --check identity

    # segmentation tolerance: capture the same folder from the engine under test, then
    python scripts/baseline.py compare --baseline tests/fixtures/baseline/<name> \
        --candidate <new capture dir> --check segmentation

Identity is exact for every column except the per-cell `*_StdIntensity`, which is compared
to 1e-12 relative and reported under `relaxed_columns` (`--strict` makes it exact too). Measured
on a capture from the desktop engine: the same masks, images and code, re-quantified in a fresh
process, differed only in that column, in 234 of 1345 cells, by about 3e-14 absolute (2.7e-16
relative); two fresh processes agreed bit for bit. The cause is a working hypothesis, not
demonstrated: the analysis takes `np.std` of views into one large gathered array (scipy
`labeled_comprehension`), and NumPy's SIMD summation order may depend on the memory alignment of
those views, which differs between the engine's worker thread and another process. A plain
`np.std` over aligned and unaligned views did not reproduce it in review. Any other column
drifting, even by one ulp, makes `compare` fail.

`compare` prints a JSON report and exits 1 on failure. Segmentation passes when,
per image, the cell count is within 2 % (at least 1) and the mean best-match IoU of
the baseline cells against the candidate cells is at least 0.90.

The same checks run under pytest:

    set CELLQUANT_BASELINE_IMAGES=<local copy of the dataset>
    set CELLQUANT_BASELINE_CANDIDATE=<new capture dir>
    pytest tests/desktop/test_baseline_regression.py -q -p no:cacheprovider -m "slow or not slow"
