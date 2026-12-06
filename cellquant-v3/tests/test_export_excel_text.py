"""The Excel export stores text as text: a name starting with = + - @ is never a formula (Studio Panels Task 26)."""
import numpy as np
import pandas as pd
import pytest

openpyxl = pytest.importorskip("openpyxl", reason="no Excel writer in this environment (declared, but missing from this venv)")
load_workbook = openpyxl.load_workbook

from cellquant.api.routers.export import write_excel_text_safe


def test_text_cells_are_strings_and_numbers_are_unchanged(tmp_path):
    df = pd.DataFrame({
        "Condition": ["=HYPERLINK(\"http://x\",\"y\")", "+FCCP", "-ctrl", "@home", "plain"],
        "ImageSet": ["=1+1", "s2", "s3", "s4", "s5"],
        "CellID": [1, 2, 3, 4, 5],
        "TMRM_CTCF": [1.5, -2.25, np.nan, 1e6, 0.0],
        "is_outlier_TMRM": [False, True, False, False, True],
    })
    safe, plain = tmp_path / "safe.xlsx", tmp_path / "plain.xlsx"
    write_excel_text_safe(df, safe)
    df.to_excel(plain, index=False)

    ws = load_workbook(safe).active
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            assert cell.data_type != "f", (cell.coordinate, cell.value)
    assert ws["A2"].value == "=HYPERLINK(\"http://x\",\"y\")" and ws["A2"].data_type == "s"
    assert ws["B2"].value == "=1+1" and ws["B2"].data_type == "s"
    assert ws["A3"].value == "+FCCP"

    # Every value reads back as before; only formula-looking text changed type.
    back = pd.read_excel(safe)
    pd.testing.assert_frame_equal(back, df)
    before = load_workbook(plain).active
    assert before["A2"].data_type == "f"  # what the old export did
    for r in range(1, 7):
        for col in "CDE":
            assert ws[f"{col}{r}"].value == before[f"{col}{r}"].value
