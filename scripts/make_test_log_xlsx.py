"""Builds logs/Week4_Test_Log.xlsx from logs/Week4_Test_Log.csv and results/week4/*.csv (Summary uses formulas).
The .xlsx is generated, not tracked in Git:  python scripts/make_test_log_xlsx.py"""
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.formatting.rule import CellIsRule
from openpyxl.utils import get_column_letter
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
log = pd.read_csv(ROOT / "logs" / "Week4_Test_Log.csv", encoding="utf-8-sig")
wb = Workbook(); S = wb.active; S.title = "Summary"
hdr = PatternFill("solid", fgColor="1F3A57"); white = Font(bold=True, color="FFFFFF")

def sheet(name, df, widths=None):
    ws = wb.create_sheet(name); ws.append(list(df.columns))
    for c in ws[1]: c.fill, c.font = hdr, white
    for r in df.itertuples(index=False): ws.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in r])
    for i, col in enumerate(df.columns, 1):
        w = (widths or {}).get(col, min(60, max(10, int(df[col].astype(str).str.len().quantile(0.9)) + 2)))
        ws.column_dimensions[get_column_letter(i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"; return ws

ws = sheet("Test_Log", log, {"description": 52, "input": 40, "expected": 30, "actual": 30, "notes": 24})
n = len(log) + 1
ws.conditional_formatting.add(f"G2:G{n}", CellIsRule(operator="equal", formula=['"PASS"'], fill=PatternFill("solid", bgColor="C6EFCE")))
ws.conditional_formatting.add(f"G2:G{n}", CellIsRule(operator="equal", formula=['"FAIL"'], fill=PatternFill("solid", bgColor="FFC7CE")))

S["A1"], S["A1"].font = "Campus FAQ Assistant: Week 4 test log summary", Font(bold=True, size=14)
S.append([]); S.append(["Category", "Tests", "Passed", "Failed", "Pass rate"])
for c in S[3]: c.fill, c.font = hdr, white
for i, cat in enumerate(dict.fromkeys(log.category), 4):
    S.append([cat, f'=COUNTIF(Test_Log!$B$2:$B${n},A{i})', f'=COUNTIFS(Test_Log!$B$2:$B${n},A{i},Test_Log!$G$2:$G${n},"PASS")', f"=B{i}-C{i}", f"=C{i}/B{i}"])
t = 4 + log.category.nunique(); S.append(["Total", f"=SUM(B4:B{t-1})", f"=SUM(C4:C{t-1})", f"=SUM(D4:D{t-1})", f"=C{t}/B{t}"])
for c in S[t]: c.font = Font(bold=True)
for r in range(4, t + 1): S[f"E{r}"].number_format = "0.0%"
S.append([]); S.append(["Note: these are functional and data-integrity tests (does the system behave as specified). Accuracy results are in the Final_Summary sheet."])
S.column_dimensions["A"].width = 30
for col in "BCDE": S.column_dimensions[col].width = 12

R = ROOT / "results" / "week4"
fs = pd.read_csv(R / "final_summary.csv", encoding="utf-8-sig").round(4)
sheet("Final_Summary", fs[["method", "setting", "threshold", "n", "overall_accuracy", "overall_ci_low", "overall_ci_high", "in_scope_answer_accuracy", "top1_ranking_accuracy", "top3_accuracy", "precision", "recall", "f1", "fallback_rate", "false_acceptance_rate", "false_rejection_rate", "wrong_answer_rate", "median_ms", "p95_ms"]])
sheet("Final_By_Type", pd.read_csv(R / "final_by_type.csv", encoding="utf-8-sig"))
sheet("Tuning_Sweep_TFIDF", pd.read_csv(R / "tuning_sweep_tfidf.csv", encoding="utf-8-sig").round(4))
sheet("Tuning_Sweep_Baseline", pd.read_csv(R / "tuning_sweep_keyword_baseline.csv", encoding="utf-8-sig").round(4))
sheet("Final_Per_Question", pd.read_csv(R / "final_per_question.csv", encoding="utf-8-sig"), {"query_text": 55, "error_category": 55})
sheet("Albanian_Stress", pd.read_csv(R / "albanian_stress.csv", encoding="utf-8-sig"), {"query_text": 55})
wb.save(ROOT / "logs" / "Week4_Test_Log.xlsx"); print("saved")
