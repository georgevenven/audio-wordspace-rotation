"""Every v3/v4 cell as one readable table."""
import csv
R = list(csv.DictReader(open("v3_v4_asked_once.csv")))
with open("V3_V4_ASKED_ONCE.md", "w") as f:
    f.write("# Asked-once scores for every saved v3 and v4 result\n\nMean % [95% class-level CI]. No new runs. Blank = the test had only one presentation, or no option-1 rate was defined. `nosig` = correction with the plain-placeholder prompt, not random vectors.\n\nMistral caveat: v3/v4 read its options one token before it actually answers (see REPORT.md).\n")
    last = None
    for r in R:
        k = (r["version"], r["file"])
        if k != last: f.write(f"\n## {r['version']}: {r['file']}\n\n| Cell | Chance | Asked once | nosig-corrected | Both orders | Picks option 1 (%) |\n|---|---|---|---|---|---|\n"); last = k
        f.write(f"| {r['cell'].replace('|', '/')} | {r['chance_pct']} | {r['asked_once_pct']} | {r['nosig_corrected_pct']} | {r['both_orders_pct']} | {r['option1_rate_pct']} |\n")
