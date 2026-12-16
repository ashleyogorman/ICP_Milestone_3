import sys

import pandas as pd

# Alex
RES = sys.argv[1] if len(sys.argv) > 1 else "results/t1"
t = pd.read_csv(f"{RES}/test_summary.csv")
CONFIG_NAMES = {"deployed": "Deployed", "alternative": "Alternative"}


def v(config, level, col):
    return t[(t.config == config) & (t.level == level)].iloc[0][col]


def para(text):
    print(text + "\n")


def caption(text):
    print(text)


def table(header, rows, widths=None):
    print("\t".join(header))
    for row in rows:
        print("\t".join(row))
    print()


def figure(path, text):
    print(f"[picture: {path}]")
    print(text + "\n")


L = ["L0", "L1", "L2", "L3", "L4"]
dep0, dep3 = v("deployed", "L0", "field exact match (%)"), v("deployed", "L3", "field exact match (%)")
alt0, alt3 = v("alternative", "L0", "field exact match (%)"), v("alternative", "L3", "field exact match (%)")

para(
    "Replaces the paragraph that starts \"The numbers below come from the same laptop setup\":"
)
para(
    "The numbers below come from the VM's Tesseract 4.1 with the tessdata_fast model, the same engine as T2 and T3. "
    f"At L0 the deployed configuration scores {dep0:.2f}% (Milestone 2 test result: 63.23%)."
)
para(f"Initialization table, last cell of the row \"Field exact match of that configuration, test slice\": {alt0:.2f}% (T1)")

rows = []
for c in CONFIG_NAMES:
    for lv in L:
        rows.append([CONFIG_NAMES[c], lv] + [f"{v(c, lv, col):.2f}" for col in (
            "field exact match (%)", "assertion pass rate (%)", "A1 id_format (%)", "A2 id_matches_date (%)",
            "A3 valid_date (%)", "A4 valid_gender (%)", "field rule pass rate (%)")] + [f"{v(c, lv, 'mean latency (s)'):.2f}"])
caption("Table 1. Test slice, 2,000 cards. FEM is field exact match. Pass is the share of cards on which all four assertions "
        "pass, using the fields found with the answer-key boxes; A1 to A4 are the pass rates of each assertion. Rule is the "
        "label-free field rule's pass rate. Time is the mean seconds per card for preprocessing and OCR.")
table(["Config", "Level", "FEM", "Pass", "A1", "A2", "A3", "A4", "Rule", "Time"], rows)

fields = ["name", "gender", "ethnicity", "year", "month", "day", "address", "id_number"]
rows = []
for c in CONFIG_NAMES:
    for lv in L:
        rows.append([CONFIG_NAMES[c], lv] + [f"{v(c, lv, f + ' (%)'):.2f}" for f in fields])
caption("Table 2. Field exact match per field, test slice.")
table(["Config", "Level", "Name", "Gender", "Ethnicity", "Year", "Month", "Day", "Address", "ID"], rows)

figure(f"{RES}/test_drops.png", "Figure 1. Drop from L0, in percentage points, of field exact match, assertion pass rate "
       "and field rule pass rate, for each configuration.")
figure(f"{RES}/test_fields.png", "Figure 2. Field exact match per field at each drift level.")


def keep(c, f):
    return 100 * v(c, "L3", f + " (%)") / v(c, "L0", f + " (%)")


def lost(c, f, lv="L2"):
    return v(c, "L0", f + " (%)") - v(c, lv, f + " (%)")


dep_keep = {f: keep("deployed", f) for f in fields}
mid = [dep_keep[f] for f in ("ethnicity", "gender", "year", "month")]
para("Answers")
para(
    "(i) Which fields fail first. The name fails first in both configurations. Measured as the share of a field's clean "
    f"accuracy that is left at L3, the deployed configuration keeps {dep_keep['name']:.0f}% of its name accuracy and the "
    f"alternative {keep('alternative', 'name'):.0f}%, the lowest of any field. Names are long runs of rare characters with "
    "many strokes, the strokes are the first to blur together, and one wrong character makes the whole field wrong. "
    f"The address fails next: the deployed configuration keeps {dep_keep['address']:.0f}% of it and the alternative "
    f"{keep('alternative', 'address'):.0f}% at L3, for the same reason. The day and the ID number come next (the deployed "
    f"configuration keeps {dep_keep['day']:.0f}% and {dep_keep['id_number']:.0f}%), because the day is one or two small "
    "digits that blur into the character for month next to it, and the ID needs all 18 digits right. Ethnicity, gender, "
    f"year and month hold up best ({min(mid):.0f}% to {max(mid):.0f}% kept), since they are short and common."
)
dep_pass3, alt_pass3 = v("deployed", "L3", "assertion pass rate (%)"), v("alternative", "L3", "assertion pass rate (%)")
para(
    "(ii) When the assertion pass rate stops tracking accuracy. Up to L2 the pass rate falls along with accuracy, and often "
    f"faster: by L2 the alternative loses {v('alternative', 'L0', 'assertion pass rate (%)') - v('alternative', 'L2', 'assertion pass rate (%)'):.1f} "
    f"points of pass rate against {alt0 - v('alternative', 'L2', 'field exact match (%)'):.1f} points of field exact match. "
    "A card passes only if all four assertions pass, and A2 needs all 18 ID digits plus the year, month and day to be right "
    f"at once, so a few small errors fail the card. At L3 the pass rate is near its floor in both configurations "
    f"({dep_pass3:.2f}% and {alt_pass3:.2f}%) while field exact match is still {dep3:.1f}% and {alt3:.1f}%. From L3 to L4 "
    f"accuracy falls another {dep3 - v('deployed', 'L4', 'field exact match (%)'):.1f} to "
    f"{alt3 - v('alternative', 'L4', 'field exact match (%)'):.1f} points, but the pass rate can only fall about "
    f"{max(dep_pass3, alt_pass3):.0f} more. So the pass rate stops tracking accuracy at L3."
    + (f" At L3 it also ranks the two configurations the wrong way round: the alternative is {alt3 - dep3:.1f} points more "
       "accurate but has a slightly lower pass rate." if alt_pass3 < dep_pass3 and alt3 > dep3 else "")
    + f" The field rule behaves the same way. It agrees with the label-based assertions on more cards as drift grows "
    f"({v('deployed', 'L0', 'rule agrees with assertions (%)'):.1f}% at L0 and {v('deployed', 'L3', 'rule agrees with assertions (%)'):.1f}% "
    "at L3 for the deployed configuration), but only because both fail almost every card."
)
alt_above = all(v("alternative", lv, "field exact match (%)") > v("deployed", lv, "field exact match (%)") for lv in L)
para(
    "(iii) Is the alternative more robust, and at what cost in speed. "
    + ("Yes. It is more accurate than the deployed configuration at every level: " if alt_above else "Mostly. ")
    + f"by {alt0 - dep0:.1f} points at L0, "
    f"{v('alternative', 'L2', 'field exact match (%)') - v('deployed', 'L2', 'field exact match (%)'):.1f} at L2 and "
    f"{alt3 - dep3:.1f} at L3 ({alt3:.1f}% against {dep3:.1f}%), and "
    f"{v('alternative', 'L4', 'field exact match (%)') - v('deployed', 'L4', 'field exact match (%)'):.1f} at L4, where "
    f"almost nothing is read correctly. In points lost from L0 it degrades faster ({alt0 - alt3:.1f} against "
    f"{dep0 - dep3:.1f} points by L3) because it has more to lose, but it stays above the deployed configuration, which is "
    "what matters when choosing what to serve under drift, so it is the configuration T3 switches to. It costs nothing "
    f"in speed: its mean time per card was {v('alternative', 'L0', 'mean latency (s)'):.2f} s against "
    f"{v('deployed', 'L0', 'mean latency (s)'):.2f} s at L0 and {v('alternative', 'L3', 'mean latency (s)'):.2f} s against "
    f"{v('deployed', 'L3', 'mean latency (s)'):.2f} s at L3, because the flattened card is smaller than the photo and the "
    "median filter takes under 1 ms."
)
