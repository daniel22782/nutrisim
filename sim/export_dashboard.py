"""Export simulation results as JSON files for the dashboard: {rows, meta}, with this script's own text in meta.

python3 -m sim.export_dashboard  -> runs/dashboard/*.json
"""
import csv, json, statistics as st
from collections import defaultdict
from pathlib import Path
from .common import STYLES, RUNS, DATA

HERE = Path(__file__).resolve()
OUT = RUNS / "dashboard"
NUTS = ["fiber", "potassium", "calcium", "magnesium", "iron", "folate", "vitamin_c", "vitamin_d", "vitamin_b12"]


def meta(inputs):
    return [{"label": HERE.name, "value": HERE.read_text(), "type": "code", "lang": "python"},
            {"label": "Input", "value": ", ".join(inputs)}]


def weekly(run):
    w = defaultdict(lambda: defaultdict(list))
    start = {}
    with open(RUNS / run / "daily.csv") as f:
        for r in csv.DictReader(f):
            d = int(r["day"])
            if d == 1:
                start[r["person"]] = float(r["weight_kg"])
            if d % 7 == 1:
                w[r["style"]][(d - 1) // 7].append((r["person"], float(r["weight_kg"])))
    rows = []
    for style, weeks in w.items():
        for wk, vals in sorted(weeks.items()):
            rows.append({"style": STYLES[style][0], "week": wk, "run": run,
                         "change_kg": round(st.mean(v - start[p] for p, v in vals), 2)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    year = json.loads((RUNS / "year" / "summary.json").read_text())
    ctrl = json.loads((RUNS / "year-control" / "summary.json").read_text())
    styles = []
    for k, s in year["styles"].items():
        row = {"style": s["label"], "weight_change_kg": s["weight_change_kg_mean"],
               "weight_min_kg": s["weight_change_kg_range"][0], "weight_max_kg": s["weight_change_kg_range"][1],
               "control_weight_change_kg": ctrl["styles"][k]["weight_change_kg_mean"],
               "appetite_factor": s["satiety_factor"], "kcal_per_day": s["daily_mean"]["calories"],
               "protein_pct": s["macro_pct"]["protein"], "carbs_pct": s["macro_pct"]["carbs"], "fat_pct": s["macro_pct"]["fat"],
               "satfat_pct": s["macro_pct"]["saturated_fat"], "fiber_g": s["daily_mean"]["fiber"],
               "sodium_mg": s["daily_mean"]["sodium"], "days_sodium_over_2300_pct": s["share_of_days"]["sodium_over_2300"],
               "days_satfat_over_10pct_pct": s["share_of_days"]["satfat_over_10pct"],
               "days_fiber_met_pct": s["share_of_days"]["fiber_met"]}
        for n in NUTS:
            row[f"cov_{n}"] = s["rda_coverage_pct"][n]
        styles.append(row)
    (OUT / "styles.json").write_text(json.dumps({"rows": styles, "meta": meta(["runs/year/summary.json", "runs/year-control/summary.json"])}))
    curves = weekly("year") + weekly("year-control")
    (OUT / "weight_weeks.json").write_text(json.dumps({"rows": curves, "meta": meta(["runs/year/daily.csv", "runs/year-control/daily.csv"])}))
    recipes = json.loads((DATA / "recipes.json").read_text())
    rrows = [{"id": r["id"], "style": STYLES[r["style"]][0], "meal": r["slot"], "name": r["name"], "minutes": r.get("minutes"),
              "kcal": round(r["per_serving"]["calories"]), "protein_g": round(r["per_serving"]["protein"]),
              "carbs_g": round(r["per_serving"]["carbs"]), "fat_g": round(r["per_serving"]["fat"]),
              "fiber_g": round(r["per_serving"]["fiber"], 1), "sodium_mg": round(r["per_serving"]["sodium"])} for r in recipes]
    (OUT / "recipes.json").write_text(json.dumps({"rows": rrows, "meta": meta(["data/recipes.json"])}))
    info = [{"recipes": len(recipes), "people": year["people"], "days": year["days"],
             "diary_days": year["people"] * year["days"], "styles": len(year["styles"]),
             "nutriterm_check_max_diff_pct": year.get("nutriterm_check_max_kcal_diff_pct")}]
    (OUT / "run_info.json").write_text(json.dumps({"rows": info, "meta": meta(["runs/year/summary.json", "data/recipes.json"])}))
    variants = []
    for run, label in [("year", "16:8 as simulated"), ("year-banana-half", "+ banana, eats half of it back at meals"),
                       ("year-banana", "+ banana on top of everything")]:
        p = RUNS / run / "summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())["styles"]["if_16_8"]
        variants.append({"variant": label, "weight_change_kg": s["weight_change_kg_mean"], "kcal_per_day": s["daily_mean"]["calories"],
                         "fiber_g": s["daily_mean"]["fiber"], "cov_fiber": s["rda_coverage_pct"]["fiber"],
                         "cov_potassium": s["rda_coverage_pct"]["potassium"], "cov_magnesium": s["rda_coverage_pct"]["magnesium"],
                         "days_fiber_met_pct": s["share_of_days"]["fiber_met"]})
    (OUT / "banana.json").write_text(json.dumps({"rows": variants, "meta": meta(["runs/year/summary.json", "runs/year-banana-half/summary.json", "runs/year-banana/summary.json"])}))
    print("wrote", [p.name for p in OUT.iterdir()])


if __name__ == "__main__":
    main()
