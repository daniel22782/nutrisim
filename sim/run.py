"""Simulate people eating PhoenixGrade home cooking in their eating style.

python3 -m sim.run --name pilot --per-style 1 --days 7
Each person gets their own Nutriterm diary (every meal logged as a recipe, weight weekly).
"""
import argparse, csv, json, math, random, shutil, statistics as st, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from .common import STYLES, SPLIT, SPLIT_IF, RUNS, DATA, nt, diary_cfg, load_json, save_json

NUTS = ["calories", "protein", "fat", "carbs", "fiber", "sugar", "saturated_fat", "cholesterol", "sodium",
        "potassium", "calcium", "iron", "magnesium", "zinc", "vitamin_a", "vitamin_c", "vitamin_d",
        "vitamin_b12", "folate", "omega3"]
ACTIVITY = [("sedentary", 1.2, 0.30), ("light", 1.375, 0.35), ("moderate", 1.55, 0.25), ("active", 1.725, 0.10)]
START = date(2027, 1, 1)
EXTRA = None  # {"food_id", "grams", "name", "per100"}: one fixed item eaten every morning on top of the style
COMPENSATE = 0.0  # share of the extra item's calories taken back out of the day's meals


def rda(p):
    m, a = p["sex"] == "male", p["age"]
    return {"fiber": 38 if m else 25, "potassium": 3400 if m else 2600,
            "calcium": 1200 if (a > 70 or (not m and a > 50)) else 1000,
            "iron": 8 if (m or a > 50) else 18, "magnesium": 420 if m else 320, "zinc": 11 if m else 8,
            "vitamin_a": 900 if m else 700, "vitamin_c": 90 if m else 75, "vitamin_d": 20 if a > 70 else 15,
            "vitamin_b12": 2.4, "folate": 400, "protein": 0.8 * p["weight0"]}


def bmr(p, w):
    return 10 * w + 6.25 * p["height_cm"] - 5 * p["age"] + (5 if p["sex"] == "male" else -161)


def style_satiety(pool):
    """Model assumption: more protein and fibre -> people eat a little less when eating to appetite."""
    tot = {"calories": 0, "protein": 0, "fiber": 0}
    for slot, recs in pool.items():
        w = SPLIT.get(slot, 0.1)
        for r in recs:
            k = r["per_serving"]["calories"]
            tot["calories"] += w; tot["protein"] += w * r["per_serving"]["protein"] * 4 / k
            tot["fiber"] += w * r["per_serving"]["fiber"] * 1000 / k
    pp, fib = tot["protein"] / tot["calories"], tot["fiber"] / tot["calories"]
    return max(0.88, min(1.05, 1 - 0.5 * (pp - 0.16) - 0.004 * (fib - 12))), pp, fib


def make_people(per_style, seed):
    rnd = random.Random(seed)
    people = []
    for style in STYLES:
        for i in range(per_style):
            sex = rnd.choice(["male", "female"])
            h = rnd.gauss(176, 7) if sex == "male" else rnd.gauss(163, 6.5)
            bmi = max(19.5, min(38, rnd.gauss(27, 4)))
            act = rnd.choices(ACTIVITY, weights=[a[2] for a in ACTIVITY])[0]
            people.append({"id": f"{style}-{i+1:02d}", "style": style, "sex": sex, "age": rnd.randint(22, 68),
                           "height_cm": round(h, 1), "weight0": round(bmi * (h / 100) ** 2, 1),
                           "activity": act[0], "act_factor": act[1],
                           "bias": round(max(-0.12, min(0.15, rnd.gauss(0.02, 0.06))), 3)})
    return people


def simulate(p, pool, satiety, days, out, seed, log_diary=True):
    rnd = random.Random(f"{seed}-{p['id']}")
    split = SPLIT_IF if p["style"] == "if_16_8" else SPLIT
    cfg = diary_cfg(out / "diaries" / p["id"]) if log_diary else None
    if cfg:
        nt(cfg, "profile", "set", "--age", p["age"], "--sex", p["sex"], "--height-cm", p["height_cm"], "--activity",
           p["activity"] if p["activity"] != "active" else "active")
    diary_ids, recent, rows = {}, [], []
    w = p["weight0"]
    for d in range(days):
        day = START + timedelta(days=d)
        tdee = bmr(p, w) * p["act_factor"]
        target = tdee * (1 + p["bias"]) * satiety * max(0.75, rnd.gauss(1, 0.08))
        tot = {k: 0.0 for k in NUTS}
        meals = []
        if EXTRA:
            f = EXTRA["grams"] / 100.0
            for k in NUTS:
                tot[k] += EXTRA["per100"].get(k, 0.0) * f
            target -= COMPENSATE * EXTRA["per100"]["calories"] * f
            meals.append(f"extra:{EXTRA['food_id']}x{EXTRA['grams']}g")
            if cfg:
                nt(cfg, "log", "--id", EXTRA["food_id"], "--grams", EXTRA["grams"], "--meal", "Breakfast", "--date", day.isoformat())
        for slot, share in split.items():
            opts = pool[slot]
            fresh = [r for r in opts if r["id"] not in recent[-(3 * len(split)):]] or opts
            r = rnd.choice(fresh)
            recent.append(r["id"])
            qty = max(0.5, min(2.5, round(target * share / r["per_serving"]["calories"] / 0.05) * 0.05))
            for k in NUTS:
                tot[k] += r["per_serving"].get(k, 0.0) * qty
            meals.append(f"{slot}:{r['id']}x{qty:.2f}")
            if cfg:
                if r["id"] not in diary_ids:
                    merged = {}
                    for g in r["ingredients"]:  # Nutriterm wants one line per food
                        merged[g["food_id"]] = merged.get(g["food_id"], 0) + g["grams"]
                    res = nt(cfg, "recipe", "create", r["name"], "--servings", r["servings"],
                             *sum((["--ingredient", f"{fid}:{gr:.1f}"] for fid, gr in merged.items()), []))
                    diary_ids[r["id"]] = res["id"]
                meal = {"breakfast": "Breakfast", "lunch": "Lunch", "dinner": "Dinner", "snack": "Snacks"}[slot]
                grams = qty * sum(g["grams"] for g in r["ingredients"]) / r["servings"]
                nt(cfg, "log", f"--id={diary_ids[r['id']]}", "--grams", f"{grams:.1f}", "--meal", meal, "--date", day.isoformat())
        if cfg and d % 7 == 0:
            nt(cfg, "weight", round(w, 2), "--date", day.isoformat())
        rows.append({"person": p["id"], "style": p["style"], "day": d + 1, "date": day.isoformat(),
                     "weight_kg": round(w, 3), "tdee": round(tdee), **{k: round(v, 2) for k, v in tot.items()},
                     "meals": " ".join(meals)})
        w += (tot["calories"] - tdee) / 7700.0
    if cfg:
        nt(cfg, "weight", round(w, 2), "--date", (START + timedelta(days=days)).isoformat())
    p = dict(p, weight_end=round(w, 2))
    return p, rows


def summarise(people, rows, satiety_info):
    by = {}
    for p in people:
        by.setdefault(p["style"], []).append(p)
    daily = {}
    for r in rows:
        daily.setdefault(r["person"], []).append(r)
    out = {}
    for style, ps in by.items():
        s = {"label": STYLES[style][0], "people": len(ps), "satiety_factor": round(satiety_info[style][0], 3),
             "pool_protein_pct": round(satiety_info[style][1] * 100, 1), "pool_fiber_per_1000kcal": round(satiety_info[style][2], 1)}
        dw = [p["weight_end"] - p["weight0"] for p in ps]
        s["weight_change_kg_mean"] = round(st.mean(dw), 2)
        s["weight_change_kg_range"] = [round(min(dw), 2), round(max(dw), 2)]
        avg = {k: [] for k in NUTS}
        cover = {}
        hits = {"sodium_over_2300": [], "satfat_over_10pct": [], "fiber_met": []}
        for p in ps:
            rs = daily[p["id"]]
            m = {k: st.mean(r[k] for r in rs) for k in NUTS}
            for k in NUTS:
                avg[k].append(m[k])
            for k, v in rda(p).items():
                cover.setdefault(k, []).append(m[k] / v)
            hits["sodium_over_2300"].append(sum(r["sodium"] > 2300 for r in rs) / len(rs))
            hits["satfat_over_10pct"].append(sum(r["saturated_fat"] * 9 > 0.10 * r["calories"] for r in rs) / len(rs))
            hits["fiber_met"].append(sum(r["fiber"] >= rda(p)["fiber"] for r in rs) / len(rs))
        s["daily_mean"] = {k: round(st.mean(v), 1) for k, v in avg.items()}
        s["macro_pct"] = {k: round(s["daily_mean"][k] * f / s["daily_mean"]["calories"] * 100, 1)
                          for k, f in (("protein", 4), ("carbs", 4), ("fat", 9), ("saturated_fat", 9))}
        s["rda_coverage_pct"] = {k: round(st.mean(v) * 100) for k, v in cover.items()}
        s["share_of_days"] = {k: round(st.mean(v) * 100) for k, v in hits.items()}
        out[style] = s
    return out


def verify(out, rows, sample=20):
    """Cross-check: Nutriterm's own day totals vs the simulator's."""
    rnd = random.Random(1)
    diffs = []
    for r in rnd.sample(rows, min(sample, len(rows))):
        d = nt(out / "diaries" / r["person"] / "nutriterm.toml", "summary", "--date", r["date"])
        diffs.append(abs(d["totals"]["calories"] - r["calories"]) / r["calories"] * 100)
    return round(max(diffs), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pilot")
    ap.add_argument("--per-style", type=int, default=1)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--no-diary", action="store_true", help="skip Nutriterm logging (fast, for long runs)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--extra", help="FOOD_ID:GRAMS eaten every morning on top of the style, e.g. 173944:118 (banana)")
    ap.add_argument("--compensate", type=float, default=0.0, help="0..1 share of the extra calories eaten less at meals")
    ap.add_argument("--styles", help="comma-separated styles to run (people are still drawn as in the full run)")
    ap.add_argument("--no-satiety", action="store_true", help="control run: no appetite effect from protein/fibre")
    a = ap.parse_args()
    recipes = load_json(DATA / "recipes.json", [])
    pools = {}
    for r in recipes:
        pools.setdefault(r["style"], {}).setdefault(r["slot"], []).append(r)
    for style, (_, _, slots) in STYLES.items():
        missing = [s for s in slots if not pools.get(style, {}).get(s)]
        if missing:
            raise SystemExit(f"recipe pool for {style} has no {missing}: run sim.recipes first")
    satiety = {s: style_satiety(pools[s]) for s in STYLES}
    if a.no_satiety:
        satiety = {s: (1.0, v[1], v[2]) for s, v in satiety.items()}
    out = RUNS / a.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    people = make_people(a.per_style, a.seed)
    if a.styles:
        people = [p for p in people if p["style"] in a.styles.split(",")]
    global EXTRA, COMPENSATE
    if a.extra:
        from .recipes import food_detail
        fid, grams = a.extra.split(":")
        foods = load_json(DATA / "foods.json", {})
        fd = food_detail(int(fid), foods)
        EXTRA = {"food_id": int(fid), "grams": float(grams), "name": fd["description"], "per100": fd["per100"]}
        COMPENSATE = a.compensate
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda p: simulate(p, pools[p["style"]], satiety[p["style"]][0], a.days, out, a.seed,
                                             not a.no_diary), people))
    people = [r[0] for r in res]
    rows = [x for r in res for x in r[1]]
    with open(out / "people.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(people[0])); wr.writeheader(); wr.writerows(people)
    with open(out / "daily.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    summary = {"name": a.name, "days": a.days, "people": len(people), "seed": a.seed, "recipes": len(recipes),
               "styles": summarise(people, rows, satiety), "runtime_s": round(time.time() - t0, 1)}
    if not a.no_diary:
        summary["nutriterm_check_max_kcal_diff_pct"] = verify(out, rows)
    save_json(out / "summary.json", summary)
    print(f"{len(people)} people x {a.days} days in {summary['runtime_s']} s -> {out}  (Nutriterm cross-check max diff: {summary.get('nutriterm_check_max_kcal_diff_pct')}%)")
    for k, s in summary["styles"].items():
        d = s["daily_mean"]
        print(f"{s['label']:<18} {s['weight_change_kg_mean']:+6.2f} kg  {d['calories']:5.0f} kcal  P{s['macro_pct']['protein']:4.1f}% "
              f"C{s['macro_pct']['carbs']:4.1f}% F{s['macro_pct']['fat']:4.1f}%  fibre {d['fiber']:4.0f} g  Na {d['sodium']:5.0f} mg")


if __name__ == "__main__":
    main()
