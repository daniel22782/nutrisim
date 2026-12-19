"""Build the PhoenixGrade recipe pool with the local LLM and match ingredients to USDA foods via Nutriterm.

python3 -m sim.recipes --per-slot breakfast=3,lunch=4,dinner=5,snack=2 [--styles keto,vegan]
Resumable: recipes already in data/recipes.json count toward the target.
"""
import argparse, random, re, sys, time
from .common import STYLES, PHOENIXGRADE, TRACK, ALIAS_IDS, DATA, chat, nt, kitchen, load_json, save_json

RECIPES = DATA / "recipes.json"
MATCHES = DATA / "ingredient_matches.json"
FOODS = DATA / "foods.json"

RECIPE_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "servings": {"type": "integer"},
        "minutes": {"type": "integer"},
        "ingredients": {"type": "array", "items": {"type": "object", "properties": {
            "item": {"type": "string"},
            "usda_query": {"type": "string"},
            "grams": {"type": "number"}}, "required": ["item", "usda_query", "grams"]}},
        "method": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["name", "servings", "minutes", "ingredients", "method"],
}
PICK_SCHEMA = {"type": "object", "properties": {"index": {"type": "integer"}}, "required": ["index"]}

VARIETY = ["chicken", "beef", "pork", "fish", "shrimp", "eggs", "beans", "lentils", "tofu", "turkey",
           "Mexican-inspired", "Italian-inspired", "Asian-inspired", "Southern", "Middle Eastern-inspired",
           "Indian-inspired", "sheet-pan", "one-pot", "slow cooker", "skillet", "salad", "soup", "bowl",
           "sandwich or wrap", "grill", "make-ahead", "15-minute", "Cajun", "Greek", "breakfast-for-dinner"]
SLOT_HINT = {
    "breakfast": "a breakfast",
    "lunch": "a lunch (can be packed or made at home)",
    "dinner": "a dinner",
    "snack": "a snack (small, one serving is 100-350 kcal)",
}
KCAL_RANGE = {"breakfast": (200, 900), "lunch": (300, 1100), "dinner": (350, 1300), "snack": (70, 450)}
ANIMAL = {"Poultry Products", "Beef Products", "Pork Products", "Finfish and Shellfish Products",
          "Lamb, Veal, and Game Products", "Sausages and Luncheon Meats"}
DAIRY_EGG = {"Dairy and Egg Products"}


def recipe_prompt(style, slot, existing, hint):
    label, desc, _ = STYLES[style]
    taken = "; ".join(existing[-40:]) or "none yet"
    return [
        {"role": "system", "content": "You write practical home recipes with accurate gram weights. Reply only with JSON."},
        {"role": "user", "content": (
            f"{PHOENIXGRADE}\n\nEating style: {desc}\n\nWrite {SLOT_HINT[slot]} recipe. Idea to lean on (optional): {hint}.\n"
            f"Do not repeat any of these: {taken}.\n\n"
            "Rules:\n"
            "- List EVERY ingredient including cooking oil, butter, salt, sauces and garnishes.\n"
            "- grams = total weight for the whole recipe, weighed in the state it goes into the recipe (raw meat, dry pasta/rice/beans, canned drained, etc.).\n"
            "- usda_query = a short plain USDA-style food description with that state, e.g. 'chicken thigh raw', 'rice white long-grain raw', 'black beans canned drained', 'olive oil', 'salt table', 'cheddar cheese'.\n"
            "- Measure fats and salt the way a home cook really does: 1 tbsp oil = 14 g, 1 tbsp butter = 14 g, usually 5-10 g of oil or butter per serving. "
            "1 tsp salt = 6 g; a recipe normally uses 0.5-1.5 g of added salt per serving.\n"
            "- servings = how many people it feeds. method = 3 to 6 short steps.\n"
        )},
    ]


def food_detail(fid, foods):
    key = str(fid)
    if key not in foods:
        d = nt(kitchen(), "food", fid)
        per = {}
        for n in d["nutrients_per_100g"]:
            a = n.get("alias")
            if a in TRACK:
                per[a] = n["amount"] or 0.0
            if n["nutrient_id"] in ALIAS_IDS.values() and n["unit"].upper() == "G":
                per["omega3"] = per.get("omega3", 0.0) + (n["amount"] or 0.0)
        foods[key] = {"description": d["description"], "category": d.get("category"), "per100": per}
    return foods[key]


ALT_SCHEMA = {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}}, "required": ["queries"]}


SYNONYMS = [("cannellini", "white"), ("great northern", "white"), ("garbanzo", "chickpeas"), ("bell pepper", "peppers sweet"),
            ("scallion", "onions spring"), ("green onion", "onions spring"), ("cilantro", "coriander leaves"),
            ("zucchini", "squash summer zucchini"), ("courgette", "squash summer zucchini"), ("eggplant", "eggplant"),
            ("arugula", "arugula"), ("kale lacinato", "kale"), ("lacinato", "kale"), ("tahini", "sesame butter tahini"),
            ("fillets", ""), ("fillet", ""), ("boneless skinless", "")]


def normalise(q):
    for a, b in SYNONYMS:
        q = q.replace(a, b)
    return " ".join(q.split())


def search_many(queries):
    seen, out = set(), []
    for q in queries:
        q = normalise(q.strip().lower())
        if not q:
            continue
        for r in nt(kitchen(), "search", q, "--limit", 6)["results"]:
            if r["food_id"] not in seen:
                seen.add(r["food_id"]); out.append(r)
    return out[:10]


def alt_queries(item):
    alt = chat([{"role": "user", "content": (
        f"The USDA food search finds a food only when every word matches. Give 3 short alternative search queries for '{item}' "
        "using USDA SR Legacy naming, most general word first, e.g. 'peppers sweet green raw', 'spices pepper red', "
        "'beans kidney canned', 'fish salmon atlantic raw', 'onions raw', 'cheese mozzarella'. 2-4 words each.")}], ALT_SCHEMA, temperature=0.2, num_predict=120)
    return alt.get("queries", [])[:3]


def pick(item, key, res):
    menu = "\n".join(f"{i}: {r['description']} ({r['calories_per_100g']} kcal/100g)" for i, r in enumerate(res))
    i = chat([{"role": "user", "content": (
        f"Recipe ingredient: '{item}' (searched as '{key}').\nPick the USDA food that best matches it nutritionally in the state it is weighed "
        f"(raw / dry / canned / cooked as stated). Close substitutes are fine (e.g. a similar cut, fish or bean variety). Answer -1 only if nothing is close.\n{menu}")}],
        PICK_SCHEMA, temperature=0.0, num_predict=80).get("index", -1)
    return res[i] if 0 <= i < len(res) else None


def match(item, query, matches, foods):
    """Map an ingredient query to one USDA food id. Only successes are cached."""
    key = query.lower().strip()
    if matches.get(key):
        return matches[key]
    res = search_many([key])
    hit = pick(item, key, res) if len(res) >= 3 else None
    if not hit:
        res = search_many([key] + alt_queries(item))
        if not res:
            words = key.split()
            res = search_many([" ".join(words[:2]), words[0]] if len(words) > 1 else [])
        hit = pick(item, key, res) if res else None
    if not hit:
        return None
    m = {"food_id": hit["food_id"], "description": hit["description"]}
    matches[key] = m
    food_detail(m["food_id"], foods)
    return m


SALT_CAP = 1.5  # g added salt per serving; the LLM tends to over-salt on paper


def cap_salt(ings, servings, foods):
    for g in ings:
        if foods[str(g["food_id"])]["description"].startswith("Salt, table") and g["grams"] / servings > SALT_CAP:
            g["grams_written"] = g.get("grams_written", g["grams"])
            g["grams"] = round(SALT_CAP * servings, 1)


def nutrition(ings, servings, foods):
    tot = {k: 0.0 for k in ["calories", "protein", "fat", "carbs", "fiber", "sugar", "saturated_fat", "cholesterol",
                            "sodium", "potassium", "calcium", "iron", "magnesium", "zinc", "vitamin_a", "vitamin_c",
                            "vitamin_d", "vitamin_b12", "folate", "omega3"]}
    for g in ings:
        per = foods[str(g["food_id"])]["per100"]
        for k in tot:
            tot[k] += per.get(k, 0.0) * g["grams"] / 100.0
    return {k: round(v / servings, 3) for k, v in tot.items()}


def check(style, slot, ings, per, foods):
    lo, hi = KCAL_RANGE[slot]
    if not lo <= per["calories"] <= hi:
        return f"{per['calories']:.0f} kcal per serving is outside {lo}-{hi}"
    cats = {foods[str(g["food_id"])]["category"] for g in ings}
    if style == "vegan" and cats & (ANIMAL | DAIRY_EGG):
        return "animal product in a vegan recipe"
    if style == "vegetarian" and cats & ANIMAL:
        return "meat or fish in a vegetarian recipe"
    if style == "keto" and per["carbs"] - per["fiber"] > 20:
        return f"{per['carbs'] - per['fiber']:.0f} g net carbs is too many for keto"
    if style == "dash" and per["sodium"] > 700:
        return f"{per['sodium']:.0f} mg sodium is too much for DASH"
    if style == "high_protein" and slot in ("lunch", "dinner", "breakfast") and per["protein"] < 28:
        return f"only {per['protein']:.0f} g protein"
    return None


def build(per_slot, styles, log=print):
    recipes = load_json(RECIPES, [])
    matches = load_json(MATCHES, {})
    foods = load_json(FOODS, {})
    rnd = random.Random(7)
    for style in styles:
        for slot in STYLES[style][2]:
            want = per_slot.get(slot, 0)
            have = [r for r in recipes if r["style"] == style and r["slot"] == slot]
            tries = 0
            while len(have) < want and tries < want * 4:
                tries += 1
                t0 = time.time()
                try:
                    r = chat(recipe_prompt(style, slot, [x["name"] for x in have], rnd.choice(VARIETY)), RECIPE_SCHEMA)
                except Exception as e:
                    log(f"  ! LLM error {e}"); continue
                servings = max(1, min(12, int(r.get("servings") or 1)))
                ings, missing = [], []
                for g in r["ingredients"]:
                    grams = float(g.get("grams") or 0)
                    if grams <= 0:
                        continue
                    m = match(g["item"], g["usda_query"], matches, foods)
                    if not m:
                        if grams > 8:  # seasonings under 8 g barely change the numbers
                            missing.append(g["item"])
                        continue
                    ings.append({"item": g["item"], "query": g["usda_query"], "grams": round(grams, 1),
                                 "food_id": m["food_id"], "food": m["description"]})
                save_json(MATCHES, matches); save_json(FOODS, foods)
                if missing:
                    log(f"  - {style}/{slot} '{r['name']}' dropped: no USDA match for {missing}"); continue
                if len(ings) < 2:
                    continue
                cap_salt(ings, servings, foods)
                per = nutrition(ings, servings, foods)
                why = check(style, slot, ings, per, foods)
                if why:
                    log(f"  - {style}/{slot} '{r['name']}' rejected: {why}"); continue
                rec = {"id": f"{style}-{slot}-{len(have)+1:03d}", "style": style, "slot": slot, "name": r["name"].strip(),
                       "servings": servings, "minutes": r.get("minutes"), "ingredients": ings,
                       "method": r.get("method", []), "per_serving": per}
                recipes.append(rec); have.append(rec)
                save_json(RECIPES, recipes)
                log(f"  + {rec['id']} {rec['name']}  {per['calories']:.0f} kcal, P{per['protein']:.0f} C{per['carbs']:.0f} F{per['fat']:.0f}  ({time.time()-t0:.0f}s)")
    return recipes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-slot", default="breakfast=3,lunch=4,dinner=5,snack=2")
    ap.add_argument("--styles", default=",".join(STYLES))
    a = ap.parse_args()
    per_slot = {k: int(v) for k, v in (x.split("=") for x in a.per_slot.split(","))}
    rs = build(per_slot, a.styles.split(","), log=lambda s: print(s, flush=True))
    print(f"pool: {len(rs)} recipes", flush=True)
