"""Shared pieces: eating styles, Nutriterm and Ollama helpers, nutrient lists."""
import json, os, subprocess, urllib.request, threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"
MODEL = os.environ.get("NUTRISIM_MODEL", "gemma4:12b")
OLLAMA = "http://127.0.0.1:11434/api/chat"

PHOENIXGRADE = (
    "PhoenixGrade home cooking: genuinely good, satisfying food a normal person cooks at home "
    "on a weeknight or a relaxed weekend. Ordinary grocery-store ingredients, 15-50 minutes, "
    "real seasoning and flavour, sensible portions. No restaurant or chef techniques, no "
    "specialty equipment, no hard-to-find ingredients."
)

# key -> (label, description given to the recipe writer, meal slots)
STYLES = {
    "mediterranean": ("Mediterranean", "Mediterranean: olive oil, fish and seafood, beans and lentils, lots of vegetables, whole grains, some yogurt and cheese, little red meat.", ["breakfast", "lunch", "dinner", "snack"]),
    "american": ("Everyday American", "Everyday American home cooking: comfort classics such as meatloaf, tacos, chili, burgers, pasta bakes, casseroles, sandwiches, pancakes, eggs and bacon.", ["breakfast", "lunch", "dinner", "snack"]),
    "keto": ("Keto", "Keto / very low carb: no more than 15 g net carbs per serving. Meat, fish, eggs, cheese, butter, olive oil, avocado, non-starchy vegetables. No bread, rice, pasta, potatoes, beans, sugar or most fruit.", ["breakfast", "lunch", "dinner", "snack"]),
    "vegan": ("Vegan", "Vegan: no meat, fish, eggs, dairy or honey. Beans, lentils, tofu, tempeh, whole grains, vegetables, fruit, nuts and seeds.", ["breakfast", "lunch", "dinner", "snack"]),
    "vegetarian": ("Vegetarian", "Vegetarian: no meat or fish. Eggs and dairy are fine. Beans, grains, vegetables, cheese, yogurt.", ["breakfast", "lunch", "dinner", "snack"]),
    "high_protein": ("High-protein", "High-protein: at least 35 g protein per main-meal serving and 15 g per snack. Lean meats, fish, eggs, Greek yogurt, cottage cheese, beans.", ["breakfast", "lunch", "dinner", "snack"]),
    "paleo": ("Paleo", "Paleo: meat, fish, eggs, vegetables, fruit, nuts and seeds, olive oil. No grains, beans, dairy, added sugar or processed food.", ["breakfast", "lunch", "dinner", "snack"]),
    "dash": ("DASH", "DASH (heart-healthy): no more than 500 mg sodium per serving, little added salt. Lots of vegetables and fruit, low-fat dairy, whole grains, beans, fish and poultry, unsalted nuts.", ["breakfast", "lunch", "dinner", "snack"]),
    "carnivore": ("Meat-heavy", "Meat-heavy, carnivore-leaning: beef, pork, chicken, fish, eggs, butter and cheese make up nearly all of each meal. Plants only as small sides or seasoning.", ["breakfast", "lunch", "dinner", "snack"]),
    "if_16_8": ("16:8 fasting", "Balanced everyday home cooking eaten in an 8-hour window: a hearty first meal around noon, a dinner, and one snack. No breakfast.", ["lunch", "dinner", "snack"]),
}

# Share of the day's food energy by slot
SPLIT = {"breakfast": 0.25, "lunch": 0.30, "dinner": 0.35, "snack": 0.10}
SPLIT_IF = {"lunch": 0.42, "dinner": 0.45, "snack": 0.13}

TRACK = ["calories", "protein", "fat", "carbs", "fiber", "sugar", "saturated_fat", "cholesterol",
         "sodium", "potassium", "calcium", "iron", "magnesium", "zinc", "vitamin_a", "vitamin_c",
         "vitamin_d", "vitamin_b12", "folate", "omega3"]
ALIAS_IDS = {"epa": 1278, "dha": 1272}


def nt(cfg, *args, check=True):
    """Run nutriterm with --json and return parsed JSON."""
    cmd = ["nutriterm", "-c", str(cfg), "--json", *map(str, args)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        if check:
            raise RuntimeError(f"nutriterm {' '.join(map(str, args))}: {r.stderr.strip()[:300]}")
        return None
    return json.loads(r.stdout) if r.stdout.strip() else None


def diary_cfg(path: Path):
    """Create a Nutriterm config that points at its own diary directory."""
    path.mkdir(parents=True, exist_ok=True)
    cfg = path / "nutriterm.toml"
    if not cfg.exists():
        cfg.write_text(f'data_dir = "{path / "diary"}"\n')
    return cfg


KITCHEN = None
def kitchen():
    """A shared diary used only for food lookups."""
    global KITCHEN
    if KITCHEN is None:
        KITCHEN = diary_cfg(DATA / "kitchen")
    return KITCHEN


def chat(messages, schema=None, temperature=0.8, num_predict=1400):
    body = {"model": MODEL, "messages": messages, "stream": False, "think": False,
            "options": {"temperature": temperature, "num_predict": num_predict, "num_ctx": 8192}}
    if schema:
        body["format"] = schema
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    txt = r["message"]["content"]
    return json.loads(txt) if schema else txt


_lock = threading.Lock()
def load_json(p, default):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def save_json(p, obj):
    p = Path(p)
    with _lock:
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1))
        tmp.replace(p)
