# PhoenixGrade eating simulation

![PhoenixGrade eating simulation: AI-generated photos of six simulated home-cooked meals](docs/banner.png)

100 simulated home cooks eat 10 different eating styles for a year. Every meal is an AI-written recipe of the "PhoenixGrade" kind, meaning good, normal home cooking rather than chef food. Every ingredient is priced out in USDA nutrition data through [Nutriterm](https://github.com/Nutriterm/nutriterm), and each person keeps a real Nutriterm diary.

Everything runs locally on one consumer GPU (RTX 4070 Ti, 12 GB): the recipe writer, the ingredient matching, the simulation and the food photos.

> **This is an AI demonstration, not a nutrition study.** The recipes were written by a local LLM and have not been test-cooked. The photos are AI-generated. The people are simulated. Read the [limits](#limits) before quoting any number.

## What came out

| Style | Weight, 1 yr | Control | kcal/day | Protein % | Fibre g | Sodium mg | Days >2,300 mg Na | Fibre target | B12 target | Vit D target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mediterranean | −6.4 kg | +1.8 kg | 1,926 | 26 | 40 | 5,109 | 100% | 122% | 205% | 23% |
| Everyday American | −2.5 kg | −0.5 kg | 2,035 | 23 | 18 | 4,919 | 100% | 61% | 257% | 21% |
| Keto | −1.0 kg | +2.8 kg | 2,154 | 27 | 15 | 4,675 | 100% | 46% | 318% | 27% |
| Vegan | +1.8 kg | +6.2 kg | 2,032 | 17 | 49 | 4,206 | 98% | 169% | 2% | 1% |
| Vegetarian | +1.3 kg | +2.9 kg | 2,419 | 16 | 39 | 6,424 | 100% | 120% | 145% | 28% |
| High-protein | −4.7 kg | +4.0 kg | 1,755 | 34 | 24 | 4,034 | 98% | 90% | 213% | 18% |
| Paleo | −5.0 kg | +1.4 kg | 1,960 | 30 | 22 | 3,610 | 91% | 71% | 286% | 13% |
| DASH | −6.7 kg | +2.0 kg | 1,867 | 29 | 34 | 2,559 | 63% | 114% | 154% | 12% |
| Meat-heavy | −0.6 kg | +2.6 kg | 2,118 | 30 | 5 | 4,519 | 100% | 16% | 377% | 20% |
| 16:8 fasting | −0.9 kg | +0.9 kg | 1,823 | 21 | 21 | 3,881 | 92% | 79% | 133% | 13% |

10 people per style, 365 days, 36,500 diary days. Nutriterm's own diary totals match the simulator's within 0.01% of calories on sampled days.

**The weight column is mostly an assumption, and the control run shows it.** The main run assumes that meals higher in protein and fibre make people eat a little less. Switch that off (the "Control" column) and the ranking falls apart: Vegan goes from +1.8 kg to +6.2 kg purely because of which 10 people it drew. The simulation cannot discover weight differences between diets, so treat that column as what the assumption implies.

**The nutrient findings hold up**, because they come straight from the recipes and USDA data:

- Meat-heavy home cooking reached 16% of the fibre target and 14% of vitamin C.
- Vegan cooking without supplements reached 2% of the B12 target, while having the most fibre of any style.
- Every style fell far short on vitamin D from food alone (1–28% of target).
- Keto and Meat-heavy got more than 10% of calories from saturated fat on every single day.
- Sodium was over 2,300 mg on 91–100% of days in every style except DASH (63%). Most of it was added salt in the recipes, even after capping it.

## Where the AI needed guardrails

This is the part worth reading if you build with LLMs.

- **It over-salts on paper.** The LLM routinely wrote 2–4 g of added salt per serving. Added salt is capped at 1.5 g per serving, and DASH still rejected 83 drafts for sodium.
- **Portions drift.** 97 drafts were outside a sane calorie range for their meal (a 1,189 kcal "breakfast" of biscuits and gravy, a 490 kcal "snack") and were rewritten.
- **Style labels drift too.** Asked for Mediterranean food with "little red meat", it still wrote pork bites as a snack and a pork-and-fennel breakfast hash, which no rule caught. On the other hand, no vegan or vegetarian draft was rejected for containing meat.
- **Ingredient matching is the hard part.** Nutriterm's search needs every word to match USDA naming, so "green bell pepper" finds nothing while "peppers sweet green raw" works. The matcher asks the LLM for USDA-style alternatives, adds a small synonym list (cannellini → white beans), then has the LLM pick from real search results. 146 drafts were dropped for an ingredient it couldn't match. An early version cached failed matches, which quietly banned salmon from every recipe until it was fixed.
- **Serving sizes in a tracker.** Logging a recipe as "1 serving" let Nutriterm fall back to 100 g for large dishes. Meals are logged by grams instead.

## How it works

1. **Recipes** (`sim/recipes.py`). gemma4:12b (Ollama, structured JSON output) writes recipes per style and meal slot, with every ingredient in grams and a USDA-style search phrase. Each ingredient is matched to one USDA food via `nutriterm search`, and nutrients per 100 g come from `nutriterm food`. Recipes failing calorie, style or sodium rules are rejected and rewritten. The pool is 681 recipes: 15 breakfasts, 20 lunches, 25 dinners and 10 snacks per style (16:8 fasting has no breakfast, DASH has 21 dinners).
2. **People** (`sim/run.py`). 100 adults with random sex, age 22–68, height, starting BMI about 20–38, activity level and a personal tendency to over- or under-eat. Each day they pick meals from their style's pool, avoiding recent repeats, with portions sized to appetite.
3. **Diaries.** Every person has their own Nutriterm diary. Each recipe is created with `nutriterm recipe create`, every meal is logged with `nutriterm log --grams`, and weight is logged weekly.
4. **Weight.** Daily energy need is Mifflin–St Jeor times an activity factor, recalculated as weight changes, with 7,700 kcal per kg. The appetite assumption scales intake by 0.88–1.05 from the protein share and fibre density of the style's pool. Run with `--no-satiety` for the control.
5. **Photos** (`sim/photos.py`). FLUX.1-schnell (Apache-2.0), 4 steps at 768 px, prompted from each recipe's name and main ingredients as an ordinary phone photo of home cooking.

## Run it

Needs Python 3.11+, [Nutriterm](https://github.com/Nutriterm/nutriterm/releases) on your PATH and [Ollama](https://ollama.com) with `gemma4:12b`. Photos also need a Python env with `torch` and `diffusers` plus the FLUX.1-schnell weights.

```sh
python3 -m sim.recipes --per-slot breakfast=15,lunch=20,dinner=25,snack=10   # resumable, ~1.5 h on a 4070 Ti
python3 -m sim.run --name year --per-style 10 --days 365                    # ~12 min with Nutriterm diaries
python3 -m sim.run --name year-control --per-style 10 --days 365 --no-diary --no-satiety
python3 -m sim.export_dashboard
```

The recipe pool, ingredient matches and run results are in `data/` and `runs/`, so you can explore without a GPU. To browse the recipes with their photos, run `python3 -m http.server 8777` in the repo and open http://127.0.0.1:8777/viewer/.

## Limits

- Simulated people, not a study, and it says nothing about health outcomes.
- No exercise changes, cravings, holidays, eating out, leftovers or cooking mistakes.
- The recipes were never cooked. The AI's gram weights are plausible, not measured.
- USDA data lacks some nutrients for some foods. Missing values count as zero, which understates some micronutrients.
- Nutrient targets are adult RDAs by age and sex. Fortified foods count only where a recipe used them, and there are no supplements.

## Credits

- [Nutriterm](https://github.com/Nutriterm/nutriterm) (Apache-2.0) for search, nutrient data and diaries, with USDA FoodData Central (SR Legacy, FNDDS).
- gemma4:12b via Ollama for recipes and ingredient picks. FLUX.1-schnell for photos.
- Colours from [Sakura Mochi](https://github.com/OldJobobo/omarchy-sakura-mochi-theme) by OldJobobo (MIT), used for the banner and the recipe viewer.
- Built by Daniel with Claude, on a home Linux box.
