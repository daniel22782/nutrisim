"""AI food photos for every recipe with the existing local FLUX.1-schnell setup.

~/PhoenixVision/imagegen/.venv/bin/python ~/nutrisim/sim/photos.py [--limit N] [--size 768]
Skips recipes that already have a photo, so it can be stopped and resumed.
Photos are AI-generated illustrations, not pictures of cooked dishes.
"""
import argparse, json, os, re, time, zlib
from pathlib import Path
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig

ROOT = Path(__file__).resolve().parent.parent
GEN = Path.home() / "PhoenixVision" / "imagegen" / "models" / "flux1-schnell"
OUT = ROOT / "data" / "photos"
SKIP = re.compile(r"^(water|salt|spices|pepper|oil|olive oil|vinegar|baking|leavening)", re.I)
PLATE = {"breakfast": "on a simple ceramic plate on a kitchen table, morning window light",
         "lunch": "in a bowl or on a plate on a wooden kitchen table, daylight",
         "dinner": "on an everyday dinner plate on a home dining table, warm evening light",
         "snack": "on a small plate on a kitchen counter, natural light"}


def prompt(r):
    main = [g["item"] for g in sorted(r["ingredients"], key=lambda g: -g["grams"]) if not SKIP.match(g["food"])][:5]
    main = [re.sub(r"\(.*?\)", "", m).strip() for m in main]
    return (f"Home-cooked {r['name']}, made with {', '.join(main)}. Realistic amateur food photo taken with a phone, "
            f"one generous serving {PLATE[r['slot']]}, appetising but not styled, no text, no people.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--size", type=int, default=768)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    recipes = [r for r in json.loads((ROOT / "data" / "recipes.json").read_text()) if not (OUT / f"{r['id']}.jpg").exists()]
    if a.limit:
        recipes = recipes[:a.limit]
    # Text encoders (T5 is ~9.5 GB) run on the CPU so the GPU only holds the transformer and VAE.
    enc = FluxPipeline.from_pretrained(GEN, transformer=None, vae=None, torch_dtype=torch.bfloat16)
    tr = FluxTransformer2DModel.from_single_file(str(GEN / "flux1-schnell-Q5_K_S.gguf"),
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        config=str(GEN), subfolder="transformer", torch_dtype=torch.bfloat16)
    pipe = FluxPipeline.from_pretrained(GEN, transformer=tr, text_encoder=None, text_encoder_2=None,
                                        tokenizer=None, tokenizer_2=None, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    prompts = {}
    pf = OUT / "prompts.json"
    if pf.exists():
        prompts = json.loads(pf.read_text())
    for i, r in enumerate(recipes, 1):
        t0 = time.time()
        p = prompt(r)
        g = torch.Generator("cpu").manual_seed(zlib.crc32(r["id"].encode()) % 2**31)
        with torch.no_grad():
            pe, pooled, _ = enc.encode_prompt(prompt=p, prompt_2=p, device="cpu", max_sequence_length=256)
        im = pipe(prompt_embeds=pe.to("cuda"), pooled_prompt_embeds=pooled.to("cuda"), width=a.size, height=a.size, num_inference_steps=4, guidance_scale=0.0,
                  max_sequence_length=256, generator=g).images[0]
        im.convert("RGB").save(OUT / f"{r['id']}.jpg", quality=88)
        prompts[r["id"]] = p
        pf.write_text(json.dumps(prompts, indent=1))
        print(f"{i}/{len(recipes)} {r['id']} {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
