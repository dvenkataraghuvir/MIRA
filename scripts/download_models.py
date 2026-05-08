"""
download_models.py — downloads all MIRA models to /a/mm/data/hf_cache.
Run this as a Kubernetes job (see jobs/mira-download-models.json).
"""
from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

# MUST set cache paths BEFORE importing transformers / torch
HF_CACHE = "/a/mm/data/hf_cache"
os.environ["HF_HOME"] = HF_CACHE
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE
os.environ["HF_DATASETS_CACHE"] = HF_CACHE

import torch  # noqa: E402
from transformers import (  # noqa: E402
    CLIPModel,
    CLIPProcessor,
    Blip2ForConditionalGeneration,
    Blip2Processor,
    LlavaForConditionalGeneration,
    LlavaProcessor,
    Sam2Model,
    Sam2Processor,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def disk_usage_gb(path: str) -> float:
    total = shutil.disk_usage(path).used
    return round(total / 1024**3, 2)


manifest: dict = {
    "downloaded_at": datetime.utcnow().isoformat() + "Z",
    "models": [],
}


def record(name: str, path: str, elapsed: float) -> None:
    manifest["models"].append({
        "name": name,
        "path": path,
        "elapsed_seconds": round(elapsed, 1),
    })


# ---------------------------------------------------------------------------
# 1. YOLO11m
# ---------------------------------------------------------------------------
section("1 / 5 — YOLO11m (ultralytics)")
yolo_dir = Path(HF_CACHE) / "yolo"
yolo_dir.mkdir(parents=True, exist_ok=True)

t0 = time.perf_counter()
from ultralytics import YOLO  # type: ignore

model = YOLO("yolo11m.pt")
# Save to our cache dir
yolo_dest = yolo_dir / "yolo11m.pt"
if not yolo_dest.exists():
    import shutil as _sh
    # ultralytics downloads to cwd by default; find it
    default_pt = Path("yolo11m.pt")
    if default_pt.exists():
        _sh.copy(default_pt, yolo_dest)
        print(f"  Copied to {yolo_dest}")
    else:
        print(f"  Model already cached or saved by ultralytics internally.")
elapsed = time.perf_counter() - t0
print(f"  ✅ YOLO11m done in {elapsed:.1f}s")
record("yolo11m", str(yolo_dest), elapsed)

# ---------------------------------------------------------------------------
# 2. CLIP ViT-L/14
# ---------------------------------------------------------------------------
section("2 / 5 — CLIP ViT-L/14 (openai/clip-vit-large-patch14)")
t0 = time.perf_counter()
clip_id = "openai/clip-vit-large-patch14"
CLIPProcessor.from_pretrained(clip_id)
CLIPModel.from_pretrained(clip_id)
elapsed = time.perf_counter() - t0
print(f"  ✅ CLIP ViT-L/14 done in {elapsed:.1f}s")
record(clip_id, HF_CACHE, elapsed)

# ---------------------------------------------------------------------------
# 3. BLIP-2 OPT-2.7B
# ---------------------------------------------------------------------------
section("3 / 5 — BLIP-2 OPT-2.7B (Salesforce/blip2-opt-2.7b)")
t0 = time.perf_counter()
blip2_id = "Salesforce/blip2-opt-2.7b"
Blip2Processor.from_pretrained(blip2_id)
Blip2ForConditionalGeneration.from_pretrained(blip2_id, torch_dtype=torch.float16)
elapsed = time.perf_counter() - t0
print(f"  ✅ BLIP-2 done in {elapsed:.1f}s")
record(blip2_id, HF_CACHE, elapsed)

# ---------------------------------------------------------------------------
# 4. SAM 2 hiera-large
# ---------------------------------------------------------------------------
section("4 / 5 — SAM 2 hiera-large (facebook/sam2-hiera-large)")
t0 = time.perf_counter()
sam2_id = "facebook/sam2-hiera-large"
Sam2Processor.from_pretrained(sam2_id)
Sam2Model.from_pretrained(sam2_id)
elapsed = time.perf_counter() - t0
print(f"  ✅ SAM 2 done in {elapsed:.1f}s")
record(sam2_id, HF_CACHE, elapsed)

# ---------------------------------------------------------------------------
# 5. LLaVA-1.5-7B
# ---------------------------------------------------------------------------
section("5 / 5 — LLaVA-1.5-7B (llava-hf/llava-1.5-7b-hf)")
t0 = time.perf_counter()
llava_id = "llava-hf/llava-1.5-7b-hf"
LlavaProcessor.from_pretrained(llava_id)
LlavaForConditionalGeneration.from_pretrained(
    llava_id,
    load_in_8bit=True,
    device_map="auto",
)
elapsed = time.perf_counter() - t0
print(f"  ✅ LLaVA done in {elapsed:.1f}s")
record(llava_id, HF_CACHE, elapsed)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
section("Download Summary")
total_gb = disk_usage_gb(HF_CACHE)
manifest["total_cache_size_gb"] = total_gb
manifest_path = Path(HF_CACHE) / "downloaded_models.json"
manifest_path.write_text(json.dumps(manifest, indent=2))

print(f"\n  Models downloaded : {len(manifest['models'])}")
print(f"  Total cache size  : {total_gb} GB")
print(f"  Manifest saved    → {manifest_path}")
print("\n🎉 All models ready!")
