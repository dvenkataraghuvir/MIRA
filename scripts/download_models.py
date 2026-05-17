"""
download_models.py — downloads all MIRA models to /a/mm/data/hf_cache.
Uses huggingface_hub.snapshot_download — works with any transformers version.
Run this as a Kubernetes job: kubectl apply -f jobs/mira-download-models.json
"""
from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

# MUST set cache paths BEFORE any HF imports
HF_CACHE = "/a/mm/data/hf_cache"
os.environ["HF_HOME"] = HF_CACHE
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE
os.environ["HF_DATASETS_CACHE"] = HF_CACHE

from huggingface_hub import snapshot_download  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    import sys; sys.stdout.flush()


def disk_usage_gb(path: str) -> float:
    try:
        total = shutil.disk_usage(path).used
        return round(total / 1024**3, 2)
    except Exception:
        return -1.0


manifest: dict = {
    "downloaded_at": datetime.utcnow().isoformat() + "Z",
    "hf_cache": HF_CACHE,
    "models": [],
}


def download_hf_model(repo_id: str, label: str, **kwargs) -> None:
    """Download a HuggingFace model repo via snapshot_download."""
    section(label)
    t0 = time.perf_counter()
    local_dir = snapshot_download(
        repo_id=repo_id,
        cache_dir=HF_CACHE,
        **kwargs,
    )
    elapsed = time.perf_counter() - t0
    print(f"  ✅ Done in {elapsed:.1f}s  →  {local_dir}")
    manifest["models"].append({
        "repo_id": repo_id,
        "local_dir": local_dir,
        "elapsed_seconds": round(elapsed, 1),
    })


# ---------------------------------------------------------------------------
# 1. YOLO11m  (via ultralytics — not on HF Hub)
# ---------------------------------------------------------------------------
section("1 / 5 — YOLO11m (ultralytics)")
t0 = time.perf_counter()
yolo_dir = Path(HF_CACHE) / "yolo"
yolo_dir.mkdir(parents=True, exist_ok=True)

from ultralytics import YOLO  # type: ignore

_model = YOLO("yolo11m.pt")  # ultralytics auto-downloads
elapsed = time.perf_counter() - t0

# Move .pt file to our cache dir if it ended up in cwd
for candidate in [Path("yolo11m.pt"), Path("runs/detect/train/weights/best.pt")]:
    if candidate.exists():
        dest = yolo_dir / "yolo11m.pt"
        if not dest.exists():
            shutil.copy(candidate, dest)
            print(f"  Copied → {dest}")
        break

print(f"  ✅ YOLO11m done in {elapsed:.1f}s")
manifest["models"].append({
    "repo_id": "ultralytics/yolo11m",
    "local_dir": str(yolo_dir),
    "elapsed_seconds": round(elapsed, 1),
})

# ---------------------------------------------------------------------------
# 2. CLIP ViT-L/14
# ---------------------------------------------------------------------------
download_hf_model(
    "openai/clip-vit-large-patch14",
    "2 / 5 — CLIP ViT-L/14 (openai/clip-vit-large-patch14)",
)

# ---------------------------------------------------------------------------
# 3. BLIP-2 OPT-2.7B
# ---------------------------------------------------------------------------
download_hf_model(
    "Salesforce/blip2-opt-2.7b",
    "3 / 5 — BLIP-2 OPT-2.7B (Salesforce/blip2-opt-2.7b)",
)

# ---------------------------------------------------------------------------
# 4. SAM 2 hiera-large
# ---------------------------------------------------------------------------
download_hf_model(
    "facebook/sam2-hiera-large",
    "4 / 5 — SAM 2 hiera-large (facebook/sam2-hiera-large)",
)

# ---------------------------------------------------------------------------
# 5. LLaVA-1.5-7B
# ---------------------------------------------------------------------------
download_hf_model(
    "llava-hf/llava-1.5-7b-hf",
    "5 / 5 — LLaVA-1.5-7B (llava-hf/llava-1.5-7b-hf)",
)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
section("Download Summary")
total_gb = disk_usage_gb(HF_CACHE)
manifest["total_cache_size_gb"] = total_gb

Path(HF_CACHE).mkdir(parents=True, exist_ok=True)
manifest_path = Path(HF_CACHE) / "downloaded_models.json"
manifest_path.write_text(json.dumps(manifest, indent=2))

print(f"\n  Models downloaded : {len(manifest['models'])}")
print(f"  Total cache size  : {total_gb} GB")
print(f"  Manifest saved    → {manifest_path}")
print("\n🎉 All models ready!")
