# MIRA — Multi-Image Reasoning Agent

> Automated visual inspection and anomaly reporting for industrial and scientific imagery,
> powered by RF-DETR, CLIP, BLIP-2, SAM 2, and LLaVA on a Kubernetes/CUDA HPC cluster.

---

## Pipeline

```
Images
  │
  ▼
┌─────────────────────┐
│   CV Analysis       │  ObjectDetector (RF-DETR / YOLO11m)
│                     │  SceneClassifier (CLIP ViT-L/14)
│                     │  VisualQA (BLIP-2 OPT-2.7B)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Context Builder    │  Pydantic-validated unified JSON per image
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Cross-Image         │  Common objects, anomaly ranking,
│ Reasoner            │  frequency analysis across all images
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   LLM Agent         │  LLaVA-1.5-7B (8-bit) + LangChain ReAct
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   Report Exporter   │  Markdown · JSON · PDF
└─────────────────────┘
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/MIRA.git
cd MIRA
```

### 2. Copy and fill in your environment variables

```bash
cp .env.example .env
# Edit .env and add your HF_TOKEN
```

### 3. Install dependencies (inside the Docker container)

```bash
pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu126
```

---

## Usage

### Submit model download job (run once)

```bash
kubectl apply -f jobs/mira-download-models.json

# Monitor
kubectl get pods | grep mira
kubectl logs -f $(kubectl get pods | grep mira-download | awk '{print $1}')
```

### Submit pipeline job

```bash
kubectl apply -f jobs/mira-pipeline.json
kubectl logs -f $(kubectl get pods | grep mira-pipeline | awk '{print $1}')
```

### Run locally (inside container)

```bash
python src/pipeline.py \
  --images /a/mm/data/images/img1.jpg /a/mm/data/images/img2.jpg \
  --config configs/default.yaml
```

### Gradio demo

```bash
python app.py
# Open http://localhost:7860
```

---

## Dataset Setup

All data lives at `/shared/local/data/a-group-automl/data` (mounted as `/a/mm/data`):

```
/a/mm/data/
├── images/          ← input images (not tracked in git)
├── reports/         ← generated reports, contexts, annotated images
├── hf_cache/        ← HuggingFace model cache
│   └── downloaded_models.json   ← manifest of downloaded models
└── references/      ← reference captions for evaluation
```

---

## Evaluation

```bash
kubectl apply -f jobs/mira-ablation.json

# Or locally:
python evaluation/run_eval.py \
  --predictions /a/mm/data/reports/predictions.jsonl \
  --references  /a/mm/data/references/references.jsonl \
  --output      /a/mm/data/reports/eval_metrics.json
```

Metrics computed: **BERTScore F1**, **ROUGE-1/2/L**, **Hallucination Rate**.

---

## Tests

```bash
pytest tests/ -v
```

---

## Project Structure

```
MIRA/
├── app.py                    Gradio demo
├── configs/
│   ├── default.yaml          Default pipeline config
│   └── eval.yaml             Evaluation config
├── evaluation/
│   ├── metrics.py            BERTScore, ROUGE, hallucination rate
│   └── run_eval.py           Evaluation runner
├── jobs/
│   ├── mira-download-models.json
│   ├── mira-pipeline.json
│   └── mira-ablation.json
├── scripts/
│   └── download_models.py    Model download script
├── src/
│   ├── pipeline.py           Main pipeline orchestrator
│   ├── context_builder.py    Per-image unified context
│   ├── cross_image_reasoner.py
│   ├── report_exporter.py
│   ├── agent/
│   │   ├── agent.py          LLaVA-1.5-7B agent
│   │   ├── prompts.py
│   │   └── tools.py
│   ├── cv_modules/
│   │   ├── detection.py      RF-DETR / YOLO11m
│   │   ├── classification.py CLIP
│   │   ├── visual_qa.py      BLIP-2
│   │   └── segmentation.py   SAM 2
│   └── fusion/
│       └── caption_fusion.py
└── tests/
```

---

## Authors

- **Raghuvir Duvvuri Venkata** — dvenkataraghuvir@gmail.com
- **[Partner Name]** — [partner@email]

**Supervisors:** Dr. Dmitry Ignatov · Prof. Radu Timofte — Julius-Maximilians-Universität Würzburg

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
