# 🔬 DeepfakeLens — AI Image Detector

> Detects AI-generated (deepfake) images using EfficientNet-B0 fine-tuned with transfer learning. Drag, drop, get a verdict.

---

## 🖥️ Web Interface

Drag and drop any image. Get an instant REAL / AI-GENERATED verdict with a probability score.

---

## 🧠 Overview

DeepfakeLens is an end-to-end deepfake detection system. Upload any image and it returns:
- **REAL** or **AI-GENERATED** verdict
- Probability score (0–100%)
- Risk level: LOW / MEDIUM / HIGH

Built on **EfficientNet-B0** fine-tuned with two-phase transfer learning — fast enough to run on CPU, accurate enough to be useful.

---

## ⚙️ Setup

```bash
git clone https://github.com/OmjeeRGiri/deepfake-detector.git
cd deepfake-detector

python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

---

## 🚀 Train + Run

**Step 1 — Train the model:**
```bash
python main.py
```
This generates a demo dataset, trains EfficientNet-B0, evaluates it, and saves the model. Takes ~2–5 minutes on CPU.

**Step 2 — Launch the web app:**
```bash
python app.py
```
Open **http://localhost:5000** — drag any image in.

---

## 📊 Model Architecture

| Component | Detail |
|-----------|--------|
| Base model | EfficientNet-B0 (ImageNet pretrained) |
| Parameters | 5.3M total, ~500K trainable |
| Input size | 224 × 224 × 3 |
| Output | Single logit → sigmoid → P(fake) |
| Phase 1 | 3 epochs, classifier head only, LR=1e-3 |
| Phase 2 | Up to 20 epochs, last 2 blocks unfrozen, LR=1e-4 |
| Loss | BCEWithLogitsLoss |
| Optimiser | Adam + ReduceLROnPlateau |
| Early stopping | patience=5 |

---

## 📦 Upgrade to CIFAKE Dataset

The demo dataset is synthetic. For real-world performance:

1. Create a free account at [kaggle.com](https://kaggle.com)
2. Download: [CIFAKE dataset](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
3. Unzip and copy:
   - Real images → `data/real/`
   - Fake images → `data/fake/`
4. Run `python main.py` again — everything else is automatic.

---

## 🧪 Run Tests

```bash
python -m pytest tests/ -v
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| PyTorch | Model training and inference |
| TorchVision | EfficientNet-B0 pretrained weights + transforms |
| Flask | Web application backend |
| Pillow | Image loading and preprocessing |
| scikit-learn | Evaluation metrics |
| Matplotlib + Seaborn | Visualisations |
| Pytest | Unit testing |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
