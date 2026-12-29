<p align="center">
  <img src="assets/repo-logo.svg" alt="iot-ears logo" width="100%">
</p>


# EARS – Edge Acoustic Recognition System (ASC for IoT)

A reproducible reference implementation of **Acoustic Scene Classification (ASC)** designed for **STM32-based IoT devices**.

This repository provides:

* A complete **Python pipeline** for **preprocessing → training → evaluation** of a 3-class CNN (indoor / outdoor / vehicle)
* Scripts to **export Keras (`.h5`) → TensorFlow Lite (`.tflite`)** with **INT8 post-training quantization**
* Structured documentation in `./doc/` and detailed STM32 deployment notes in `./stm32/`
* Licensed under **Apache-2.0**

> This codebase is organized based on the attached Korean technical document, which specifies the dataset, feature extraction methods, model design, and STM32 deployment workflow.

---

## 📄 Paper and artifact audit

The manuscript that documents this system and audits its evaluation protocol is
`paper/main.pdf` (LaTeX source `paper/main.tex`, 6 pages, IEEE Sensors Journal
format):

* **Measured budget of the deployed graph** — 30.09 KiB ROM, 17.00 KiB RAM
  (+3.76 KiB I/O), 517,361 MACC per frame (16.2 M MACC per second of audio).
* **Cross-recording evaluation** — the archived frame-level accuracy of 0.988
  falls to 0.630 (macro F1 0.576, 6/9 clips) on nine recordings that were not
  used for training.
* **The exported standardiser is the weak link** — recalibrating the 960
  constants exported to C with one unlabelled recording per class lifts the same
  weights to 0.889 and 6/6 clips; a linear control on identical features reaches
  0.968.

| Document | Purpose |
|---|---|
| `paper/main.pdf`, `paper/main.tex`, `paper/refs.bib`, `paper/build.sh` | manuscript (official IEEE Sensors Journal LaTeX template: `ieeecolor.cls` + `jsen.sty`, journal mode) |
| `JOURNAL_SELECTION.md` | journal choice with the official fee/page evidence |
| `REVIEWER_ACCEPT_TODO.md` | P0/P1/P2 list of author-only actions before submission |
| `results/artifact_verification.json`, `results/ablation.json` | machine-readable audit output |
| `paper/layout_report.json`, `paper/refs_verification.json` | layout/compliance and reference checks |

### Reproduce the audit

```bash
python3 -m pip install numpy scipy scikit-learn librosa h5py matplotlib pymupdf pytest

python3 src/python/verify_artifacts.py      # reproduces the published numbers, adds the SNR sweep
python3 src/python/audit_ablation.py        # aggregation / independence / calibration / control model
python3 tools/make_paper_figures.py         # regenerates every figure from results/
python3 tools/verify_references.py          # checks all 27 references against Crossref/arXiv/HTTP

cd paper && ./build.sh --check   # builds main.pdf, then checks pages/margins/Overfull/formalities

python3 -m pytest tests -q       # unit tests for the pipeline contracts and the manuscript
```

Several tests need librosa and h5py; kit-dependent tests are skipped when
`reproducibility-kit/` is absent. The verification scripts need no TensorFlow: `verify_artifacts.py` reimplements
the frozen inference chain in NumPy straight from the archived HDF5 weights.

---

## 🚀 Quickstart

### 0) Environment Setup

```bash
# (Recommended) Create a conda environment pinned to the required versions
bash scripts/create_conda_env.sh

# Or install dependencies manually
pip install -r requirements.txt
```

### 1) Prepare the Dataset

* Place your audio files under `examples/Dataset/`
* Create a metadata file `TrainSet.txt` with lines in the format
  (paths may contain spaces; the last whitespace-separated token is the label):
  `<path> <label>`
  Example:

  ```
  home.wav home
  ```
* Fine-grained labels defined in the documentation are mapped to `{indoor, outdoor, vehicle}`. See `doc/03_data.md` for details.

### 2) Preprocess Audio (Log-Mel, Standardization, Split)

```bash
python src/python/preprocess.py \
  --dataset_dir examples/Dataset \
  --meta TrainSet.txt \
  --out_dir Output
```

### 3) Train the CNN Model

```bash
python src/python/train.py \
  --in_dir Output \
  --epochs 30 \
  --batch_size 500 \
  --lr 0.01 \
  --momentum 0.9
```

### 4) Evaluate the Model & Generate Confusion Matrix

```bash
python src/python/evaluate.py --in_dir Output
```

### 5) Export to TensorFlow Lite (INT8 Quantized)

```bash
python src/python/export_tflite.py --in_dir Output
```

### 6) (Manual) Convert to STM32 C Code

Use **STM32Cube.AI** for model conversion.
Refer to `doc/07_export_deploy.md` and `stm32/README.md` for deployment checklists, including tips for:

* Heap/stack configuration
* `-Os` compiler optimization
* Floating-point ABI settings

---

## 📁 Repository Structure

```
src/python/
  preprocess.py         # Framing → Log-Mel → Standardize → Split → Save CSV (+ scaler.npz)
  preprocess_aug.py     # Same, with waveform augmentation (noise/pitch/stretch/shift)
  train.py              # Keras 2.2.4 + TF 1.14 training, saves model.h5
  evaluate.py           # Test set accuracy + confusion matrix (confusion_matrix.png, test_metrics.json)
  export_tflite.py      # INT8 post-training quantization → model.tflite
  eval_noise.py         # Accuracy under SNR conditions
  verify_artifacts.py   # NumPy-only audit of the archived checkpoint (no TensorFlow)
  audit_ablation.py     # Aggregation / frame-independence / calibration / control ablations
  tools/make_trainset.py  # Build TrainSet.txt from <dataset_dir>/<fine_label>/*.wav
  utils/audio.py        # Audio loading + fine-label → {indoor, outdoor, vehicle} mapping (Librosa)
  utils/augment.py      # Waveform augmentation helpers
  utils/io.py           # CSV/NPY/Path handling helpers

config/ears_config.json # Central parameters (audio, framing, features, training, labels)
doc/                    # Step-by-step documentation (Korean)
stm32/                  # STM32Cube.AI deployment notes
reproducibility-kit/    # Archived model (.h5), STM32Cube.AI-generated C code, 9 evaluation clips, original scripts
examples/Dataset/       # Place your .wav files here + TrainSet.txt
scripts/                # Conda environment setup
paper/                  # Manuscript (main.tex), references, figures, Makefile, build.sh
tests/                  # Unit tests (pytest)
tools/                  # Figure builder, reference verifier, layout/compliance checker
results/                # Audit output (JSON)
```

---

## 📜 License

Licensed under **Apache-2.0** (see `LICENSE.md`).

---

## ⚙️ Central Configuration

All official parameters are defined in `config/ears_config.json`.
Scripts accept a `--config` argument to override defaults easily:

```bash
python src/python/preprocess.py \
  --dataset_dir examples/Dataset \
  --meta TrainSet.txt \
  --out_dir Output \
  --config config/ears_config.json

python src/python/train.py \
  --in_dir Output \
  --config config/ears_config.json
```

---

## 🧰 Dataset Helper

If your dataset is organized as `<dataset_dir>/<fine_label>/*.wav`,
you can auto-generate `TrainSet.txt` with:

```bash
python src/python/tools/make_trainset.py \
  --dataset_dir examples/Dataset \
  --out examples/Dataset/TrainSet.txt
```

---

## 🔁 Data Augmentation Pipeline

Expand the training set with waveform-level augmentation:

```bash
python src/python/preprocess_aug.py \
  --dataset_dir examples/Dataset \
  --meta TrainSet.txt \
  --out_dir OutputAug \
  --snr_list 20,10,0 \
  --pitch_steps -1,1 \
  --time_stretch 0.9,1.1 \
  --shift_ratio 0.1 \
  --config config/ears_config.json

python src/python/train.py \
  --in_dir OutputAug \
  --config config/ears_config.json
```

---

## 🔊 Noise Robustness Evaluation

Test the trained model’s robustness under various SNR conditions:

```bash
python src/python/eval_noise.py \
  --dataset_dir examples/Dataset \
  --meta TrainSet.txt \
  --model Output/model.h5 \
  --scaler Output/scaler.npz \
  --snr_list clean,20,10,0 \
  --out_dir OutputNoise \
  --config config/ears_config.json
```

---

### 📌 Notes

* The pipeline is optimized for embedded deployment, especially STM32 microcontrollers.
* For best results, review the hardware-specific optimization checklist before deployment.
* The training pipeline (`train.py`, `evaluate.py`, `export_tflite.py`) targets the pinned TF 1.14 / Keras 2.2.4 stack in `requirements.txt` (Python 3.7); the audit scripts do not need TensorFlow.
* `paper/Makefile` (`make`, `make check`, `make figures`, `make clean`) mirrors `paper/build.sh` for the manuscript.

---
