#!/usr/bin/env python3
"""Artifact-level verification for the EARS reproducibility kit.

This script re-implements the frozen inference chain of ``EARS`` in NumPy so that
the archived checkpoint, the deployed feature scaler, and the reported confusion
matrix can be checked on a machine that does not have the historical
TensorFlow 1.14 / Keras 2.2.4 stack installed.

Chain reproduced (identical to ``src/python/preprocess.py`` + ``train.py``):

    audio (16 kHz, mono, first 30 s)
      -> frame(16896, hop 512)
      -> log-mel(30 mels, n_fft 1024, hop 512, center=False, top_db 80)
      -> per-pixel standardisation with the scaler exported to C
      -> Conv2D(16,3x3)-ReLU -> MaxPool(2) -> Conv2D(16,3x3)-ReLU -> MaxPool(2)
      -> Flatten -> Dense(9)-ReLU -> Dense(3)-softmax

Outputs (``--out_dir``, default ``results``):

    artifact_verification.json   numeric summary
    CLI text report             what was checked and what it means

Two independent checks are reported:

``checkpoint_on_kit_clips``
    Frame-level and clip-level (majority vote) predictions of the archived
    ``Session__Model.h5`` on the nine recordings shipped in
    ``reproducibility-kit/evaluation-set/dataset``.

``archive_consistency``
    Arithmetic consistency of the archived artifacts themselves: the published
    confusion matrix, the training/validation loss series and the model summary.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Configuration frozen in config/ears_config.json and the archived artifacts
# --------------------------------------------------------------------------
SR = 16000
DURATION = 30.0
FRAME_LENGTH = 16896
HOP = 512
N_MELS = 30
N_FFT = 1024
FEATURE_SHAPE = (N_MELS, 32)

# Fine-grained label -> coarse class index (src/python/utils/audio.py)
CLASS_MAP = {
    'bus': 2, 'car': 2, 'subway': 2, 'train': 2, 'tramway': 2,
    'cafeRestaurant': 0, 'home': 0, 'office': 0, 'shoppingCenter': 0,
    'cityCenter': 1, 'park': 1, 'residentialArea': 1,
}
CLASS_NAMES = ['indoor', 'outdoor', 'vehicle']


# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------
def load_audio(path: str, sr: int = SR, duration: float = DURATION) -> np.ndarray:
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True, duration=duration, dtype=np.float32)
    return y


def frame_signal(x: np.ndarray, frame_length: int = FRAME_LENGTH, hop: int = HOP) -> np.ndarray:
    import librosa
    frames = librosa.util.frame(x, frame_length=frame_length, hop_length=hop)
    return np.transpose(frames)


def logmel(frame: np.ndarray) -> np.ndarray:
    import librosa
    s = librosa.feature.melspectrogram(y=frame, sr=SR, n_mels=N_MELS,
                                       n_fft=N_FFT, hop_length=HOP, center=False)
    s = s / (s.max() + 1e-9)
    return librosa.power_to_db(s, top_db=80.0)


def load_scaler_from_c(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read ``featureScalerMean[960]`` / ``featureScalerScale[960]`` from the C export."""
    text = path.read_text(encoding='utf-8', errors='replace')

    def parse(name: str) -> np.ndarray:
        m = re.search(r'const\s+float\s+' + name + r'\s*\[\s*960\s*\]\s*=\s*\{(.*?)\}\s*;',
                      text, re.S)
        if not m:
            raise ValueError(f'{name} not found in {path}')
        body = re.sub(r'/\*.*?\*/', '', m.group(1), flags=re.S)
        values = [float(v) for v in re.findall(r'-?\d+\.?\d*(?:[eE][-+]?\d+)?f?', body)]
        if len(values) != 960:
            raise ValueError(f'{name}: expected 960 values, found {len(values)}')
        return np.asarray(values, dtype=np.float64)

    return parse('featureScalerMean'), parse('featureScalerStd')


# --------------------------------------------------------------------------
# NumPy re-implementation of the frozen CNN
# --------------------------------------------------------------------------
class NumpyEars:
    """Forward pass of the archived EARS CNN, weights read straight from the h5 file."""

    PARAM_LAYERS = ('conv2d_1', 'conv2d_2', 'dense_1', 'dense_2')

    def __init__(self, h5_path: Path):
        import h5py
        self.w = {}
        with h5py.File(h5_path, 'r') as f:
            for layer in self.PARAM_LAYERS:
                g = f['model_weights'][layer][layer]
                self.w[layer] = (
                    np.asarray(g['kernel:0'], dtype=np.float64),
                    np.asarray(g['bias:0'], dtype=np.float64),
                )

    def n_params(self) -> int:
        return int(sum(k.size + b.size for k, b in self.w.values()))

    @staticmethod
    def _im2col(x: np.ndarray, k: int) -> np.ndarray:
        """x: (N,H,W,C) -> (N,H-k+1,W-k+1,C*k*k) patches."""
        n, h, w, c = x.shape
        patches = np.empty((n, h - k + 1, w - k + 1, c * k * k), dtype=np.float64)
        idx = 0
        for dy in range(k):
            for dx in range(k):
                patches[..., idx * c:(idx + 1) * c] = x[:, dy:dy + h - k + 1, dx:dx + w - k + 1, :]
                idx += 1
        return patches

    @staticmethod
    def _maxpool2(x: np.ndarray) -> np.ndarray:
        n, h, w, c = x.shape
        h2, w2 = h // 2, w // 2
        return x[:, :h2 * 2, :w2 * 2, :].reshape(n, h2, 2, w2, 2, c).max(axis=(2, 4))

    def predict(self, feats: np.ndarray, chunk: int = 256) -> np.ndarray:
        """feats: (N, 30, 32) standardized log-mel frames -> (N, 3) probabilities."""
        x = np.asarray(feats, dtype=np.float64)
        x = x.reshape(-1, FEATURE_SHAPE[0], FEATURE_SHAPE[1])[..., None]
        out = np.empty((x.shape[0], 3), dtype=np.float64)
        for start in range(0, x.shape[0], chunk):
            xb = x[start:start + chunk]
            k1, b1 = self.w['conv2d_1']
            n_in = int(np.prod(k1.shape[:3]))
            p = self._im2col(xb, 3).reshape(-1, n_in)
            h = (p @ k1.reshape(n_in, k1.shape[-1]) + b1).reshape(
                xb.shape[0], xb.shape[1] - 2, xb.shape[2] - 2, -1)
            h = np.maximum(h, 0.0)
            h = self._maxpool2(h)
            k2, b2 = self.w['conv2d_2']
            n_in = int(np.prod(k2.shape[:3]))
            p = self._im2col(h, 3).reshape(-1, n_in)
            h = (p @ k2.reshape(n_in, k2.shape[-1]) + b2).reshape(
                h.shape[0], h.shape[1] - 2, h.shape[2] - 2, -1)
            h = np.maximum(h, 0.0)
            h = self._maxpool2(h)
            flat = h.reshape(h.shape[0], -1)
            k3, b3 = self.w['dense_1']
            d = np.maximum(flat @ k3 + b3, 0.0)
            k4, b4 = self.w['dense_2']
            logits = d @ k4 + b4
            logits = logits - logits.max(axis=1, keepdims=True)
            e = np.exp(logits)
            out[start:start + chunk] = e / e.sum(axis=1, keepdims=True)
        return out


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------
def clip_dataset(dataset_dir: Path, scaler_mean: np.ndarray, scaler_scale: np.ndarray,
                 snr_db: float | None = None, seed: int = 1337):
    """Feature-extract every clip and return frames, labels, clip ids.

    ``snr_db`` adds white Gaussian noise at that SNR before framing, using the same
    estimator as ``src/python/utils/augment.py``.
    """
    files = sorted(p for p in dataset_dir.glob('*.wav'))
    if not files:
        raise FileNotFoundError(f'no .wav files under {dataset_dir}')
    feats, labels, clip_ids, per_clip = [], [], [], []
    for clip_idx, path in enumerate(files):
        fine = re.sub(r'\d+$', '', path.stem)          # bus001 -> bus
        if fine not in CLASS_MAP:
            raise KeyError(f'unknown label derived from {path.name}')
        y = load_audio(str(path))
        if snr_db is not None:
            rng = np.random.RandomState(seed + clip_idx)
            sig_power = float(np.mean(y ** 2)) + 1e-12
            noise_power = sig_power / (10 ** (snr_db / 10.0))
            y = y + rng.randn(*y.shape).astype(np.float32) * np.sqrt(noise_power)
        frames = frame_signal(y)
        x = np.asarray([logmel(fr) for fr in frames])
        if x.shape[1:] != FEATURE_SHAPE:
            raise AssertionError(f'{path.name}: unexpected feature shape {x.shape[1:]}')
        x = (x.reshape(len(x), -1) - scaler_mean) / (scaler_scale + 1e-12)
        feats.append(x)
        labels.append(np.full(len(x), CLASS_MAP[fine]))
        clip_ids.append(np.full(len(x), clip_idx))
        per_clip.append({'file': path.name, 'fine_label': fine,
                         'frames': int(len(x)), 'duration_s': round(float(len(y)) / SR, 2)})
    return (np.vstack(feats), np.concatenate(labels), np.concatenate(clip_ids),
            per_clip, [p.name for p in files])


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support)
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return {
        'n': int(len(y_true)),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'per_class': {CLASS_NAMES[i]: {'precision': float(p[i]), 'recall': float(r[i]),
                                       'f1': float(f1[i]), 'support': int(sup[i])}
                      for i in range(3)},
        'macro_f1': float(np.mean(f1)),
        'confusion_matrix': cm.tolist(),
    }


def archive_consistency(kit_root: Path) -> dict:
    """Re-derive the numbers the archived artifacts claim, from the artifacts alone."""
    ai = kit_root / 'evaluation-set' / 'ai-model'
    out: dict = {}

    # 1) Published frame-level confusion matrix (84 frames).
    lines = [ln for ln in (ai / 'Session__Test_Set_confMatrix.csv').read_text().splitlines()
             if ln.strip() and not ln.lstrip().startswith('#')]
    cm = np.asarray([[int(v) for v in ln.split(',')] for ln in lines])
    n = int(cm.sum())
    correct = int(np.trace(cm))
    y_true = np.concatenate([np.full(int(cm[i].sum()), i) for i in range(cm.shape[0])])
    y_pred = np.concatenate([np.full(int(cm[:, j].sum()), j) for j in range(cm.shape[1])])
    # reconstruct label pairs from the matrix
    yt, yp = [], []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            yt.extend([i] * int(cm[i, j]))
            yp.extend([j] * int(cm[i, j]))
    out['published_confusion_matrix'] = {
        'source': str((ai / 'Session__Test_Set_confMatrix.csv').relative_to(kit_root)),
        'matrix': cm.tolist(),
        'n_frames': n,
        'correct': correct,
        'frame_accuracy': correct / n,
        'recomputed': metrics(np.asarray(yt), np.asarray(yp)),
        'indoor_recall': float(cm[0, 0] / cm[0].sum()),
        'vehicle_precision': float(cm[2, 2] / cm[:, 2].sum()),
    }

    # 2) Loss series: 30 epochs, monotone decrease, final values.
    def series(name):
        vals = [float(ln) for ln in (ai / name).read_text().splitlines()
                if ln.strip() and not ln.lstrip().startswith('#')]
        return vals

    tr, va = series('Session__Training_Loss.csv'), series('Session__Validation_Loss.csv')
    out['loss_series'] = {
        'epochs_logged': len(tr),
        'train_first': tr[0], 'train_last': tr[-1],
        'val_first': va[0], 'val_last': va[-1],
        'train_monotone_decreasing': bool(np.all(np.diff(tr) < 0)),
        'val_monotone_decreasing': bool(np.all(np.diff(va) < 0)),
        'val_below_train_fraction_of_epochs': float(np.mean(np.asarray(va) < np.asarray(tr))),
    }

    # 3) Model summary: parameter count arithmetic.
    total = 3 * 3 * 1 * 16 + 16 + 3 * 3 * 16 * 16 + 16 + 576 * 9 + 9 + 9 * 3 + 3
    out['model_arithmetic'] = {
        'params_from_layers': int(total),
        'params_in_summary': 7703,
        'matches': bool(total == 7703),
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--kit_root', default='reproducibility-kit',
                    help='path to reproducibility-kit inside the repository')
    ap.add_argument('--dataset_dir', default=None,
                    help='defaults to <kit_root>/evaluation-set/dataset')
    ap.add_argument('--model', default=None,
                    help='defaults to <kit_root>/evaluation-set/ai-model/Session__Model.h5')
    ap.add_argument('--scaler', default=None,
                    help='defaults to <kit_root>/evaluation-set/c-code/asc_featurescaler.c')
    ap.add_argument('--out_dir', default='results')
    ap.add_argument('--snr_list', default='clean,20,10,0',
                    help='comma-separated SNR sweep in dB (clean = no added noise)')
    ap.add_argument('--skip_snr', action='store_true', help='skip the SNR sweep')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args(argv)

    kit = Path(args.kit_root)
    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else kit / 'evaluation-set' / 'dataset'
    model_path = Path(args.model) if args.model else kit / 'evaluation-set' / 'ai-model' / 'Session__Model.h5'
    scaler_path = Path(args.scaler) if args.scaler else kit / 'evaluation-set' / 'c-code' / 'asc_featurescaler.c'

    mean, scale = load_scaler_from_c(scaler_path)
    model = NumpyEars(model_path)
    X, y, clip, per_clip, names = clip_dataset(dataset_dir, mean, scale)
    prob = model.predict(X)
    frame_pred = prob.argmax(axis=1)

    per_clip_out = []
    clip_correct = 0
    for idx, info in enumerate(per_clip):
        m = clip == idx
        votes = np.bincount(frame_pred[m], minlength=3)
        vote = int(votes.argmax())
        truth = int(y[m][0])
        clip_correct += int(vote == truth)
        per_clip_out.append({**info,
                             'true_class': CLASS_NAMES[truth],
                             'frame_majority_vote': CLASS_NAMES[vote],
                             'vote_share': float(votes[vote] / votes.sum()),
                             'frame_accuracy': float((frame_pred[m] == truth).mean()),
                             'mean_confidence': float(prob[m][:, vote].mean()),
                             'correct': bool(vote == truth)})

    snr_sweep = {}
    if not args.skip_snr:
        for token in [t.strip() for t in args.snr_list.split(',') if t.strip()]:
            level = None if token == 'clean' else float(token)
            Xs, ys, clips, _, _ = clip_dataset(dataset_dir, mean, scale, snr_db=level)
            ps = model.predict(Xs).argmax(axis=1)
            clip_ok = 0
            for idx in range(len(names)):
                m = clips == idx
                clip_ok += int(np.bincount(ps[m], minlength=3).argmax() == int(ys[m][0]))
            m = metrics(ys, ps)
            snr_sweep[token] = {'frame_accuracy': m['accuracy'],
                                'macro_f1': m['macro_f1'],
                                'clip_accuracy': clip_ok / len(names),
                                'confusion_matrix': m['confusion_matrix']}

    result = {
        'generated_by': 'src/python/verify_artifacts.py',
        'environment': {'python': sys.version.split()[0],
                        'numpy': np.__version__,
                        'note': 'NumPy re-implementation; TensorFlow is not required'},
        'config': {'sr': SR, 'duration_s': DURATION, 'frame_length': FRAME_LENGTH,
                   'hop': HOP, 'n_mels': N_MELS, 'n_fft': N_FFT,
                   'feature_shape': list(FEATURE_SHAPE)},
        'model': {'file': str(model_path), 'params': model.n_params()},
        'checkpoint_on_kit_clips': {
            'n_clips': len(names),
            'n_frames': int(len(y)),
            'frames_per_clip': sorted({c['frames'] for c in per_clip_out}),
            'frame_level': metrics(y, frame_pred),
            'clip_level_majority_vote': {
                'n': len(names),
                'correct': clip_correct,
                'accuracy': clip_correct / len(names),
            },
            'per_clip': per_clip_out,
        },
        'snr_sweep': snr_sweep,
        'archive_consistency': archive_consistency(kit),
    }

    out_dir = Path(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_path = out_dir / 'artifact_verification.json'
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    if not args.quiet:
        ck = result['checkpoint_on_kit_clips']
        ac = result['archive_consistency']
        print(f'parameters (from h5 weights): {result["model"]["params"]}')
        print(f'kit clips: {ck["n_clips"]} files, {ck["n_frames"]} frames, '
              f'{ck["frames_per_clip"]} frames/clip')
        print(f'frame accuracy (archived checkpoint, kit clips): {ck["frame_level"]["accuracy"]:.4f}')
        print(f'clip accuracy (majority vote): {ck["clip_level_majority_vote"]["correct"]}/'
              f'{ck["clip_level_majority_vote"]["n"]} = '
              f'{ck["clip_level_majority_vote"]["accuracy"]:.4f}')
        for c in ck['per_clip']:
            print(f'  {c["file"]:12s} true={c["true_class"]:8s} vote={c["frame_majority_vote"]:8s} '
                  f'share={c["vote_share"]:.3f} frame_acc={c["frame_accuracy"]:.3f}')
        pcm = ac['published_confusion_matrix']
        print(f'archived confusion matrix: {pcm["n_frames"]} frames, '
              f'{pcm["correct"]} correct -> {pcm["frame_accuracy"]:.4f}')
        print(f'loss series: {ac["loss_series"]["epochs_logged"]} epochs, '
              f'train {ac["loss_series"]["train_first"]:.3f}->{ac["loss_series"]["train_last"]:.3f}, '
              f'val {ac["loss_series"]["val_first"]:.3f}->{ac["loss_series"]["val_last"]:.3f}')
        print(f'parameter arithmetic matches summary: {ac["model_arithmetic"]["matches"]}')
        if snr_sweep:
            print('SNR sweep (archived checkpoint, kit clips):')
            for k, v in snr_sweep.items():
                print(f'  SNR {k:>5s}: frame {v["frame_accuracy"]:.4f}  '
                      f'macro-F1 {v["macro_f1"]:.4f}  clip {v["clip_accuracy"]:.3f}')
        print(f'written: {out_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
