#!/usr/bin/env python3
"""Create every figure used in paper/main.tex from the archived artifacts.

Inputs (all inside the repository):
    reproducibility-kit/evaluation-set/ai-model/Session__Training_Loss.csv
    reproducibility-kit/evaluation-set/ai-model/Session__Validation_Loss.csv
    reproducibility-kit/evaluation-set/ai-model/Session__Test_Set_confMatrix.csv
    results/artifact_verification.json        (produced by src/python/verify_artifacts.py)

Outputs:
    paper/figures/fig_loss.pdf
    paper/figures/fig_confusion.pdf
    paper/figures/fig_clip_accuracy.pdf
    paper/figures/graphical_abstract.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AI = ROOT / 'reproducibility-kit' / 'evaluation-set' / 'ai-model'
OUT = ROOT / 'paper' / 'figures'
RESULTS = ROOT / 'results' / 'artifact_verification.json'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'font.size': 8,
    'axes.labelsize': 8,
    'axes.titlesize': 8,
    'legend.fontsize': 7,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'axes.linewidth': 0.6,
    'lines.linewidth': 1.0,
    'figure.dpi': 300,
})

CLASSES = ['indoor', 'outdoor', 'vehicle']


def read_series(path: Path) -> np.ndarray:
    vals = [float(ln) for ln in path.read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith('#')]
    return np.asarray(vals)


def fig_loss() -> None:
    tr = read_series(AI / 'Session__Training_Loss.csv')
    va = read_series(AI / 'Session__Validation_Loss.csv')
    ep = np.arange(1, len(tr) + 1)
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    ax.plot(ep, tr, color='#b2182b', marker='o', markersize=2.2, label='training')
    ax.plot(ep, va, color='#2166ac', marker='s', markersize=2.0, label='validation')
    ax.set_xlabel('epoch')
    ax.set_ylabel('categorical cross-entropy')
    ax.grid(alpha=0.25, linewidth=0.4)
    ax.set_xlim(0.5, len(tr) + 0.5)
    ax.legend(frameon=False, loc='upper right')
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / 'fig_loss.pdf', bbox_inches='tight')
    plt.close(fig)


def _annotate(ax, cm, total=False):
    cm = np.asarray(cm)
    shown = cm / cm.sum(axis=1, keepdims=True) if total else cm
    im = ax.imshow(shown, cmap='Blues', vmin=0, vmax=1 if total else shown.max())
    for i in range(3):
        for j in range(3):
            txt = f'{shown[i, j]:.2f}' if total else f'{int(cm[i, j])}'
            ax.text(j, i, txt, ha='center', va='center', fontsize=7,
                    color='white' if shown[i, j] > (0.6 if total else shown.max() * 0.6) else 'black')
    ax.set_xticks(range(3), CLASSES, rotation=25)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel('predicted')
    ax.set_ylabel('true')
    return im


def fig_confusion() -> None:
    archived = np.loadtxt(AI / 'Session__Test_Set_confMatrix.csv', delimiter=',',
                          comments='#', dtype=int)
    data = json.loads(RESULTS.read_text())
    cross = np.asarray(data['checkpoint_on_kit_clips']['frame_level']['confusion_matrix'], dtype=int)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4))
    _annotate(axes[0], archived)
    axes[0].set_title('(a) archived frame-level split (84 frames)', fontsize=8)
    _annotate(axes[1], cross, total=True)
    axes[1].set_title('(b) cross-recording evaluation (8,145 frames)', fontsize=8)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / 'fig_confusion.pdf', bbox_inches='tight')
    plt.close(fig)


def fig_clip_accuracy() -> None:
    data = json.loads(RESULTS.read_text())['checkpoint_on_kit_clips']['per_clip']
    names = [p['file'].replace('.wav', '') for p in data]
    accs = [p['frame_accuracy'] for p in data]
    colors = ['#4393c3' if p['true_class'] == 'indoor' else
              '#5aae61' if p['true_class'] == 'outdoor' else '#b2182b' for p in data]
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    bars = ax.bar(range(len(names)), accs, color=colors, width=0.7,
                  edgecolor=['none' if p['correct'] else 'black' for p in data],
                  linewidth=[0 if p['correct'] else 0.9 for p in data])
    short = {'indoor': 'ind', 'outdoor': 'out', 'vehicle': 'veh'}
    ticks = []
    for b, p, nm in zip(bars, data, names):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03,
                f'{p["frame_accuracy"]:.2f}', ha='center', fontsize=6)
        ticks.append(nm if p['correct'] else
                     f'{nm}\u2192{short[p["frame_majority_vote"]]}')
    ax.set_xticks(range(len(names)), ticks, rotation=60, ha='right')
    ax.set_ylim(0, 1.12)
    ax.set_ylabel('frame accuracy')
    ax.axhline(1 / 3, color='0.5', linestyle=':', linewidth=0.8)
    ax.text(len(names) - 0.4, 1 / 3 + 0.02, 'chance', fontsize=6, color='0.4', ha='right')
    ax.grid(axis='y', alpha=0.25, linewidth=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / 'fig_clip_accuracy.pdf', bbox_inches='tight')
    plt.close(fig)


def graphical_abstract() -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis('off')

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor='0.35', linewidth=0.9))
        ax.text(x + w / 2, y + h - 2.6, title, ha='center', va='top',
                fontsize=9.5, fontweight='bold')
        ax.text(x + w / 2, y + h - 6.8, body, ha='center', va='top',
                fontsize=6.6, linespacing=1.6)

    def arrow(x0, x1, y):
        ax.annotate('', xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle='-|>', color='0.3', linewidth=1.3))

    top, h = 40.0, 13.5
    yc = top - h / 2
    box(0.8, top - h, 23.4, h, 'Acquisition',
        'MEMS mic, 16 kHz mono\n1.056 s window\n32 ms hop (96.9 % overlap)', '#e8f1f8')
    box(25.6, top - h, 23.4, h, 'Log-mel',
        '30 x 32 x 1 features\nn_fft 1024, top-dB 80\n960 constants to C', '#fdf1e0')
    box(50.4, top - h, 23.4, h, 'CNN',
        '7,703 parameters\n2 conv + 2 dense\n30.09 KiB / 17.00 KiB', '#f6e9ef')
    box(75.2, top - h, 24.0, h, 'Decision',
        'indoor / outdoor / vehicle\nmajority vote\n517,361 MACC per frame', '#eaf4e6')
    for x0, x1 in ((24.3, 25.5), (49.1, 50.3), (73.9, 75.1)):
        arrow(x0, x1, yc)

    ax.text(1.0, 22.0, 'Measured cost on an STM32L475 node (X-CUBE-AI 4.1.0)',
            fontsize=9.0, fontweight='bold')
    ax.text(1.0, 17.0, '30.09 KiB flash   |   17.00 KiB RAM + 3.76 KiB I/O   |   '
                       '517,361 MACC per frame = 16.2 M per second of audio',
            fontsize=8.2)
    ax.text(1.0, 9.6, 'Audit of the frozen artifacts (NumPy re-implementation, no TensorFlow)',
            fontsize=9.0, fontweight='bold')
    ax.text(1.0, 4.6, 'archived frame split 0.988  ->  unseen recordings 0.630 (6/9 clips)  ->  '
                      'recalibrated constants 0.889 (6/6 clips)',
            fontsize=8.2, color='#8b1a1a')

    ax.text(50, 54.5, 'EARS: reproducible acoustic scene classification on a Cortex-M4 IoT node',
            fontsize=12.5, fontweight='bold', va='center', ha='center')
    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / 'graphical_abstract.png', dpi=200)
    plt.close(fig)


def fig_ablation() -> None:
    """Frame accuracy of the frozen weights under each intervention."""
    abl_path = ROOT / 'results' / 'ablation.json'
    if not abl_path.exists():
        print('skip fig_ablation (run src/python/audit_ablation.py first)')
        return
    abl = json.loads(abl_path.read_text())
    arch = json.loads(RESULTS.read_text())['archive_consistency']['published_confusion_matrix']

    rows = [
        ('archived frame split (84 frames)', arch['frame_accuracy'], '0.6'),
        ('cross-recording, deployed scaler', abl['A3_scaler_provenance']['deployed_scaler']['frame_accuracy'], '#b2182b'),
        ('  non-overlapping frames', abl['A2_non_overlapping_frames']['frame_accuracy'], '#d6604d'),
        ('  scaler calibrated (1 clip/class)', abl['A6_calibration_one_clip_per_class']['frame_accuracy'], '#4393c3'),
        ('  scaler refit on evaluation set', abl['A3_scaler_provenance']['refit_on_evaluation_clips']['frame_accuracy'], '#2166ac'),
        ('  linear control, leave-one-out', abl['A4_control_linear_model']['frame_accuracy_mean'], '#92c5de'),
    ]
    labels = [r[0] for r in rows][::-1]
    values = [r[1] for r in rows][::-1]
    colors = [r[2] for r in rows][::-1]

    fig, ax = plt.subplots(figsize=(3.35, 2.0))
    ax.barh(range(len(values)), values, color=colors, height=0.62)
    for i, v in enumerate(values):
        ax.text(v + 0.012, i, f'{v:.3f}', va='center', fontsize=6.5)
    ax.set_yticks(range(len(labels)), labels, fontsize=6.2)
    ax.set_xlim(0, 1.16)
    ax.set_xlabel('frame accuracy')
    ax.axvline(1 / 3, color='0.5', linestyle=':', linewidth=0.7)
    ax.grid(axis='x', alpha=0.25, linewidth=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / 'fig_ablation.pdf', bbox_inches='tight')
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_loss()
    fig_confusion()
    fig_clip_accuracy()
    fig_ablation()
    graphical_abstract()
    for p in sorted(OUT.iterdir()):
        print('wrote', p.relative_to(ROOT))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
