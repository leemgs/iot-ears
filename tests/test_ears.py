"""Unit tests for the EARS pipeline contracts and the artifact audit.

Run from the repository root:

    python3 -m pytest tests -q

Tests are split in two groups. The first group only needs NumPy, librosa and
scikit-learn and checks the contracts that the training and deployment scripts
rely on (framing arithmetic, feature shape, label mapping, the NumPy forward
pass, and the published numbers). The second group is skipped when the
reproducibility kit is not present.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src' / 'python'))

import verify_artifacts as va  # noqa: E402

KIT = ROOT / 'reproducibility-kit'
MODEL = KIT / 'evaluation-set' / 'ai-model' / 'Session__Model.h5'
SCALER = KIT / 'evaluation-set' / 'c-code' / 'asc_featurescaler.c'
DATASET = KIT / 'evaluation-set' / 'dataset'
CM = KIT / 'evaluation-set' / 'ai-model' / 'Session__Test_Set_confMatrix.csv'

needs_kit = pytest.mark.skipif(not (MODEL.exists() and SCALER.exists()),
                               reason='reproducibility kit not present')


# --------------------------------------------------------------------------
# configuration and feature contracts
# --------------------------------------------------------------------------
def test_config_matches_documentation():
    cfg = json.loads((ROOT / 'config' / 'ears_config.json').read_text())
    assert cfg['audio']['sample_rate'] == va.SR
    assert cfg['audio']['duration_sec'] == va.DURATION
    assert cfg['framing']['frame_length'] == va.FRAME_LENGTH
    assert cfg['framing']['hop_length'] == va.HOP
    assert cfg['features']['n_mels'] == va.N_MELS
    assert cfg['features']['n_fft'] == va.N_FFT
    assert cfg['features']['center'] is False


def test_window_and_hop_are_commensurate():
    # 16 896 = 33 * 512, and the mel spectrogram of one window has exactly
    # 1 + (16896 - 1024) / 512 = 32 columns, which fixes the 30 x 32 input.
    assert va.FRAME_LENGTH % va.HOP == 0
    assert va.FRAME_LENGTH // va.HOP == 33
    assert 1 + (va.FRAME_LENGTH - va.N_FFT) // va.HOP == va.FEATURE_SHAPE[1]


def test_frames_per_30_second_block():
    n_samples = int(va.SR * va.DURATION)
    frames = va.frame_signal(np.zeros(n_samples, dtype=np.float32))
    assert frames.shape == (905, va.FRAME_LENGTH)


def test_overlap_between_neighbouring_frames():
    overlap = (va.FRAME_LENGTH - va.HOP) / va.FRAME_LENGTH
    assert round(overlap, 4) == 0.9697


def test_logmel_shape_and_range():
    rng = np.random.RandomState(0)
    frame = rng.randn(va.FRAME_LENGTH).astype(np.float32) * 0.1
    feat = va.logmel(frame)
    assert feat.shape == va.FEATURE_SHAPE
    assert feat.max() <= 1e-6          # normalised by the frame maximum, then dB
    assert feat.min() >= -80.0 - 1e-3  # top_db = 80


def test_label_mapping_covers_all_documented_classes():
    assert va.CLASS_NAMES == ['indoor', 'outdoor', 'vehicle']
    assert len(va.CLASS_MAP) == 12
    assert set(va.CLASS_MAP.values()) == {0, 1, 2}
    assert va.CLASS_MAP['park'] == 1 and va.CLASS_MAP['bus'] == 2 and va.CLASS_MAP['home'] == 0


# --------------------------------------------------------------------------
# forward pass
# --------------------------------------------------------------------------
@needs_kit
def test_parameter_count_from_weights():
    model = va.NumpyEars(MODEL)
    assert model.n_params() == 7703


@needs_kit
def test_convolution_matches_explicit_loop():
    model = va.NumpyEars(MODEL)
    rng = np.random.RandomState(1)
    x = rng.randn(va.N_MELS, va.FEATURE_SHAPE[1])
    kernel, bias = model.w['conv2d_1']
    fast = (model._im2col(x[None, ..., None], 3).reshape(-1, 9) @ kernel.reshape(9, 16) + bias)
    fast = fast.reshape(28, 30, 16)
    ref = np.zeros((28, 30, 16))
    for i in range(28):
        for j in range(30):
            ref[i, j] = x[i:i + 3, j:j + 3].reshape(-1) @ kernel.reshape(9, 16) + bias
    assert np.allclose(fast, ref, atol=1e-12)


@needs_kit
def test_softmax_output_is_a_distribution():
    model = va.NumpyEars(MODEL)
    rng = np.random.RandomState(2)
    feats = rng.randn(4, int(np.prod(va.FEATURE_SHAPE)))
    prob = model.predict(feats)
    assert prob.shape == (4, 3)
    assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-9)
    assert (prob >= 0).all()


# --------------------------------------------------------------------------
# archived numbers
# --------------------------------------------------------------------------
def _read_confusion_matrix() -> np.ndarray:
    rows = [ln for ln in CM.read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith('#')]
    return np.asarray([[int(v) for v in r.split(',')] for r in rows])


@needs_kit
def test_published_confusion_matrix_arithmetic():
    cm = _read_confusion_matrix()
    assert cm.shape == (3, 3)
    assert cm.sum() == 84
    assert np.trace(cm) == 83
    assert round(np.trace(cm) / cm.sum(), 4) == 0.9881
    assert cm[0][0] / cm[0].sum() == pytest.approx(27 / 28)


@needs_kit
def test_scaler_has_960_mean_and_std_values():
    mean, std = va.load_scaler_from_c(SCALER)
    assert mean.shape == std.shape == (int(np.prod(va.FEATURE_SHAPE)),)
    assert (std > 0).all()
    assert -80.0 <= mean.min() and mean.max() <= 0.0


@needs_kit
def test_loss_series_are_complete():
    tr = [float(x) for x in (KIT / 'evaluation-set' / 'ai-model' / 'Session__Training_Loss.csv')
          .read_text().splitlines() if x.strip() and not x.startswith('#')]
    val = [float(x) for x in (KIT / 'evaluation-set' / 'ai-model' / 'Session__Validation_Loss.csv')
           .read_text().splitlines() if x.strip() and not x.startswith('#')]
    assert len(tr) == len(val) == 30
    assert np.all(np.diff(tr) < 0) and np.all(np.diff(val) < 0)


# --------------------------------------------------------------------------
# manuscript contracts (guards against desk-reject formalities)
# --------------------------------------------------------------------------
def test_manuscript_formalities():
    tex = (ROOT / 'paper' / 'main.tex').read_text()
    abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', tex, re.S).group(1)
    words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-\.]*", re.sub(r'\\[a-zA-Z]+', ' ', abstract)))
    assert 150 <= words <= 250, f'abstract has {words} words'
    assert tex.count('\\begin{IEEEkeywords}') == 1
    for statement in ('Funding:', 'Conflict of interest:', 'Data availability:'):
        assert statement in tex


def test_manuscript_uses_official_jsen_template():
    """Sensors-119911-2026 was returned for not using the official JSEN template."""
    paper = ROOT / 'paper'
    tex = (paper / 'main.tex').read_text()
    assert r'\documentclass[journal,twoside,web]{ieeecolor}' in tex
    assert r'\usepackage{jsen}' in tex
    assert r'\IEEEtitleabstractindextext' in tex
    assert r'\begin{wrapfigure}' in tex
    assert 'graphical_abstract.png' in tex
    assert tex.index('graphical_abstract.png') < tex.index(r'\begin{abstract}')
    for name in ('ieeecolor.cls', 'jsen.sty', 'LOGO-jsen-web.eps',
                 'LOGO-jsen-web-eps-converted-to.pdf'):
        assert (paper / name).is_file(), f'template file {name} is missing'


def test_every_bib_entry_is_cited_and_has_an_identifier():
    tex = (ROOT / 'paper' / 'main.tex').read_text()
    bib = (ROOT / 'paper' / 'refs.bib').read_text()
    keys = re.findall(r'@\w+\{([^,]+),', bib)
    assert keys
    for key in keys:
        assert key in tex, f'{key} is never cited'
        entry = bib.split('{' + key + ',', 1)[1].split('\n@', 1)[0]
        assert re.search(r'\b(doi|eprint|howpublished|url)\s*=', entry), f'{key} has no identifier'


def test_preprocess_feature_params_without_config():
    # Regression: preprocess.py crashed with AttributeError ('NoneType' has no
    # attribute 'get') when run without --config, as in the README quickstart.
    for mod in ('librosa', 'sklearn', 'tqdm'):
        pytest.importorskip(mod)
    import preprocess
    assert preprocess.feature_params(None) == (16000, 30, 1024, 512)
    cfg = json.loads((ROOT / 'config' / 'ears_config.json').read_text())
    assert preprocess.feature_params(cfg) == (16000, 30, 1024, 512)
