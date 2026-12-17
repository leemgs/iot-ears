#!/usr/bin/env python3
"""Ablations and error analysis around the EARS artifact audit.

Every number produced here is measured on the artifacts that are checked into
this repository; nothing is retrained and no synthetic result is reported.

Analyses
--------
A1  Aggregation: per-recording decision by majority vote, by mean posterior,
    and by the single centre frame.
A2  Frame independence: the same checkpoint evaluated only on non-overlapping
    frames (stride 33 = window/hop), i.e. the number of genuinely independent
    observations a 30 s recording contains.
A3  Standardisation provenance: the deployed C scaler versus a scaler refitted
    on the evaluation recordings themselves.
A4  Control model: a multinomial logistic regression on the identical 960
    features, trained leave-one-recording-out, to separate protocol effects
    from properties of the small convolutional network.
A5  Error structure: which class pairs are confused and how confident the
    wrong predictions are.

Output: results/ablation.json (+ console summary).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_artifacts import (CLASS_NAMES, FEATURE_SHAPE, NumpyEars, clip_dataset,
                             load_scaler_from_c, metrics)

STRIDE = 33  # FRAME_LENGTH / hop = 16896 / 512, i.e. frames with no overlap


def aggregate(prob: np.ndarray, clip: np.ndarray, n_clips: int) -> dict:
    """Clip decisions from frame posteriors under three rules."""
    majority, posterior, centre = [], [], []
    for idx in range(n_clips):
        m = clip == idx
        votes = np.bincount(prob[m].argmax(axis=1), minlength=3)
        majority.append(int(votes.argmax()))
        posterior.append(int(prob[m].mean(axis=0).argmax()))
        centre.append(int(prob[m].argmax(axis=1)[len(votes) // 2 if False else m.sum() // 2]))
    return {'majority_vote': majority, 'mean_posterior': posterior, 'centre_frame': centre}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--kit_root', default='reproducibility-kit')
    ap.add_argument('--out_dir', default='results')
    ap.add_argument('--skip_control', action='store_true')
    args = ap.parse_args(argv)

    kit = Path(args.kit_root)
    dataset = kit / 'evaluation-set' / 'dataset'
    model_path = kit / 'evaluation-set' / 'ai-model' / 'Session__Model.h5'
    scaler_path = kit / 'evaluation-set' / 'c-code' / 'asc_featurescaler.c'

    mean, scale = load_scaler_from_c(scaler_path)
    model = NumpyEars(model_path)
    X, y, clip, per_clip, names = clip_dataset(dataset, mean, scale)
    n_clips = len(names)
    prob = model.predict(X)
    pred = prob.argmax(axis=1)
    truth = np.asarray([int(y[clip == i][0]) for i in range(n_clips)])

    out: dict = {'n_clips': n_clips, 'n_frames': int(len(y)),
                 'files': names, 'true_class': [CLASS_NAMES[t] for t in truth]}

    # ---- A1 aggregation
    agg = aggregate(prob, clip, n_clips)
    out['A1_aggregation'] = {
        rule: {'correct': int(sum(p == t for p, t in zip(rules, truth))),
               'accuracy': float(np.mean([p == t for p, t in zip(rules, truth)]))}
        for rule, rules in agg.items()}

    # ---- A2 frame independence
    keep = np.zeros(len(y), dtype=bool)
    for idx in range(n_clips):
        positions = np.flatnonzero(clip == idx)
        keep[positions[::STRIDE]] = True
    Xs, ys, cs = X[keep], y[keep], clip[keep]
    ps = model.predict(Xs).argmax(axis=1)
    m = metrics(ys, ps)
    clip_ok = 0
    for idx in range(n_clips):
        sel = cs == idx
        clip_ok += int(np.bincount(ps[sel], minlength=3).argmax() == int(ys[sel][0]))
    out['A2_non_overlapping_frames'] = {
        'stride': STRIDE, 'frames_kept': int(keep.sum()),
        'frames_per_clip': [int((clip[keep] == i).sum()) for i in range(n_clips)],
        'frame_accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
        'clip_accuracy': clip_ok / n_clips,
        'confusion_matrix': m['confusion_matrix']}

    with_overlap = metrics(y, pred)
    out['A2_overlapping_frames'] = {'frames': int(len(y)),
                                    'frame_accuracy': with_overlap['accuracy'],
                                    'macro_f1': with_overlap['macro_f1']}

    # ---- A3 standardisation provenance
    from sklearn.preprocessing import StandardScaler
    raw = X * (scale + 1e-12) + mean              # undo the deployed scaler
    sc = StandardScaler().fit(raw)
    X_refit = (raw - sc.mean_) / (sc.scale_ + 1e-12)
    p_refit = model.predict(X_refit).argmax(axis=1)
    m_refit = metrics(y, p_refit)
    clip_refit = sum(int(np.bincount(p_refit[clip == i], minlength=3).argmax() == truth[i])
                     for i in range(n_clips))
    out['A3_scaler_provenance'] = {
        'deployed_scaler': {'frame_accuracy': with_overlap['accuracy'],
                            'macro_f1': with_overlap['macro_f1'],
                            'clip_accuracy': out['A1_aggregation']['majority_vote']['accuracy']},
        'refit_on_evaluation_clips': {'frame_accuracy': m_refit['accuracy'],
                                      'macro_f1': m_refit['macro_f1'],
                                      'clip_accuracy': clip_refit / n_clips},
        'mean_abs_z_deployed': float(np.abs(X).mean()),
        'mean_abs_z_refit': float(np.abs(X_refit).mean())}

    # ---- A4 control model, leave-one-recording-out
    if not args.skip_control:
        from sklearn.linear_model import LogisticRegression
        fold_acc, fold_clip, fold_pred = [], [], []
        for held in range(n_clips):
            tr, te = clip != held, clip == held
            clf = LogisticRegression(max_iter=400, C=1.0)
            clf.fit(X[tr], y[tr])
            pr = clf.predict_proba(X[te]).argmax(axis=1)
            fold_acc.append(float((pr == y[te]).mean()))
            fold_clip.append(bool(np.bincount(pr, minlength=3).argmax() == truth[held]))
            fold_pred.append(pr)
        out['A4_control_linear_model'] = {
            'model': 'multinomial logistic regression, 960 log-mel features, C=1.0',
            'protocol': 'leave-one-recording-out (9 folds)',
            'frame_accuracy_mean': float(np.mean(fold_acc)),
            'frame_accuracy_per_fold': fold_acc,
            'clip_accuracy': float(np.mean(fold_clip)),
            'clip_correct': int(sum(fold_clip))}

    # ---- A5 error structure
    cm = np.asarray(with_overlap['confusion_matrix'])
    conf = prob.max(axis=1)
    wrong = pred != y
    out['A5_error_structure'] = {
        'confusion_matrix': cm.tolist(),
        'outdoor_predicted_as_indoor_fraction': float(cm[1, 0] / cm[1].sum()),
        'indoor_predicted_as_vehicle_fraction': float(cm[0, 2] / cm[0].sum()),
        'vehicle_predicted_as_indoor_fraction': float(cm[2, 0] / cm[2].sum()),
        'mean_confidence_correct': float(conf[~wrong].mean()) if (~wrong).any() else None,
        'mean_confidence_wrong': float(conf[wrong].mean()) if wrong.any() else None,
        'overconfidence_rate': float((conf[wrong] > 0.9).sum() / max(int(wrong.sum()), 1)),
        'per_class': with_overlap['per_class']}

    # ---- A6 calibration with one recording per class (label-free in effect:
    # only the feature statistics of three clips are used), test on the other six.
    calib = [i for i in range(n_clips) if Path(names[i]).stem.endswith('001')]
    calib_mask = np.isin(clip, calib)
    sc_cal = StandardScaler().fit(raw[calib_mask])
    X_cal = (raw - sc_cal.mean_) / (sc_cal.scale_ + 1e-12)
    test_mask = ~calib_mask
    p_cal = model.predict(X_cal[test_mask]).argmax(axis=1)
    y_test, clip_test = y[test_mask], clip[test_mask]
    m_cal = metrics(y_test, p_cal)
    clip_ok_cal = 0
    for idx in [i for i in range(n_clips) if i not in calib]:
        sel = clip_test == idx
        clip_ok_cal += int(np.bincount(p_cal[sel], minlength=3).argmax() == truth[idx])
    out['A6_calibration_one_clip_per_class'] = {
        'calibration_clips': [names[i] for i in calib],
        'test_clips': [names[i] for i in range(n_clips) if i not in calib],
        'test_frames': int(test_mask.sum()),
        'frame_accuracy': m_cal['accuracy'], 'macro_f1': m_cal['macro_f1'],
        'clip_accuracy': clip_ok_cal / len([i for i in range(n_clips) if i not in calib]),
        'confusion_matrix': m_cal['confusion_matrix']}

    os.makedirs(args.out_dir, exist_ok=True)
    path = Path(args.out_dir) / 'ablation.json'
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print('A1 aggregation (clip level):', {k: round(v['accuracy'], 3)
                                          for k, v in out['A1_aggregation'].items()})
    a2 = out['A2_non_overlapping_frames']
    print(f'A2 frames: overlapping {out["A2_overlapping_frames"]["frame_accuracy"]:.3f} '
          f'({len(y)} frames) vs non-overlapping {a2["frame_accuracy"]:.3f} '
          f'({a2["frames_kept"]} frames)')
    print('A3 scaler:', {k: round(v['frame_accuracy'], 3)
                         for k, v in out['A3_scaler_provenance'].items()
                         if isinstance(v, dict)})
    if 'A4_control_linear_model' in out:
        a4 = out['A4_control_linear_model']
        print(f'A4 control linear model: frame {a4["frame_accuracy_mean"]:.3f}, '
              f'clip {a4["clip_accuracy"]:.3f} ({a4["clip_correct"]}/9)')
    a5 = out['A5_error_structure']
    print('A5 errors: outdoor->indoor %.3f, vehicle->indoor %.3f, '
          'conf(wrong) %.3f vs conf(correct) %.3f'
          % (a5['outdoor_predicted_as_indoor_fraction'],
             a5['vehicle_predicted_as_indoor_fraction'],
             a5['mean_confidence_wrong'], a5['mean_confidence_correct']))
    a6 = out['A6_calibration_one_clip_per_class']
    print(f'A6 calibration on {a6["calibration_clips"]}: frame {a6["frame_accuracy"]:.3f}, '
          f'clip {a6["clip_accuracy"]:.3f} on the other six recordings')
    print('written:', path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
