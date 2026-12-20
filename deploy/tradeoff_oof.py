"""Step 6: accuracy / latency / lookahead trade-off, out-of-fold only (never the test set).

Every row runs the same blend as src/final_test_eval.py on the 68 train+val drives, each predicted by the fold
model that did not train on it. Test-time differences from the submitted system:
  - the 6 all-data top-down and 2 all-data front models have no out-of-fold predictions, so the OOF "ensemble"
    uses the fold models only (6 top-down: S + SZ, 3 front: FGN15);
  - the bias correction is cross-fitted: for the drives of fold k it is the mean error on the other two folds,
    computed separately for every row (the submitted 0.586 was fitted on centred smoothing only).

Rows
  ensemble_centred    submitted pipeline: TTA + centred median/mean over 41 frames (offline)
  ensemble_causal41   same models, trailing median/mean over 41 frames (past frames only)
  ensemble_causal21   same, trailing over 21 frames (also 9 and 5; nosmooth = no smoothing)
  single_*            1 top-down S model + 1 FGN15 model, gap 2, no TTA (what deploy/ exported)
With --int8, extra rows on fold 0 only compare the single system with the top-down model in fp32 ONNX vs
dynamic INT8 ONNX (front model fp32 in both), run on every fold 0 validation frame.

Lookahead = future frames the prediction for frame t needs (20 fps), from the model inputs plus the smoothing:
  top-down t+8 (stride 2: t+16), front gap g: t+2g, centred median then mean over 41: +20 +20.
Compute = network time per output frame on this CPU, from deploy/results (ONNX fp32, INT8 for the int8 row):
  measured for the single systems, passes x median for the ensemble.

Usage (from the repository root):
  py -3.10 deploy/tradeoff_oof.py --data-root "../final_Project" [--int8]
Writes deploy/results/tradeoff_oof.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = ['set_id', 'frame_id']
TD_STRIDE_BELOW, FG_GAP3_BELOW = 55, 60
X0, K, WFG = 16, 0.2, 0.5
FPS = 20


def blend(td, fg):
    w = 1 / (1 + np.exp(-K * (fg - X0)))
    return (1 - w) * fg + w * ((1 - WFG) * td + WFG * fg)


def smooth(raw, sid, window, centred):
    if window <= 1:
        return np.asarray(raw)
    f = lambda x: (x.rolling(window, center=centred, min_periods=1).median()  # noqa: E731
                   .rolling(window, center=centred, min_periods=1).mean())
    return pd.Series(np.asarray(raw)).groupby(np.asarray(sid)).transform(f).values


def crossfit_bias(pred, d):
    """Subtract, for each fold, the mean error measured on the other folds."""
    err = pred - d.true_speed.values
    out = pred.copy()
    for k in d.fold.unique():
        m = d.fold.values == k
        out[m] -= err[~m].mean()
    return out


def score(name, pred, d, lookahead, compute_ms, note=''):
    e = pred - d.true_speed.values
    per = pd.Series(e).groupby(d.set_id.values).apply(lambda x: np.sqrt(np.mean(x ** 2)))
    return {'system': name, 'drives': d.set_id.nunique(), 'frames': len(d), 'rmse': np.sqrt(np.mean(e ** 2)),
            'mean_drive_rmse': per.mean(), 'mae': np.abs(e).mean(), 'bias': e.mean(),
            'lookahead_frames': lookahead, 'lookahead_s': lookahead / FPS, 'compute_ms': compute_ms, 'note': note}


def load_oof(out_dir):
    read = lambda f, col: pd.read_csv(os.path.join(out_dir, f)).set_index(KEY)[col]  # noqa: E731
    parts = []
    for k in range(3):
        base = pd.read_csv(os.path.join(out_dir, f'oof_preds_CV_ConvNeXt_TopDown17S_fold{k}.csv'))
        d = base[KEY + ['true_speed']].copy()
        d['fold'] = k
        at = lambda s: s.reindex(pd.MultiIndex.from_frame(d[KEY])).values  # noqa: E731
        s1 = {m: at(read(f'oof_preds_CV_ConvNeXt_TopDown17{m}_fold{k}.csv', 'pred_speed')) for m in ('S', 'SZ')}
        s2 = {m: at(read(f'stridetta_CV_ConvNeXt_TopDown17{m}_fold{k}_Validation.csv', 'pred_s2')) for m in ('S', 'SZ')}
        g = pd.read_csv(os.path.join(out_dir, f'gaptta_CV_FGN15_fold{k}_Validation.csv')).set_index(KEY)
        g = g.reindex(pd.MultiIndex.from_frame(d[KEY]))
        d['td_single'] = s1['S']
        d['fg_single'] = g['g2'].values
        td1 = (s1['S'] + s1['SZ']) / 2
        td2 = (s2['S'] + s2['SZ']) / 2
        d['td_ens'] = np.where(td1 < TD_STRIDE_BELOW, (td1 + td2) / 2, td1)
        gg = {j: ((g[f'g{j}'] + g[f'g{j}_flip']) / 2).values for j in (1, 2, 3)}
        d['fg_ens'] = np.where(gg[2] < FG_GAP3_BELOW, (gg[1] + gg[2] + gg[3]) / 3, (gg[1] + gg[2]) / 2)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    assert not d.isna().any().any(), 'missing OOF predictions'
    return d


def int8_fold0(root, d):
    """Single system on every fold 0 validation frame: top-down ONNX fp32 vs dynamic INT8, front ONNX fp32."""
    import onnxruntime as ort
    from torch.utils.data import DataLoader
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(HERE, '..', 'src'))
    from quantize_int8 import dataset  # noqa: E402
    preds = {}
    for name, view, f in (('td_fp32', 'td', 'td.onnx'), ('td_int8', 'td', 'td_int8_dynamic.onnx'),
                          ('fg_fp32', 'fg', 'fg.onnx')):
        path = os.path.join(HERE, 'onnx', f)
        if not os.path.exists(path):
            sys.exit(f'{path} not found: run deploy/export_onnx.py and deploy/quantize_int8.py first')
        sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        p, sids, fids = [], [], []
        for x, _, s, fr in DataLoader(dataset(view, root, 'Validation'), batch_size=32, num_workers=4):
            p.append(sess.run(None, {'input': x.numpy()})[0].ravel() * 100.0)
            sids += list(s)
            fids += fr.tolist()
        preds[name] = pd.Series(np.concatenate(p), index=pd.MultiIndex.from_arrays([sids, fids], names=KEY))
        print(f'  {name}: {len(sids)} frames', flush=True)
    d0 = d[d.fold == 0].reset_index(drop=True)
    for name, s in preds.items():
        d0[name] = s.reindex(pd.MultiIndex.from_frame(d0[KEY])).values
    assert not d0[list(preds)].isna().any().any()
    return d0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True, help='folder that holds outputs/ and processed_data/')
    ap.add_argument('--int8', action='store_true', help='add the fold 0 fp32 vs INT8 rows (runs ONNX on the CPU)')
    args = ap.parse_args()

    res = os.path.join(HERE, 'results')
    lat = pd.read_csv(os.path.join(res, 'latency_interleaved_cpu.csv'))
    onnx_ms = lat[lat.backend == 'onnx'].groupby('view').median_ms.median()
    q = pd.read_csv(os.path.join(res, 'int8_quantization.csv')).set_index(['view', 'method']).latency_median_ms
    single_ms = onnx_ms.td + onnx_ms.fg
    # OOF ensemble passes: top-down 6 models x stride 1 + 2; front 3 models x gaps 1, 2, 3 x plain + flip
    ens_ms = 12 * onnx_ms.td + 18 * onnx_ms.fg

    d = load_oof(os.path.join(args.data_root, 'outputs'))
    raw_ens = blend(d.td_ens.values, d.fg_ens.values)
    raw_single = blend(d.td_single.values, d.fg_single.values)
    rows = []
    for name, raw, model_la, ms in (('ensemble', raw_ens, 16, ens_ms), ('single', raw_single, 8, single_ms)):
        for tag, window, centred in (('centred41', 41, True), ('causal41', 41, False), ('causal21', 21, False),
                                     ('causal9', 9, False), ('causal5', 5, False),
                                     ('nosmooth', 1, False)):
            la = model_la + (40 if centred else 0)
            pred = crossfit_bias(smooth(raw, d.set_id, window, centred), d)
            rows.append(score(f'{name}_{tag}', pred, d, la, ms,
                              'submitted pipeline (offline)' if (name, tag) == ('ensemble', 'centred41') else ''))
            print(f'{rows[-1]["system"]:20s} RMSE {rows[-1]["rmse"]:.3f}', flush=True)

    if args.int8:
        print('running ONNX on every fold 0 validation frame ...', flush=True)
        d0 = int8_fold0(args.data_root, d)
        for td_col, ms in (('td_fp32', single_ms), ('td_int8', q['td', 'dynamic'] + onnx_ms.fg)):
            raw = blend(d0[td_col].values, d0.fg_fp32.values)
            for tag, window in (('causal9', 9), ('causal5', 5), ('nosmooth', 1)):
                sm = smooth(raw, d0.set_id, window, False)
                # fold 0 only: bias from folds 1 and 2 of the matching single_fp32 OOF row
                other = d[d.fold != 0]
                b = (smooth(blend(other.td_single.values, other.fg_single.values), other.set_id, window, False)
                     - other.true_speed.values).mean()
                rows.append(score(f'single_{td_col}_{tag}_fold0', sm - b, d0, 8, ms, 'fold 0 only, ONNX'))
                print(f'{rows[-1]["system"]:28s} RMSE {rows[-1]["rmse"]:.3f}', flush=True)

    out = pd.DataFrame(rows)
    print('\n' + out.drop(columns=['note']).to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    out.to_csv(os.path.join(res, 'tradeoff_oof.csv'), index=False)
    print(f'saved {os.path.join(res, "tradeoff_oof.csv")}')


if __name__ == '__main__':
    main()
