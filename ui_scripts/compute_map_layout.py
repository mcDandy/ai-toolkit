"""Fit the t-SNE layout for a job whose sample map was written before it existed.

The Samples vs. dataset map gained a second 2D layout next to the PCA one: a
t-SNE of the same cached features, which pulls the dataset cloud apart so the
local neighbourhoods are readable. Training fits it once, on the dataset plus
the first samples, and writes tx/ty next to every x/y.

Runs recorded before that change have no tx/ty at all, so the UI has nothing to
switch to. The features are still sitting in insights/embedding_state.npz, so
the layout can be fitted after the fact without touching a single image:

    python ui_scripts/compute_map_layout.py --job plfun-minimax_image4
    python ui_scripts/compute_map_layout.py --all

The dataset gets the coordinate it was actually fitted with, and so does each
prompt's first sample. The samples in between were never cached, so they are
placed by Shepard interpolation of the dataset's own PCA -> t-SNE correspondence
-- the same "drop it in beside its neighbours" rule training uses for anything
that arrives after the fit.

The script also adds the map's third axis, z: the leading direction of the cached
features once the two stored axes are projected out, so the existing x/y keep
their exact meaning and z only adds to them (the first two axes of a 400-d
embedding typically carry a quarter of its variance). Dataset images and each
prompt's first sample get their real score, the rest are interpolated the same way.

The fitted layout is written back into the .npz, so resuming the job afterwards
keeps exactly these coordinates instead of fitting a different ones.
"""

import argparse
import glob
import importlib.util
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULE_PATH = os.path.join(REPO_ROOT, 'extensions', 'training_insights', 'embedding_map.py')


def load_module():
    """The module by path: importing the extension package would pull in torch,
    diffusers and every other model file just to reuse two numpy helpers."""
    spec = importlib.util.spec_from_file_location('training_insights_embedding_map', MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _shepard(src, dst, queries, k=12):
    """dst coordinates for `queries`, weighted by 1/d^2 of their k nearest
    `src` points. An exact match keeps its own coordinate."""
    from scipy.spatial import cKDTree

    if len(src) == 0 or len(queries) == 0:
        return None
    dist, idx = cKDTree(src).query(queries, k=min(k, len(src)))
    weight = 1.0 / np.maximum(dist, 1e-9) ** 2
    weight /= weight.sum(axis=1, keepdims=True)
    return np.einsum('nk,nkd->nd', weight, dst[idx])


def _write_map(path, data):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f)


def backfill(folder, module, force=False):
    """Adds tx/ty to one job's embedding_map.json. Returns a one-line status."""
    insights = os.path.join(folder, 'insights')
    map_path = os.path.join(insights, 'embedding_map.json')
    recovered_path = os.path.join(insights, 'embedding_map_recovered.json')
    state_path = os.path.join(insights, 'embedding_state.npz')
    if not os.path.exists(map_path):
        return 'no embedding_map.json'
    with open(map_path, encoding='utf-8') as f:
        data = json.load(f)
    dataset = data.get('dataset') or []
    if (not force and 'tsne' in (data.get('layouts') or []) and len(dataset)
            and all(d.get('z') is not None for d in dataset)):
        return 'already has the t-SNE layout and the third axis (use --force)'
    if not os.path.exists(state_path):
        return 'no embedding_state.npz to fit the layout from'

    state = dict(np.load(state_path, allow_pickle=False))
    if str(state['model'].item()) != str(data.get('model')):
        return 'cached features are for a different encoder'
    raw = state['dataset_raw']
    kept = [str(p) for p in state['kept_paths']]
    if not len(raw) or not len(kept):
        return 'no cached dataset features'

    started = time.time()
    # the same standardise + L2 normalise the map itself uses
    if data.get('space') != 'clip':
        raw = (raw - state['feat_mu']) / state['feat_sigma']
    emb = module._normalize(raw.astype(np.float32))

    # the map's third axis. An older state file has no z_axis stored, and deriving
    # it from the cached features leaves the two existing axes exactly as they are.
    z_axis = state.get('z_axis')
    z_by_path = {}
    new_z_axis = False
    if ('mean' in state and 'comps' in state and len(state['comps'])
            and state['comps'].shape[-1] == emb.shape[1]):
        new_z_axis = z_axis is None or len(np.asarray(z_axis)) != emb.shape[1]
        if new_z_axis:
            z_axis = module._z_axis(emb - state['mean'], state['comps'])
        if z_axis is not None:
            z_axis = np.asarray(z_axis, np.float64)
            z_by_path = {p: float((e - state['mean']) @ z_axis) for p, e in zip(kept, emb)}

    base_idx = [int(i) for i in state['base_idx']] if 'base_idx' in state else []
    base_emb = state['base_emb'] if 'base_emb' in state else np.zeros((0, emb.shape[1]), np.float32)
    samples = data.get('samples') or []
    # the step each prompt first appeared at, for the exact fitted coordinate
    first_step = {}
    for s in samples:
        first_step.setdefault(s['prompt_idx'], s['step'])
    if 'base_step' in state and len(state['base_step']) == len(base_idx):
        first_step.update(
            {int(i): int(st) for i, st in zip(base_idx, state['base_step'].tolist()) if int(st) >= 0}
        )

    reusable = (
        'nl_xy' in state and state['nl_xy'].size and 'nl_ref' in state
        and state['nl_ref'].shape[:1] == state['nl_xy'].shape[:1]
        and state['nl_ref'].shape[1:] == emb.shape[1:]
    )
    if reusable:
        ds_xy = dict(zip([str(p) for p in state['nl_ds_paths']], state['nl_ds_xy']))
        base_xy = {int(i): xy for i, xy in zip(state['nl_base_idx'].tolist(), state['nl_base_xy'])}
        xy = state['nl_xy']
    else:
        fit = np.concatenate([emb, base_emb]) if len(base_emb) else emb
        if fit.shape[0] < 12:
            return 'too few images for a t-SNE layout'
        # cosine distance, the metric the similarity metrics use as well
        dist_sq = np.maximum(0.0, 2.0 * (1.0 - np.clip(fit @ fit.T, -1.0, 1.0))).astype(np.float64)
        xy = module._tsne(dist_sq, perplexity=float(np.clip(fit.shape[0] / 12.0, 5.0, 25.0)))
        ds_xy = dict(zip(kept[: len(emb)], xy[: len(emb)]))
        base_xy = {i: xy[len(emb) + o] for o, i in enumerate(base_idx)}

    known = [d for d in dataset if d['path'] in ds_xy]
    if not known:
        return 'the cached layout does not cover this dataset (use --force)'
    src = np.array([[d['x'], d['y']] for d in known], np.float64)
    dst = np.array([ds_xy[d['path']] for d in known], np.float64)
    warped = _shepard(src, dst, np.array([[d['x'], d['y']] for d in dataset], np.float64))

    # the dataset's own (x, y) -> z correspondence, which is what lets us score the
    # samples: their features were never cached, only their position on the map
    with_z = [d for d in dataset if d['path'] in z_by_path]
    z_src = np.array([[d['x'], d['y']] for d in with_z], np.float64) if with_z else np.zeros((0, 2))
    z_dst = np.array([[z_by_path[d['path']]] for d in with_z], np.float64) if with_z else np.zeros((0, 1))

    exact = 0
    for i, d in enumerate(dataset):
        xy_i = ds_xy.get(d['path'], warped[i])
        d['tx'], d['ty'] = float(xy_i[0]), float(xy_i[1])
        if d['path'] in z_by_path:
            d['z'] = round(z_by_path[d['path']], 4)
    sample_xy = _shepard(src, dst, np.array([[s['x'], s['y']] for s in samples], np.float64))
    sample_z = _shepard(z_src, z_dst, np.array([[s['x'], s['y']] for s in samples], np.float64)) if len(z_src) else None
    for i, s in enumerate(samples):
        first = s['prompt_idx'] in base_xy and s['step'] == first_step.get(s['prompt_idx'])
        if first:
            xy_i, exact = base_xy[s['prompt_idx']], exact + 1
        else:
            xy_i = sample_xy[i]
        s['tx'], s['ty'] = float(xy_i[0]), float(xy_i[1])
        if sample_z is not None:
            # a prompt's first sample is its anchor image, so that one is exact too
            anchor = z_by_path.get(kept[s['prompt_idx']]) if first and s['prompt_idx'] < len(kept) else None
            s['z'] = round(anchor if anchor is not None else float(sample_z[i, 0]), 4)

    # samples recovered from an older run's images are merged in by the API, so
    # they need coordinates too or they vanish from the t-SNE view
    recovered = 0
    if os.path.exists(recovered_path):
        with open(recovered_path, encoding='utf-8') as f:
            rec = json.load(f)
        rec_samples = rec.get('samples') or []
        points = [[s['x'], s['y']] for s in rec_samples]
        if rec_samples and points:
            pts = np.array(points, np.float64)
            rec_xy = _shepard(src, dst, pts)
            rec_z = _shepard(z_src, z_dst, pts) if len(z_src) else None
            for j, s in enumerate(rec_samples):
                s['tx'], s['ty'] = float(rec_xy[j, 0]), float(rec_xy[j, 1])
                if rec_z is not None:
                    s['z'] = round(float(rec_z[j, 0]), 4)
            recovered = len(rec_samples)
            _write_map(recovered_path, rec)

    ordered = {k: data[k] for k in ('updated_at', 'model', 'space') if k in data}
    ordered['layouts'] = sorted(set((data.get('layouts') or []) + ['pca', 'tsne']))
    ordered.update({k: v for k, v in data.items() if k not in ordered})
    _write_map(map_path, ordered)

    if not reusable or new_z_axis:
        if not reusable:
            # keep the layout so a resumed run reuses it instead of refitting
            state.update(
                nl_ref=np.concatenate([emb, base_emb]) if len(base_emb) else emb,
                nl_xy=xy,
                nl_ds_paths=np.array(kept[: len(emb)]),
                nl_ds_xy=xy[: len(emb)],
                nl_base_idx=np.array(base_idx, dtype=np.int64),
                nl_base_xy=np.stack([base_xy[i] for i in base_idx]) if base_idx else np.zeros((0, 2), np.float32),
                base_step=np.array([first_step.get(i, -1) for i in base_idx], dtype=np.int64),
            )
        if new_z_axis and z_axis is not None:
            state['z_axis'] = np.asarray(z_axis, np.float32)
        np.savez(state_path, **state)

    return (
        f'{len(dataset)} dataset + {len(samples)} sample points '
        f'({exact} at their fitted position, {recovered} recovered)'
        + (', third axis added' if new_z_axis else (', third axis reused' if z_by_path else ''))
        + f' in {time.time() - started:.1f}s'
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='*', help='job folders holding an insights/ directory')
    ap.add_argument('--job', action='append', default=[], help='job name under output/, repeatable')
    ap.add_argument('--all', action='store_true', help='every job under output/ with a sample map')
    ap.add_argument('--output-dir', default=os.path.join(REPO_ROOT, 'output'), help='where the job folders live')
    ap.add_argument('--force', action='store_true', help='refit even if the layout is already there')
    args = ap.parse_args()

    folders = list(args.paths) + [os.path.join(args.output_dir, j) for j in args.job]
    if args.all:
        folders = sorted(os.path.dirname(os.path.dirname(p)) for p in glob.glob(
            os.path.join(args.output_dir, '*', 'insights', 'embedding_map.json')))
    if not folders:
        ap.error('pass job folders, --job <name>, or --all')

    module = load_module()
    for folder in folders:
        name = os.path.basename(os.path.normpath(folder))
        try:
            print(f'{name}: {backfill(folder, module, args.force)}', flush=True)
        except Exception as e:  # one unreadable job should not stop the rest
            print(f'{name}: FAILED {type(e).__name__}: {e}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
