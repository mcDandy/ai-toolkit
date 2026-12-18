"""
Where do the samples sit relative to the training images?

At every sample step the generated images and the dataset images are compared
in a shared embedding space:

  sample_dataset_similarity  mean over samples of the cosine similarity to the
                             closest training image. Rising = the concept is
                             being picked up. Pinned near the top = samples are
                             near-copies of specific training images.
  sample_diversity           1 - mean pairwise similarity between this step's
                             samples. Different prompts should look different;
                             a steady fall is the early sign of collapse, where
                             every prompt turns into the same picture.
  sample_drift_from_base     mean distance of each prompt's sample from that
                             same prompt's first (pre-training) sample. Should
                             grow then level off; still accelerating late in a
                             run usually means overcooking.

The default space is the model's own latent space ("latent"): dataset images
are the latents ai-toolkit already cached for training, read with
FileItemDTO.get_latent() (so this needs cache_latents / cache_latents_to_disk;
without it only the sample-side metrics are produced), and samples are encoded
with the model's own encode_images and the VAE that is already loaded. No extra model is downloaded or loaded, which matters when the model's
other encoders are a multi-GB LLM. Latents are reduced to a resolution
independent feature (4x4 pooled channels + per-channel std) and standardised
per feature, so different bucket sizes and aspect ratios stay comparable. This
captures layout and colour rather than semantics, which is what copying and
collapse look like anyway.

Setting `embedding_model` to a CLIP checkpoint switches to CLIP image
embeddings instead (semantic, but a separate ~600 MB model).

The map is laid out twice, both times on the dataset plus the baseline samples
and both kept fixed so every later step lands in the same picture:

  pca   the 2D PCA axes, projected onto. Linear, so a sample that looks like
        nothing in the dataset still lands outside the cloud.
  tsne  a t-SNE layout of the same points. Nonlinear, so it pulls the cloud
        apart and the clusters show; samples that were not part of the fit are
        placed by their k nearest neighbours in the embedding.

A sample that was not part of the fit is placed at the similarity-weighted mean
of its nearest neighbours' coordinates in whichever layout it is dropped into.
When the dataset changes, unchanged image features are reused, changed/new
images are encoded, and removed images are dropped before projecting onto the
same axes.
"""
import glob
import json
import os
import re
import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
_SAMPLE_RE = re.compile(r'__(\d{9})_(\d+)\.[^.]+$')


def sample_files(samples_dir: str, step: int) -> List[Tuple[int, str]]:
    """(prompt_idx, path) of the image samples written for `step`."""
    files = []
    for path in glob.glob(os.path.join(samples_dir, f'*__{step:09d}_*')):
        m = _SAMPLE_RE.search(os.path.basename(path))
        if m and path.lower().endswith(IMAGE_EXTS):
            files.append((int(m.group(2)), path))
    return sorted(files)


def _write_json(path: str, data) -> None:
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _file_signature(path: str) -> Optional[str]:
    try:
        stat = os.stat(path)
        return f'{stat.st_size}:{stat.st_mtime_ns}'
    except OSError:
        return None


def _spread(xy: np.ndarray) -> np.ndarray:
    """Centre a layout on 0 and scale it so ~95% of the points sit inside a
    unit radius, which keeps it on a par with the PCA coordinates."""
    xy = xy - xy.mean(axis=0)
    radius = float(np.percentile(np.hypot(xy[:, 0], xy[:, 1]), 95))
    return (xy / max(radius, 1e-9)).astype(np.float32)


def _z_axis(centered: np.ndarray, comps: np.ndarray) -> Optional[np.ndarray]:
    """The third map axis: the leading direction of `centered` once the two stored
    axes are projected out. Derived rather than refitted so that a cache written
    before the third axis existed keeps its exact x/y, with z only adding to them."""
    if centered.ndim != 2 or centered.shape[0] < 3 or comps.ndim != 2:
        return None
    basis = comps[:2]
    resid = centered - (centered @ basis.T) @ basis
    try:
        _, sigma, vt = np.linalg.svd(resid, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if not len(vt) or sigma[0] <= 1e-9:
        return None
    axis = vt[0] - (vt[0] @ basis.T) @ basis
    norm = float(np.linalg.norm(axis))
    return (axis / norm).astype(np.float32) if norm > 1e-9 else None


def _tsne(dist_sq: np.ndarray, perplexity: float = 30.0, iters: int = 300,
          exaggeration_until: int = 50, seed: int = 0) -> np.ndarray:
    """Plain t-SNE on a squared-distance matrix, centred and scaled. Deterministic.

    Only ever fitted once per run on the dataset plus the baseline samples (a
    couple of thousand points at most), so the O(n^2) terms are affordable and
    there is no Barnes-Hut tree and no scipy or sklearn dependency.
    """
    n = int(dist_sq.shape[0])
    if n < 4:
        return np.zeros((n, 2), np.float32)
    perplexity = float(min(perplexity, max(2.0, (n - 1) / 4.0)))
    target = np.full(n, perplexity * np.log(2.0))

    # one bandwidth per point, by binary search on its conditional entropy
    beta = np.ones(n)
    lo, hi = np.zeros(n), np.full(n, np.inf)
    for _ in range(60):
        p = np.exp(-dist_sq * beta[:, None])
        np.fill_diagonal(p, 0.0)
        sum_p = np.maximum(p.sum(axis=1), 1e-12)
        entropy = np.log(sum_p) + beta * (dist_sq * p).sum(axis=1) / sum_p
        too_flat = entropy > target
        # too flat means the answer is above beta, too peaked means below it
        above = np.where(np.isinf(hi), beta * 2.0, (beta + hi) / 2)
        below = (beta + lo) / 2
        current = beta
        beta = np.where(too_flat, above, below)
        hi = np.where(too_flat, current, hi)
        lo = np.where(too_flat, lo, current)
    P = np.exp(-dist_sq * beta[:, None])
    np.fill_diagonal(P, 0.0)
    P = np.maximum(P, 1e-12)
    P = P / P.sum(axis=1, keepdims=True)
    P = (P + P.T) / (2.0 * n)
    P = P / P.sum()

    rng = np.random.default_rng(seed)
    y = rng.standard_normal((n, 2)) * 1e-2
    vel = np.zeros_like(y)
    gains = np.ones_like(y)
    momentum, lr = 0.5, 200.0
    pe = P * 4.0
    for it in range(iters):
        if it == exaggeration_until:
            pe, momentum = P, 0.8
        dy = y[:, None, :] - y[None, :, :]
        q = 1.0 / (1.0 + (dy * dy).sum(axis=-1))
        np.fill_diagonal(q, 0.0)
        q /= max(q.sum(), 1e-12)
        grad = 4.0 * ((pe - q)[..., None] * dy).sum(axis=1)
        lagging = np.sign(grad) != np.sign(vel)
        gains[lagging] += 0.2
        gains[~lagging] *= 0.8
        np.maximum(gains, 0.05, out=gains)
        vel = momentum * vel - lr * gains * grad
        y += vel
        y -= y.mean(axis=0)
    return _spread(y)


# ---------------------------------------------------------------------------
# encoders: each returns one feature row per input, or None for inputs it
# could not handle (they are dropped from the map)
# ---------------------------------------------------------------------------

def latent_features(latent: torch.Tensor) -> Optional[np.ndarray]:
    t = getattr(latent, 'tensor', latent).detach().float().cpu()
    if t.ndim == 5 or (t.ndim == 4 and t.shape[0] == 1):
        t = t[0]
    if t.ndim == 4:
        # (C, T, H, W) video latent -> average over time
        t = t.mean(dim=1)
    if t.ndim == 3:
        pooled = F.adaptive_avg_pool2d(t[None], 4)[0].flatten()
        return torch.cat([pooled, t.flatten(1).std(dim=1)]).numpy()
    if t.ndim == 2:
        # packed (seq, dim) latent
        return torch.cat([t.mean(dim=0), t.std(dim=0)]).numpy()
    return None


class LatentEncoder:
    standardize = True

    def __init__(self, sd):
        self.sd = sd
        self.name = f"latent:{type(sd).__name__}"

    @torch.no_grad()
    def _encode_image(self, image: Image.Image) -> Optional[np.ndarray]:
        image = image.convert('RGB')
        w, h = max(16, image.width // 16 * 16), max(16, image.height // 16 * 16)
        if (w, h) != image.size:
            image = image.resize((w, h), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(image, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
        vae = getattr(self.sd, 'vae', None)
        vae_device = getattr(vae, 'device', None)
        try:
            latent = self.sd.encode_images(x[None])
        finally:
            # encode_images pulls an offloaded VAE onto the GPU; put it back
            if vae is not None and vae_device is not None and getattr(vae, 'device', None) != vae_device:
                vae.to(vae_device)
                torch.cuda.empty_cache()
        return latent_features(latent)

    def embed_dataset(self, items) -> List[Optional[np.ndarray]]:
        # the latents ai-toolkit already cached for training, read through its
        # own accessor; nothing is encoded here. Without cache_latents there
        # are none and the map only shows the samples.
        out = []
        missing = 0
        for item in items:
            try:
                latent = item.get_latent()
                if latent is None:
                    missing += 1
                    out.append(None)
                    continue
                out.append(latent_features(latent))
                # drops a disk-loaded latent again unless the dataset keeps them in memory
                item.cleanup_latent()
            except Exception as e:
                print(f"[training_insights] could not embed {item.path}: {e}")
                out.append(None)
        if missing:
            print(f"[training_insights] {missing} dataset images have no cached latent and are left off the "
                  f"dataset map (turn on cache_latents or cache_latents_to_disk to include them)")
        return out

    def embed_images(self, paths: List[str]) -> List[Optional[np.ndarray]]:
        out = []
        for p in paths:
            try:
                out.append(self._encode_image(Image.open(p)))
            except Exception as e:
                print(f"[training_insights] could not embed {p}: {e}")
                out.append(None)
        return out


class ClipEncoder:
    standardize = False

    def __init__(self, model_name: str, device: str = 'cpu'):
        self.name = model_name
        self.device = device
        self._model = None
        self._processor = None

    @torch.no_grad()
    def embed_images(self, paths: List[str]) -> List[Optional[np.ndarray]]:
        if self._model is None:
            from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
            self._processor = CLIPImageProcessor.from_pretrained(self.name)
            self._model = CLIPVisionModelWithProjection.from_pretrained(self.name).eval()
        dtype = torch.float16 if self.device.startswith('cuda') else torch.float32
        self._model.to(self.device, dtype=dtype)
        out: List[Optional[np.ndarray]] = []
        try:
            for start in range(0, len(paths), 16):
                images, ok = [], []
                for p in paths[start:start + 16]:
                    try:
                        images.append(Image.open(p).convert('RGB'))
                        ok.append(True)
                    except Exception:
                        ok.append(False)
                emb = iter([])
                if images:
                    pixels = self._processor(images=images, return_tensors='pt')['pixel_values']
                    emb = iter(self._model(pixel_values=pixels.to(self.device, dtype=dtype)).image_embeds.float().cpu().numpy())
                out.extend(next(emb) if good else None for good in ok)
        finally:
            if self.device != 'cpu':
                # hand the VRAM back to training between sample steps
                self._model.to('cpu')
                torch.cuda.empty_cache()
        return out

    def embed_dataset(self, items) -> List[Optional[np.ndarray]]:
        return self.embed_images([item.path for item in items])


# ---------------------------------------------------------------------------


class EmbeddingMap:
    def __init__(
        self,
        insights_dir: str,
        samples_dir: str,
        dataset_items: list,
        start_step: int,
        encoder,
        max_dataset_images: int = 1500,
    ):
        self.insights_dir = insights_dir
        self.samples_dir = samples_dir
        self.encoder = encoder
        os.makedirs(insights_dir, exist_ok=True)

        by_path = {}
        for item in dataset_items:
            if item.path.lower().endswith(IMAGE_EXTS):
                by_path.setdefault(item.path, item)
        paths = sorted(by_path)
        if len(paths) > max_dataset_images:
            keep = np.linspace(0, len(paths) - 1, max_dataset_images).round().astype(int)
            paths = [paths[i] for i in keep]
        self._pending_items = [by_path[p] for p in paths]
        self.requested_paths = paths
        self.requested_signatures = {p: _file_signature(p) for p in paths}
        self._cached_raw_by_path: Dict[str, np.ndarray] = {}
        # dataset_paths shrinks to images that could actually be embedded
        self.dataset_paths = paths

        self.map_path = os.path.join(insights_dir, 'embedding_map.json')
        self.state_path = os.path.join(insights_dir, 'embedding_state.npz')

        # raw encoder features; embeddings are standardised + normalised from these
        self.dataset_raw: Optional[np.ndarray] = None
        self.dataset_emb: Optional[np.ndarray] = None
        self.feat_mu: Optional[np.ndarray] = None
        self.feat_sigma: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None
        self.comps: Optional[np.ndarray] = None
        # the third map axis, so the 2D view is not hiding as much as it looks like
        self.z_axis: Optional[np.ndarray] = None
        # the second, nonlinear layout: the embeddings it was fitted on and its
        # coordinates, plus the fitted coordinates of the dataset images (by
        # path, since the dataset list itself can change between runs) and of
        # each prompt's first sample
        self.nl_ref: Optional[np.ndarray] = None
        self.nl_xy: Optional[np.ndarray] = None
        self.nl_ds_paths: List[str] = []
        self.nl_ds_xy: Optional[np.ndarray] = None
        self.nl_knn: int = 8
        # prompt index -> embedding of the first sample we ever saw for it
        self.base_emb: Dict[int, np.ndarray] = {}
        # prompt index -> step that first sample was written at
        self.base_step: Dict[int, int] = {}
        # prompt index -> its fitted coordinate in the nonlinear layout
        self.nl_base_xy: Dict[int, np.ndarray] = {}
        self.samples: List[dict] = []
        self.metrics: List[dict] = []
        self._restore(start_step)

    # ------------------------------------------------------------------

    def _restore(self, start_step: int) -> None:
        previous_paths = []
        if os.path.exists(self.state_path):
            try:
                state = np.load(self.state_path, allow_pickle=False)
                if state['model'].item() == self.encoder.name:
                    previous_paths = list(state['kept_paths'])
                    old_raw = state['dataset_raw']
                    if 'kept_signatures' in state:
                        old_signatures = list(state['kept_signatures'])
                        for path, raw, signature in zip(previous_paths, old_raw, old_signatures):
                            current_signature = self.requested_signatures.get(path)
                            if current_signature is not None and signature == current_signature:
                                self._cached_raw_by_path[path] = raw
                    if state['mean'].size:
                        self.feat_mu, self.feat_sigma = state['feat_mu'], state['feat_sigma']
                        self.mean, self.comps = state['mean'], state['comps']
                        if 'z_axis' in state and state['z_axis'].size == self.comps.shape[-1]:
                            self.z_axis = state['z_axis']
                        if self.comps.ndim == 2:
                            for i, e in zip(state['base_idx'].tolist(), state['base_emb']):
                                self.base_emb[int(i)] = e
                            if 'base_step' in state and len(state['base_step']) == len(state['base_idx']):
                                for i, s in zip(state['base_idx'].tolist(), state['base_step'].tolist()):
                                    self.base_step[int(i)] = int(s)
                        if ('nl_xy' in state and state['nl_xy'].size and state['nl_ref'].size
                                and state['nl_ref'].shape[0] == state['nl_xy'].shape[0]
                                and state['nl_ref'].shape[1] == old_raw.shape[1]):
                            self.nl_ref, self.nl_xy = state['nl_ref'], state['nl_xy']
                            self.nl_ds_paths = list(state['nl_ds_paths'])
                            self.nl_ds_xy = state['nl_ds_xy']
                            if len(self.nl_ds_paths) != (0 if self.nl_ds_xy is None else self.nl_ds_xy.shape[0]):
                                self.nl_ds_paths, self.nl_ds_xy = [], None
                            for i, e in zip(state['nl_base_idx'].tolist(), state['nl_base_xy']):
                                self.nl_base_xy[int(i)] = e
            except Exception as e:
                print(f"[training_insights] ignoring unreadable embedding cache: {e}")
        self._pending_items = [
            item for item in self._pending_items if item.path not in self._cached_raw_by_path
        ]
        if os.path.exists(self.map_path) and self.mean is not None:
            try:
                with open(self.map_path) as f:
                    data = json.load(f)
                self.samples = [s for s in data.get('samples', []) if s['step'] <= start_step]
                self.metrics = [m for m in data.get('metrics', []) if m['step'] <= start_step]
                for sample in self.samples:
                    idx = sample.pop('nearest_dataset_idx', None)
                    if idx is not None and 0 <= idx < len(previous_paths):
                        sample['nearest_dataset_path'] = previous_paths[idx]
            except Exception:
                pass

    def _save_state(self) -> None:
        base_idx = sorted(self.base_emb)
        nl_base_idx = sorted(self.nl_base_xy)
        empty = np.zeros(0, np.float32)
        dim = self.dataset_raw.shape[1] if self.dataset_raw is not None else 0
        np.savez(
            self.state_path,
            model=np.array(self.encoder.name),
            dataset_paths=np.array(self.requested_paths),
            kept_paths=np.array(self.dataset_paths),
            kept_signatures=np.array([self.requested_signatures.get(p) or '' for p in self.dataset_paths]),
            dataset_raw=self.dataset_raw,
            feat_mu=self.feat_mu if self.feat_mu is not None else empty,
            feat_sigma=self.feat_sigma if self.feat_sigma is not None else empty,
            mean=self.mean if self.mean is not None else empty,
            comps=self.comps if self.comps is not None else empty,
            z_axis=self.z_axis if self.z_axis is not None else empty,
            base_idx=np.array(base_idx, dtype=np.int64),
            base_emb=np.stack([self.base_emb[i] for i in base_idx]) if base_idx
            else np.zeros((0, dim), np.float32),
            base_step=np.array([self.base_step.get(i, -1) for i in base_idx], dtype=np.int64),
            nl_ref=self.nl_ref if self.nl_ref is not None else np.zeros((0, dim), np.float32),
            nl_xy=self.nl_xy if self.nl_xy is not None else empty,
            nl_ds_paths=np.array(self.nl_ds_paths),
            nl_ds_xy=self.nl_ds_xy if self.nl_ds_xy is not None else np.zeros((0, 2), np.float32),
            nl_base_idx=np.array(nl_base_idx, dtype=np.int64),
            nl_base_xy=np.stack([self.nl_base_xy[i] for i in nl_base_idx]) if nl_base_idx
            else np.zeros((0, 2), np.float32),
        )

    def _to_emb(self, raw: np.ndarray) -> np.ndarray:
        if self.encoder.standardize:
            raw = (raw - self.feat_mu) / self.feat_sigma
        return _normalize(raw.astype(np.float32))

    def _duplicates(self, limit: int = 200) -> List[list]:
        """Pairs of near-identical training images [i, j, similarity]: the most
        common cause of memorisation. Same embeddings as the map, so free."""
        emb = self.dataset_emb
        if emb is None or len(emb) < 2:
            return []
        threshold = 0.97 if isinstance(self.encoder, LatentEncoder) else 0.95
        sim = emb @ emb.T
        i, j = np.where(np.triu(sim, k=1) > threshold)
        order = np.argsort(-sim[i, j])[:limit]
        return [[int(i[k]), int(j[k]), float(sim[i[k], j[k]])] for k in order]

    def _project(self, emb: np.ndarray) -> np.ndarray:
        return (emb - self.mean) @ self.comps.T

    def _project_z(self, emb: np.ndarray) -> Optional[np.ndarray]:
        """The third axis, when the map has one. Separate from `_project` so the
        x/y pair stays exactly what the older caches were written with."""
        if self.z_axis is None or self.mean is None:
            return None
        return (emb - self.mean) @ self.z_axis

    def _project_nl(self, emb: np.ndarray) -> Optional[np.ndarray]:
        """Coordinates in the nonlinear layout for embeddings that were not part
        of the fit: the similarity-weighted mean of their nearest neighbours.
        Sharpened so a sample sits with the images it actually resembles rather
        than smeared across all of them."""
        if self.nl_xy is None or self.nl_ref is None or len(self.nl_ref) == 0:
            return None
        k = int(min(self.nl_knn, len(self.nl_ref)))
        sims = emb @ self.nl_ref.T
        out = np.empty((emb.shape[0], 2), np.float32)
        for row in range(emb.shape[0]):
            idx = np.argpartition(-sims[row], k - 1)[:k]
            w = np.clip(sims[row, idx], 0.0, None) ** 4
            total = float(w.sum())
            out[row] = (self.nl_xy[idx] * w[:, None]).sum(axis=0) / (total if total > 0 else k)
        return out

    def _dataset_nl(self, emb: np.ndarray) -> Optional[np.ndarray]:
        """Nonlinear coordinates for the dataset: the position the layout was
        fitted with, falling back to a kNN drop-in for images added since."""
        if self.nl_xy is None:
            return None
        known = dict(zip(self.nl_ds_paths, self.nl_ds_xy))
        missing = [i for i, p in enumerate(self.dataset_paths) if p not in known]
        projected = self._project_nl(emb[missing]) if missing else np.zeros((0, 2), np.float32)
        rows, j = [], 0
        for i, p in enumerate(self.dataset_paths):
            if p in known:
                rows.append(known[p])
            else:
                rows.append(projected[j])
                j += 1
        return np.stack(rows).astype(np.float32) if rows else np.zeros((0, 2), np.float32)

    def _fit_layout(self, fit_emb: np.ndarray, n_dataset: int, sample_prompts: List[int]) -> None:
        """Fit the nonlinear layout once, on the same points the PCA axes get:
        the dataset plus the first samples."""
        n = int(fit_emb.shape[0])
        if n < 12:
            print('[training_insights] too few images for the t-SNE map layout')
            return
        started = time.time()
        ref = fit_emb.astype(np.float32)
        # cosine distance; the embeddings are unit length, so this is the same
        # metric the similarity metrics use
        dist_sq = np.maximum(0.0, 2.0 * (1.0 - np.clip(ref @ ref.T, -1.0, 1.0))).astype(np.float64)
        try:
            xy = _tsne(dist_sq, perplexity=float(np.clip(n / 12.0, 5.0, 25.0)))
        except Exception as e:
            print(f'[training_insights] t-SNE layout failed, the map keeps only the PCA view: {e}')
            return
        self.nl_ref, self.nl_xy = ref, xy
        self.nl_ds_paths = list(self.dataset_paths[:n_dataset])
        self.nl_ds_xy = xy[:n_dataset].copy()
        for offset, i in enumerate(sample_prompts):
            self.nl_base_xy[i] = xy[n_dataset + offset]
        print(f'[training_insights] fitted the t-SNE map layout on {n} points in {time.time() - started:.1f}s')

    # ------------------------------------------------------------------

    def update(self, step: int, controls: Optional[Set[int]] = None) -> dict:
        """Process the samples written for `step`. Returns metrics to log.
        controls: prompt indices without the trigger word."""
        controls = controls or set()
        files = sample_files(self.samples_dir, step)
        if not files:
            return {}

        sample_raw = self.encoder.embed_images([p for _, p in files])
        kept = [(f, r) for f, r in zip(files, sample_raw) if r is not None]
        if not kept:
            return {}
        dim = len(kept[0][1])
        kept = [(f, r) for f, r in kept if len(r) == dim]
        files = [f for f, _ in kept]
        sample_raw = np.stack([r for _, r in kept]).astype(np.float32)

        if self.dataset_raw is None:
            if self._pending_items:
                print(f"[training_insights] embedding {len(self._pending_items)} dataset images for the dataset map...")
                rows = self.encoder.embed_dataset(self._pending_items)
            else:
                rows = []
            new_raw = {
                item.path: r for item, r in zip(self._pending_items, rows)
                if r is not None and len(r) == dim
            }
            raw_by_path = {
                **{p: r for p, r in self._cached_raw_by_path.items() if len(r) == dim},
                **new_raw,
            }
            good = [(p, raw_by_path[p]) for p in self.requested_paths if p in raw_by_path]
            self.dataset_paths = [p for p, _ in good]
            self.dataset_raw = np.stack([r for _, r in good]).astype(np.float32) if good \
                else np.zeros((0, dim), np.float32)
        self._pending_items = []

        if self.mean is not None and (
            self.mean.size != dim or self.comps is None or self.comps.ndim != 2 or self.comps.shape[1] != dim
        ):
            print("[training_insights] embedding dimensions changed; refitting the dataset map")
            self.feat_mu = self.feat_sigma = self.mean = self.comps = self.z_axis = None
            self.nl_ref = self.nl_xy = self.nl_ds_xy = None
            self.nl_ds_paths = []
            self.nl_base_xy.clear()
            self.base_emb.clear()
            self.base_step.clear()
            self.samples.clear()
            self.metrics.clear()

        if self.mean is None:
            # one-time fit: feature standardisation, then the 2D map axes
            fit_raw = np.concatenate([self.dataset_raw, sample_raw])
            self.feat_mu = fit_raw.mean(axis=0)
            self.feat_sigma = fit_raw.std(axis=0) + 1e-6
            fit = self._to_emb(fit_raw)
            self.mean = fit.mean(axis=0)
            _, _, vt = np.linalg.svd(fit - self.mean, full_matrices=False)
            comps = vt[:2]
            if comps.shape[0] < 2:
                comps = np.concatenate([comps, np.zeros((2 - comps.shape[0], fit.shape[1]), np.float32)])
            self.comps = comps.astype(np.float32)
            self.z_axis = vt[2].astype(np.float32) if vt.shape[0] > 2 else None
        self.dataset_emb = self._to_emb(self.dataset_raw) if len(self.dataset_raw) else \
            np.zeros((0, dim), np.float32)
        # a cache written before the third axis existed gets it here, from the
        # features already on disk, so resuming a run needs no refit
        if self.z_axis is None and self.mean is not None and self.comps is not None \
                and len(self.dataset_emb) > 2:
            self.z_axis = _z_axis(self.dataset_emb - self.mean, self.comps)

        sample_emb = self._to_emb(sample_raw)
        for (i, _), e in zip(files, sample_emb):
            if i not in self.base_emb:
                self.base_emb[i] = e
                self.base_step[i] = step
        if self.nl_xy is None:
            self._fit_layout(
                np.concatenate([self.dataset_emb, sample_emb]),
                len(self.dataset_emb),
                [i for i, _ in files],
            )
        self._save_state()

        # a restarted step overwrites its earlier entries
        self.samples = [s for s in self.samples if s['step'] != step]
        self.metrics = [m for m in self.metrics if m['step'] != step]

        logs = {}
        sim = sample_emb @ self.dataset_emb.T if len(self.dataset_emb) else None
        xy = self._project(sample_emb)
        sample_z = self._project_z(sample_emb)
        nl = self._project_nl(sample_emb)
        for row, (i, path) in enumerate(files):
            entry = {
                'step': step,
                'prompt_idx': i,
                'path': path,
                'x': float(xy[row, 0]),
                'y': float(xy[row, 1]),
                'base_drift': float(1.0 - np.dot(sample_emb[row], self.base_emb[i])),
                'control': i in controls,
            }
            if sample_z is not None:
                entry['z'] = float(sample_z[row])
            if nl is not None:
                # a prompt's first sample kept its fitted spot in the layout;
                # everything after it is dropped in by its nearest neighbours
                sx, sy = self.nl_base_xy[i] if self.base_step.get(i) == step and i in self.nl_base_xy \
                    else nl[row]
                entry['tx'] = float(sx)
                entry['ty'] = float(sy)
            if sim is not None:
                j = int(sim[row].argmax())
                entry['nearest_dataset_idx'] = j
                entry['nearest_dataset_path'] = self.dataset_paths[j]
                entry['nearest_similarity'] = float(sim[row, j])
            self.samples.append(entry)

        if sim is not None:
            logs['insights/sample_dataset_similarity'] = float(sim.max(axis=1).mean())
        if len(sample_emb) > 1:
            pair = sample_emb @ sample_emb.T
            n = len(sample_emb)
            logs['insights/sample_diversity'] = float(1.0 - (pair.sum() - np.trace(pair)) / (n * (n - 1)))
        logs['insights/sample_drift_from_base'] = float(
            np.mean([s['base_drift'] for s in self.samples if s['step'] == step])
        )
        # concept bleed: prompts without the trigger word should keep looking like
        # the base model. Their drift relative to the trigger prompts' drift: ~0 =
        # the concept stays on the trigger, ~1 = everything changes the same way.
        now = [s for s in self.samples if s['step'] == step]
        control = [s['base_drift'] for s in now if s.get('control')]
        concept = [s['base_drift'] for s in now if not s.get('control')]
        if control and concept:
            logs['insights/control_drift'] = float(np.mean(control))
            logs['insights/concept_drift'] = float(np.mean(concept))
            if logs['insights/concept_drift'] > 1e-4:
                logs['insights/concept_bleed'] = logs['insights/control_drift'] / logs['insights/concept_drift']
        self.metrics.append({'step': step, **{k.split('/', 1)[1]: v for k, v in logs.items()}})
        self.metrics.sort(key=lambda m: m['step'])
        self.samples.sort(key=lambda s: (s['step'], s['prompt_idx']))

        dataset_xy = self._project(self.dataset_emb) if len(self.dataset_emb) else np.zeros((0, 2))
        dataset_z = self._project_z(self.dataset_emb) if len(self.dataset_emb) else None
        dataset_nl = self._dataset_nl(self.dataset_emb)
        dataset = []
        for i, p in enumerate(self.dataset_paths):
            point = {'path': p, 'x': float(dataset_xy[i, 0]), 'y': float(dataset_xy[i, 1])}
            if dataset_z is not None:
                point['z'] = float(dataset_z[i])
            if dataset_nl is not None:
                point['tx'] = float(dataset_nl[i, 0])
                point['ty'] = float(dataset_nl[i, 1])
            dataset.append(point)
        _write_json(self.map_path, {
            'updated_at': time.time(),
            'model': self.encoder.name,
            'space': 'latent' if isinstance(self.encoder, LatentEncoder) else 'clip',
            # which 2D layouts the x/y (pca) and tx/ty (tsne) coordinates exist for
            'layouts': ['pca'] + (['tsne'] if dataset_nl is not None else []),
            'dataset': dataset,
            'samples': self.samples,
            'duplicates': self._duplicates(),
            'metrics': self.metrics,
        })
        return logs
