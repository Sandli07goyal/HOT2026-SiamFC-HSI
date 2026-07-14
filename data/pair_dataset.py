"""
Exemplar/search pair sampler for SiamFC-style training on hyperspectral
sequences.

CONFIRMED real folder layout (from your Google Drive, 2026-07-14):
    root/
      HSI-VIS/
        ball/          0001.png, 0002.png, ..., groundtruth_rect.txt
        balloon/
        ...
      HSI-NIR/
        ball/
        ...
      HSI-RedNIR/
        ...
Camera folder name determines band count (see CAMERA_BANDS in cube_io.py).
Sequence folders are named after the object, not seq_XXXX.
groundtruth_rect.txt is whitespace/tab-separated "x y w h" per line.

Standard SiamFC crop protocol (unchanged from the RGB paper, just applied to
N-band cubes):
    - exemplar size Ez = 127
    - search size   Ex = 255
    - context margin p = (w + h) / 2, applied to both w and h before the
      crop is resized to Ez / Ex
"""

import glob
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .cube_io import mosaic_to_cube, load_gt_boxes, find_frames, CAMERA_BANDS

EZ = 127   # exemplar patch size
EX = 255   # search patch size
MAX_FRAME_GAP = 50  # sample the search frame within +-T frames of the exemplar frame


class HSIPairDataset(Dataset):
    """
    root should point at the 'training' folder itself, e.g.:
        HSIPairDataset('/path/to/training')
    which then contains HSI-VIS/, HSI-NIR/, HSI-RedNIR/ subfolders, each
    holding object-named sequence folders. Frames live inside an `img/`
    subfolder of each sequence (confirmed from real data, 2026-07-14):
        HSI-VIS/car/img/0001.png, ...
        HSI-VIS/car/groundtruth_rect.txt

    Every (camera, sequence) pair becomes one dataset item. Because a batch
    must share one SpectralSqueeze branch (see model/siamfc_hsi.py), use a
    band-aware batch sampler when training on more than one camera at once
    (grouping by self.n_bands_list[idx]), or train one camera folder at a
    time for simplicity.
    """

    def __init__(self, root, response_size=17, stride=8, radius_pos=16):
        self.root = root
        self.sequences = []       # list of sequence directory paths
        self.n_bands_list = []    # matching list of band counts
        skipped = []
        for camera_name, n_bands in CAMERA_BANDS.items():
            camera_dir = os.path.join(root, camera_name)
            if not os.path.isdir(camera_dir):
                continue
            for seq_dir in sorted(glob.glob(os.path.join(camera_dir, "*"))):
                if not os.path.isdir(seq_dir):
                    continue
                # A sequence is only trainable if it has a full per-frame
                # groundtruth_rect.txt. Sequences with only init_rect.txt
                # (single first-frame box, typically paired with a
                # description.txt attribute tag) have no box for later
                # frames, so we can't build a correct exemplar/search pair
                # from them -- skip rather than crash.
                if os.path.isfile(os.path.join(seq_dir, "groundtruth_rect.txt")):
                    self.sequences.append(seq_dir)
                    self.n_bands_list.append(n_bands)
                else:
                    skipped.append(seq_dir)

        if skipped:
            print(f"[HSIPairDataset] skipped {len(skipped)} sequence(s) with no "
                  f"full groundtruth_rect.txt (init-only, not trainable):")
            for s in skipped:
                print(f"    - {s}")

        self.response_size = response_size
        self.stride = stride
        self.radius_pos = radius_pos  # positive-label radius in *input pixels*
        self.label, self.weight = self._build_label()

    # ---------- label map (shared across all pairs, precomputed once) ----------
    def _build_label(self):
        r = self.response_size
        y, x = np.meshgrid(np.arange(r) - r // 2, np.arange(r) - r // 2, indexing="ij")
        dist = np.sqrt(x ** 2 + y ** 2) * self.stride
        label = np.where(dist <= self.radius_pos, 1.0, -1.0).astype(np.float32)
        n_pos = (label == 1).sum()
        n_neg = (label == -1).sum()
        weight = np.where(label == 1, 0.5 / n_pos, 0.5 / n_neg).astype(np.float32)
        return torch.from_numpy(label), torch.from_numpy(weight)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq_dir = self.sequences[idx]
        n_bands = self.n_bands_list[idx]
        frames = find_frames(seq_dir)
        boxes = load_gt_boxes(os.path.join(seq_dir, "groundtruth_rect.txt"))

        n = min(len(frames), len(boxes))  # guard against off-by-one mismatches
        t = random.randint(0, n - 1)
        lo = max(0, t - MAX_FRAME_GAP)
        hi = min(n - 1, t + MAX_FRAME_GAP)
        t2 = random.randint(lo, hi)

        z_cube = mosaic_to_cube(frames[t], n_bands)
        x_cube = mosaic_to_cube(frames[t2], n_bands)

        z_patch = crop_and_resize(z_cube, boxes[t], EZ)
        x_patch = crop_and_resize(x_cube, boxes[t2], EX, jitter=True)

        return {
            "z": torch.from_numpy(z_patch),
            "x": torch.from_numpy(x_patch),
            "label": self.label,
            "weight": self.weight,
            "n_bands": n_bands,
        }


def crop_and_resize(cube, box, out_size, jitter=False):
    """
    cube: (N, H, W) float32
    box:  (x, y, w, h) top-left format
    Returns an (N, out_size, out_size) patch, context-padded & resized per
    the SiamFC recipe.
    """
    N, H, W = cube.shape
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2

    if jitter:
        # small random translation/scale augmentation for the search patch
        cx += np.random.uniform(-0.1, 0.1) * w
        cy += np.random.uniform(-0.1, 0.1) * h
        scale_jitter = np.random.uniform(0.95, 1.05)
        w, h = w * scale_jitter, h * scale_jitter

    context = (w + h) / 2.0
    side = np.sqrt((w + context) * (h + context))

    x1 = int(round(cx - side / 2))
    y1 = int(round(cy - side / 2))
    x2 = int(round(cx + side / 2))
    y2 = int(round(cy + side / 2))

    patch = np.zeros((N, y2 - y1, x2 - x1), dtype=cube.dtype)
    src_x1, src_y1 = max(x1, 0), max(y1, 0)
    src_x2, src_y2 = min(x2, W), min(y2, H)
    dst_x1, dst_y1 = src_x1 - x1, src_y1 - y1
    dst_x2, dst_y2 = dst_x1 + (src_x2 - src_x1), dst_y1 + (src_y2 - src_y1)
    if src_x2 > src_x1 and src_y2 > src_y1:
        patch[:, dst_y1:dst_y2, dst_x1:dst_x2] = cube[:, src_y1:src_y2, src_x1:src_x2]

    return _resize_cube(patch, out_size)


def _resize_cube(cube, out_size):
    """Resize (N, h, w) -> (N, out_size, out_size) with bilinear interpolation
    via torch, to avoid a hard dependency on OpenCV."""
    t = torch.from_numpy(cube).unsqueeze(0)  # (1, N, h, w)
    t = torch.nn.functional.interpolate(
        t, size=(out_size, out_size), mode="bilinear", align_corners=False
    )
    return t.squeeze(0).numpy()