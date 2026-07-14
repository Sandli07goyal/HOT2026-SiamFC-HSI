"""
SiamFC one-pass-evaluation (OPE) tracker for hyperspectral cubes.

Matches the required protocol:
  - initialized from the ground-truth box in frame 1 only
  - runs forward through the rest of the sequence with no re-initialization
  - same hyperparameters for every sequence (set once below, not tuned per-video)
"""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.siamfc_hsi import SiamFCHSI
from data.pair_dataset import EZ, EX, crop_and_resize

# ---- fixed hyperparameters (same for every sequence, per the rules) ----
SCALE_STEP = 1.0375
N_SCALES = 3
SCALE_PENALTY = 0.9745
SCALE_LR = 0.59          # exponential smoothing of scale changes
WINDOW_INFLUENCE = 0.176  # cosine-window weight on the response map
RESPONSE_UPSCALE = 16     # upsample response map for sub-pixel localization


class SiamFCTracker:
    def __init__(self, weights_path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SiamFCHSI().to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

        scales = SCALE_STEP ** (np.arange(N_SCALES) - N_SCALES // 2)
        self.scales = scales.astype(np.float32)

        hann = np.hanning(17)
        window = np.outer(hann, hann)
        self.window = window / window.sum()

    @torch.no_grad()
    def init(self, cube0, box0):
        """cube0: (N, H, W) float32 array. box0: (x, y, w, h)."""
        self.box = np.array(box0, dtype=np.float32)
        self.center = self.box[:2] + self.box[2:] / 2
        self.target_wh = self.box[2:].copy()

        z_patch = crop_and_resize(cube0, self.box, EZ)
        z_tensor = torch.from_numpy(z_patch).unsqueeze(0).to(self.device)
        self.z_feat = self.model.extract_feat(z_tensor)  # cached for whole sequence

        w, h = self.target_wh
        context = (w + h) / 2.0
        self.exemplar_side = np.sqrt((w + context) * (h + context))
        self.search_side = self.exemplar_side * (EX / EZ)

    @torch.no_grad()
    def update(self, cube):
        """cube: (N, H, W) for the current frame. Returns predicted (x,y,w,h)."""
        responses = []
        for s in self.scales:
            side = self.search_side * s
            box_for_crop = np.array([
                self.center[0] - side / 2, self.center[1] - side / 2, side, side
            ], dtype=np.float32)
            x_patch = crop_and_resize(cube, box_for_crop, EX)
            x_tensor = torch.from_numpy(x_patch).unsqueeze(0).to(self.device)
            x_feat = self.model.extract_feat(x_tensor)
            resp = self.model.xcorr(self.z_feat, x_feat)  # (1,1,h,w)
            resp = F.interpolate(resp, scale_factor=RESPONSE_UPSCALE,
                                  mode="bicubic", align_corners=False)
            responses.append(resp.squeeze().cpu().numpy())

        # scale penalty discourages large sudden scale jumps
        penalties = np.ones(N_SCALES, dtype=np.float32)
        mid = N_SCALES // 2
        for i in range(N_SCALES):
            if i != mid:
                penalties[i] = SCALE_PENALTY
        peak_vals = [r.max() for r in responses]
        best_scale_idx = int(np.argmax(np.array(peak_vals) * penalties))
        response = responses[best_scale_idx]
        response -= response.min()
        response /= (response.sum() + 1e-8)
        response = (1 - WINDOW_INFLUENCE) * response + WINDOW_INFLUENCE * \
            _resize_window(self.window, response.shape)

        r, c = np.unravel_index(np.argmax(response), response.shape)
        disp = np.array([c, r], dtype=np.float32) - np.array(response.shape[::-1]) / 2.0

        side = self.search_side * self.scales[best_scale_idx]
        # convert displacement from upsampled-response pixels back to image pixels
        total_stride = 8  # backbone stride
        scale_to_search = side / EX
        disp_image = disp / RESPONSE_UPSCALE * total_stride * scale_to_search

        self.center += disp_image

        scale_change = self.scales[best_scale_idx]
        lr = SCALE_LR * (peak_vals[best_scale_idx] / (sum(peak_vals) + 1e-8))
        self.exemplar_side *= (1 - lr) + lr * scale_change
        self.search_side = self.exemplar_side * (EX / EZ)
        self.target_wh *= (1 - lr) + lr * scale_change

        box = np.array([
            self.center[0] - self.target_wh[0] / 2,
            self.center[1] - self.target_wh[1] / 2,
            self.target_wh[0], self.target_wh[1],
        ], dtype=np.float32)
        self.box = box
        return box


def _resize_window(window, shape):
    t = torch.from_numpy(window).float().unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=shape, mode="bilinear", align_corners=False)
    return t.squeeze().numpy()