"""
Utilities to turn a HOTC2026 raw mosaic frame into an (N_bands, h, w)
hyperspectral cube, and to load ground-truth boxes.

CONFIRMED FORMAT (from real uploaded frames, 2026-07-14):
The raw PNG frames are NOT a tiled-subimage mosaic. They are a real
snapshot-mosaic sensor pattern (like a Bayer filter, generalized to N bands):
every GxG block of raw pixels contains one pixel per band, and that GxG
pattern repeats across the whole image. This is the standard IMEC/Ximea
hyperspectral snapshot-camera layout.

Verified on an actual HSI-NIR frame:
    raw size = 2045 x 1080
    2045 / 5 = 409 (exact), 1080 / 5 = 216 (exact)  -> 5x5 mosaic, 25 bands
    groundtruth_rect.txt boxes fit inside 409x216, NOT inside 2045x1080
    -> confirms annotations are given in DEMOSAICED (cube) coordinates,
       i.e. the coordinate space you get AFTER this function runs.

Per-camera band counts (from the training folder names you found):
    HSI-VIS      -> 16 bands -> 4x4 mosaic
    HSI-NIR      -> 25 bands -> 5x5 mosaic
    HSI-RedNIR   -> 15 bands -> 4x4 mosaic (one of the 16 grid slots unused)
"""
import glob
import os
import numpy as np
from PIL import Image

# band count -> (grid_h, grid_w) of the repeating mosaic pattern
GRID_SHAPE = {
    16: (4, 4),
    25: (5, 5),
    15: (4, 4),   # 15 real bands out of a 4x4=16 slot pattern; last slot dropped
}

# canonical camera-folder-name -> band count, matches your Google Drive layout
CAMERA_BANDS = {
    "HSI-VIS": 16,
    "HSI-NIR": 25,
    "HSI-RedNIR": 15,
}


def mosaic_to_cube(mosaic_path, n_bands):
    """
    Demosaic a raw HOTC2026 frame into an (n_bands, h, w) float32 cube in
    [0, 1], where h = H_raw / grid_h and w = W_raw / grid_w.

    This is strided subsampling, NOT tile-slicing: band b's image is
    raw[row_b::grid_h, col_b::grid_w], where (row_b, col_b) is band b's
    position within the repeating grid_h x grid_w block.
    """
    img = np.array(Image.open(mosaic_path))  # (H_raw, W_raw), uint16 container
    if img.ndim == 3:
        img = img[..., 0]

    grid_h, grid_w = GRID_SHAPE[n_bands]
    H, W = img.shape
    out_h, out_w = H // grid_h, W // grid_w

    cube = np.zeros((n_bands, out_h, out_w), dtype=np.float32)
    band = 0
    for r in range(grid_h):
        for c in range(grid_w):
            if band >= n_bands:
                break
            cube[band] = img[r::grid_h, c::grid_w][:out_h, :out_w]
            band += 1

    # Observed pixel range on real frames is 0-255 despite the 16-bit PNG
    # container (I;16 mode) -- confirm on your own data before trusting this
    # blindly if you see saturation or a different bit depth elsewhere.
    return cube / 255.0


def load_gt_boxes(anno_path):
    """
    Load per-frame ground-truth boxes from groundtruth_rect.txt.
    Format confirmed from real data: tab-separated "x  y  w  h" per line,
    (x, y) = top-left corner, one line per frame.
    Returns an (T, 4) float array.
    """
    boxes = np.loadtxt(anno_path)  # whitespace/tab delimited, no need to specify
    if boxes.ndim == 1:
        boxes = boxes[None, :]
    return boxes.astype(np.float32)

def load_init_box(anno_path):
    """
    Load a single first-frame box from init_rect.txt (confirmed format:
    "x  y  w  h", one line, no full per-frame trajectory). Used for
    validation-style sequences that only give the frame-1 box.
    """
    box = np.loadtxt(anno_path)
    return box.astype(np.float32)


def find_frames(seq_dir):
    """
    Return sorted frame paths for a sequence, handling both real layouts
    seen in the actual dataset:
        seq_dir/img/0001.png, ...   (confirmed on bracelet/car/basketball2)
        seq_dir/0001.png, ...       (confirmed on apple, no img/ subfolder)
    """
    img_dir = os.path.join(seq_dir, "img")
    if os.path.isdir(img_dir):
        return sorted(glob.glob(os.path.join(img_dir, "*.png")))
    return sorted(glob.glob(os.path.join(seq_dir, "*.png")))