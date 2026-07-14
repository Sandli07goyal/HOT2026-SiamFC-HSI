"""
Runs SiamFCTracker over every validation sequence and writes submission.csv.

CRITICAL, CONFIRMED FINDING (from sample_submisson.csv + 2026training.csv on
Kaggle, 2026-07-14): the frame number in each ID is NOT a per-sequence
counter starting at 1. It's a per-camera GLOBAL running index across the
entire dataset. Example proof:
    nir-basketball1_1 ... nir-basketball1_953      (starts at 1)
    vis-apple_30791   ... vis-apple_31513            (starts at 30791!)
Both are internally contiguous (frame N, N+1, N+2, ...) but the starting
offset is different per sequence and cannot be derived locally -- it must
be read from the official ID list.

Consequence: we do NOT construct ID strings ourselves (e.g.
f"{prefix}-{seq}_{frame+1}") -- that would silently produce wrong IDs for
any sequence not starting at global frame 1, and Kaggle would not be able
to match them. Instead, this script:
    1. Reads sample_submisson.csv to get the exact, correctly-ordered list
       of IDs required for each (camera, sequence).
    2. Runs the tracker over our own local frame files in order.
    3. Assumes local frame order matches ID order (position i -> i-th ID)
       -- this is the only assumption we're still making; verify the local
       frame count matches the expected ID count per sequence (this script
       warns if they don't) before trusting a submission.

CONFIRMED submission columns: ID, x, y, width, height (from
sample_submisson.csv). CONFIRMED camera ID prefixes: nir, vis, rednir
(all three seen directly in both sample_submisson.csv and 2026training.csv).

Real folder layout (confirmed from Google Drive, 2026-07-14):
    val_root/
      HSI-VIS/<sequence_name>/{img/0001.png..., or 0001.png... directly}
      HSI-NIR/<sequence_name>/...
      HSI-RedNIR/<sequence_name>/...

Real sequences use one of two annotation styles:
    - groundtruth_rect.txt : full per-frame boxes
    - init_rect.txt + description.txt : only the frame-1 box (validation-style)

Usage:
    python generate_submission.py --val_root /path/to/validation \
        --weights siamfc_hsi.pt \
        --sample_submission /path/to/sample_submisson.csv \
        --out submission.csv
"""

import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.cube_io import mosaic_to_cube, load_gt_boxes, load_init_box, find_frames, CAMERA_BANDS
from tools.tracker import SiamFCTracker

# camera folder name -> lowercase ID prefix used in the real submission CSV
# CONFIRMED directly from sample_submisson.csv / 2026training.csv contents.
CAMERA_ID_PREFIX = {
    "HSI-VIS": "vis",
    "HSI-NIR": "nir",
    "HSI-RedNIR": "rednir",
}

ID_RE = re.compile(r"^([a-zA-Z]+)-(.+)_(\d+)$")


def load_submission_template(path):
    """
    Parse sample_submisson.csv into {(camera_prefix, seq_name): [id1, id2, ...]}
    with IDs sorted by their embedded frame number, preserving the exact
    original ID strings (never reconstruct them ourselves).
    """
    template = defaultdict(list)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            m = ID_RE.match(row["ID"])
            if not m:
                continue
            prefix, seq_name, frame_num = m.group(1), m.group(2), int(m.group(3))
            template[(prefix, seq_name)].append((frame_num, row["ID"]))

    for key in template:
        template[key].sort(key=lambda pair: pair[0])
        template[key] = [id_str for _, id_str in template[key]]
    return template


def get_init_box(seq_dir):
    """Prefer init_rect.txt (matches the OPE protocol exactly); fall back to
    the first row of groundtruth_rect.txt if that's all a sequence has."""
    init_path = os.path.join(seq_dir, "init_rect.txt")
    gt_path = os.path.join(seq_dir, "groundtruth_rect.txt")
    if os.path.isfile(init_path):
        return load_init_box(init_path)
    if os.path.isfile(gt_path):
        return load_gt_boxes(gt_path)[0]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_root", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--sample_submission", required=True,
                     help="path to sample_submisson.csv, used as the authoritative ID list")
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args()

    template = load_submission_template(args.sample_submission)
    tracker = SiamFCTracker(args.weights)

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "x", "y", "width", "height"])

        for camera_name, n_bands in CAMERA_BANDS.items():
            camera_dir = os.path.join(args.val_root, camera_name)
            if not os.path.isdir(camera_dir):
                continue
            id_prefix = CAMERA_ID_PREFIX[camera_name]

            for seq_dir in sorted(glob.glob(os.path.join(camera_dir, "*"))):
                if not os.path.isdir(seq_dir):
                    continue
                seq_name = os.path.basename(seq_dir)
                key = (id_prefix, seq_name)

                if key not in template:
                    print(f"skip: {camera_name}/{seq_name} (not in sample_submisson.csv, "
                          f"probably not part of the scored validation set)")
                    continue

                expected_ids = template[key]
                frames = find_frames(seq_dir)
                init_box = get_init_box(seq_dir)

                if not frames or init_box is None:
                    print(f"skip: {camera_name}/{seq_name} (no frames or no init box)")
                    continue

                if len(frames) != len(expected_ids):
                    print(f"WARNING: {camera_name}/{seq_name}: found {len(frames)} local "
                          f"frame(s) but sample_submisson.csv expects {len(expected_ids)}. "
                          f"Proceeding by zipping in order, but double-check this sequence.")

                n = min(len(frames), len(expected_ids))

                cube0 = mosaic_to_cube(frames[0], n_bands)
                tracker.init(cube0, init_box)
                x, y, w, h = init_box.tolist()
                writer.writerow([expected_ids[0], x, y, w, h])

                for t in range(1, n):
                    cube = mosaic_to_cube(frames[t], n_bands)
                    box = tracker.update(cube)
                    x, y, w, h = box.tolist()
                    writer.writerow([expected_ids[t], x, y, w, h])

                print(f"done: {camera_name}/{seq_name} ({n} frames)")

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()