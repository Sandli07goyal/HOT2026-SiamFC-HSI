"""
Training script for SiamFC-HSI.

Usage (offline, e.g. Colab/local GPU/Kaggle GPU notebook used only for
training — keep this OUT of your submission notebook to keep runtime short):

    python train.py --root /path/to/train_sequences --epochs 30 --bands 16

Trains one model per band-count group is also possible if you'd rather not
use the shared SpectralSqueeze trick; the default here trains a single model
across all band counts using the squeeze layers in model/siamfc_hsi.py.
"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.siamfc_hsi import SiamFCHSI
from data.pair_dataset import HSIPairDataset


def logistic_loss(response, label, weight):
    # response, label, weight: (B, 1, r, r) after broadcasting label/weight
    label = label.unsqueeze(1).to(response.device)
    weight = weight.unsqueeze(1).to(response.device)
    loss = F.binary_cross_entropy_with_logits(
        response, (label + 1) / 2, weight=weight, reduction="sum"
    ) / response.shape[0]
    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="siamfc_hsi.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = HSIPairDataset(args.root)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                         num_workers=4, drop_last=True)

    model = SiamFCHSI().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                           weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.8685)  # ~decade over 30 epochs

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for batch in loader:
            z = batch["z"].to(device)
            x = batch["x"].to(device)
            label = batch["label"]
            weight = batch["weight"]

            # NOTE: a real batch will mix band counts across sequences.
            # For simplicity here, group by n_bands per batch in your
            # DataLoader (e.g. a BatchSampler keyed on n_bands) so every
            # item in a batch shares the same SpectralSqueeze branch.
            response = model(z, x)
            loss = logistic_loss(response, label, weight)

            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()

        sched.step()
        print(f"epoch {epoch+1}/{args.epochs}  loss={running/len(loader):.4f}")
        torch.save(model.state_dict(), args.out)

    print(f"saved checkpoint to {args.out}")


if __name__ == "__main__":
    main()