"""학습·모델 선택에 쓰지 않은 사진으로 1만 장 / 40만 장 모델을 같은 방법으로 평가한다.

사진 전체의 픽셀을 손상별로 모아 IoU·정밀도·재현율을 계산한다(임계값 0.5, 512x512).
"""
import argparse
import json
import os

import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from train_damage import CLASSES, MEAN, STD


class TestSet(Dataset):
    def __init__(self, root):
        self.root = root
        self.stems = sorted(f[:-4] for f in os.listdir(os.path.join(root, "images")) if f.endswith(".jpg"))

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        stem = self.stems[i]
        image = Image.open(os.path.join(self.root, "images", stem + ".jpg")).convert("RGB").resize((512, 512), Image.BILINEAR)
        mask = np.array(Image.open(os.path.join(self.root, "masks", stem + ".png")))
        x = (np.asarray(image, np.float32) / 255 - MEAN) / STD
        y = np.stack([(mask >> b) & 1 for b in range(len(CLASSES))]).astype(bool)
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(y), stem


@torch.no_grad()
def run(path, loader):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = smp.Unet("resnet50", encoder_weights=None, classes=len(CLASSES))
    net.load_state_dict(ckpt["model"])
    net.cuda().eval()
    tp, fp, fn = (np.zeros(len(CLASSES)) for _ in range(3))
    per_image = {}
    for x, y, stems in loader:
        pred, y = net(x.cuda()) > 0, y.cuda()
        for out, a, b in ((tp, pred, y), (fp, pred, ~y), (fn, ~pred, y)):
            out += (a & b).sum((0, 2, 3)).cpu().numpy()
        p, t = pred.any(1), y.any(1)
        inter, union = (p & t).sum((1, 2)), (p | t).sum((1, 2)).clamp(min=1)
        per_image.update(zip(stems, (inter / union).cpu().tolist()))
    iou, precision, recall = tp / (tp + fp + fn), tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1)
    table = {c: {"iou": iou[i], "precision": precision[i], "recall": recall[i]} for i, c in enumerate(CLASSES)}
    table["mean"] = {"iou": iou.mean(), "precision": precision.mean(), "recall": recall.mean()}
    return {"epoch": ckpt["epoch"], "scores": table, "per_image_any_damage_iou": per_image}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/damage/demo")
    parser.add_argument("--models", nargs="+", default=["10k=output/damage/best.pth", "400k=output/damage_full/best.pth"])
    parser.add_argument("--out", default="output/test_scores.json")
    args = parser.parse_args()
    loader = DataLoader(TestSet(args.data), 8, num_workers=0)
    result = {}
    for item in args.models:
        name, path = item.split("=", 1)
        result[name] = run(path, loader)
        print(f"[{name}] epoch {result[name]['epoch']}, 사진 {len(loader.dataset)}장")
        for c, s in result[name]["scores"].items():
            print(f"  {c:10s} IoU {100*s['iou']:.1f}  정밀도 {100*s['precision']:.1f}  재현율 {100*s['recall']:.1f}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
