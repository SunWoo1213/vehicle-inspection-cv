"""손상 4종을 각각 판단하는 U-Net(ResNet-50 인코더) 학습."""
import argparse
import glob
import json
import os
import random
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ColorJitter

CLASSES = ["Scratched", "Separated", "Crushed", "Breakage"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class DamageDataset(Dataset):
    def __init__(self, root, augment, limit=0):
        self.images = sorted(glob.glob(os.path.join(root, "images", "*.jpg")))
        if limit:
            self.images = random.Random(0).sample(self.images, min(limit, len(self.images)))
        self.augment = augment
        self.jitter = ColorJitter(0.2, 0.2, 0.2)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        mask_path = path.replace(os.sep + "images" + os.sep, os.sep + "masks" + os.sep)[:-4] + ".png"
        image = Image.open(path).convert("RGB")
        mask = np.array(Image.open(mask_path))
        if self.augment:
            image = self.jitter(image)
        image = (np.asarray(image, np.float32) / 255 - MEAN) / STD
        target = np.stack([(mask >> bit) & 1 for bit in range(len(CLASSES))]).astype(np.float32)
        if self.augment and torch.rand(1).item() < 0.5:
            image, target = image[:, ::-1], target[:, :, ::-1]
        return torch.from_numpy(image.transpose(2, 0, 1).copy()), torch.from_numpy(target.copy())


def build_model(pretrained=True):
    return smp.Unet("resnet50", encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=len(CLASSES))


@torch.no_grad()
def evaluate(model, loader, device):
    """검증 사진 전체의 픽셀을 모아 손상별 IoU를 계산한다."""
    model.eval()
    inter = torch.zeros(len(CLASSES), device=device)
    union = torch.zeros(len(CLASSES), device=device)
    for image, target in loader:
        with torch.autocast("cuda", torch.float16):
            logits = model(image.to(device))
        pred, truth = logits > 0, target.to(device) > 0.5
        inter += (pred & truth).sum((0, 2, 3))
        union += (pred | truth).sum((0, 2, 3))
    iou = (inter / union.clamp(min=1)).cpu().tolist()
    return dict(zip(CLASSES, iou)), sum(iou) / len(iou)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/damage")
    parser.add_argument("--out", default="output/damage")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="시험용: 사진 수 제한")
    args = parser.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = "cuda"
    torch.backends.cudnn.benchmark = True          # 입력 크기가 고정이라 빠른 연산을 골라 씀
    torch.set_float32_matmul_precision("high")     # RTX 40 시리즈의 TF32 사용
    os.makedirs(args.out, exist_ok=True)

    train_set = DamageDataset(os.path.join(args.data, "train"), True, args.limit)
    val_set = DamageDataset(os.path.join(args.data, "val"), False, args.limit)
    keep = args.workers > 0
    train_loader = DataLoader(train_set, args.batch, shuffle=True, num_workers=args.workers,
                              pin_memory=True, drop_last=True, persistent_workers=keep)
    val_loader = DataLoader(val_set, args.batch, num_workers=args.workers, persistent_workers=keep)

    model = build_model().to(device)
    focal, dice = smp.losses.FocalLoss("multilabel"), smp.losses.DiceLoss("multilabel")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * len(train_loader))
    scaler = torch.amp.GradScaler("cuda")
    best, history = -1.0, []
    print(f"학습 {len(train_set)}장, 검증 {len(val_set)}장", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for image, target in train_loader:
            image = image.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.float16):
                logits = model(image)
            logits = logits.float()
            loss = focal(logits, target) + dice(logits, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
        iou, miou = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "loss": total / len(train_loader), "miou": miou, "iou": iou,
               "seconds": time.time() - start, "gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
        history.append(row)
        print(json.dumps(row), flush=True)
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
        if miou > best:
            best = miou
            torch.save({"model": model.state_dict(), "classes": CLASSES, "epoch": epoch,
                        "miou": miou, "iou": iou}, os.path.join(args.out, "best.pth"))


if __name__ == "__main__":
    main()
