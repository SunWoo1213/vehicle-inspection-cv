"""전체 데이터용 학습. 중간에 멈춰도 --resume으로 이어서 할 수 있다."""
import argparse
import json
import os
import random
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Sampler

from train_damage import CLASSES, DamageDataset, build_model, evaluate


class EpochSampler(Sampler):
    """바퀴마다 정해진 순서로 섞어, 중간에 멈춰도 같은 자리부터 이어간다."""

    def __init__(self, size):
        self.size, self.epoch, self.start = size, 1, 0

    def __iter__(self):
        order = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.epoch))
        return iter(order[self.start:].tolist())

    def __len__(self):
        return self.size - self.start


def save_atomic(state, path):
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/damage_full/train")
    parser.add_argument("--val", default="data/damage/val")
    parser.add_argument("--out", default="output/damage_full")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-steps", type=int, default=2000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    os.makedirs(args.out, exist_ok=True)

    train_set = DamageDataset(args.train, True)
    val_set = DamageDataset(args.val, False)
    sampler = EpochSampler(len(train_set))
    train_loader = DataLoader(train_set, args.batch, sampler=sampler, num_workers=args.workers,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, args.batch, num_workers=2)
    steps = len(train_set) // args.batch

    model = build_model().to(device)
    focal, dice = smp.losses.FocalLoss("multilabel"), smp.losses.DiceLoss("multilabel")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * steps)
    scaler = torch.amp.GradScaler("cuda")
    best, history, first, done = -1.0, [], 1, 0
    last = os.path.join(args.out, "last.pth")
    plan = {"epochs": args.epochs, "batch": args.batch, "images": len(train_set), "lr": args.lr}
    if os.path.exists(last) and not args.resume:
        raise SystemExit(f"{last} 이 있습니다. --resume을 붙이거나 다른 --out을 쓰세요.")
    if os.path.exists(last):
        state = torch.load(last, map_location=device, weights_only=False)
        if state["plan"] != plan:
            raise SystemExit(f"설정이 저장된 학습과 다릅니다: {state['plan']} / {plan}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        best, history, first, done = state["best"], state["history"], state["epoch"], state["step"]
        print(f"이어하기: {first}바퀴 {done}/{steps}", flush=True)
    print(f"학습 {len(train_set)}장, 검증 {len(val_set)}장, 바퀴당 {steps}번", flush=True)

    def checkpoint(epoch, step):
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                     "best": best, "history": history, "epoch": epoch, "step": step,
                     "plan": plan}, last)

    for epoch in range(first, args.epochs + 1):
        model.train()
        sampler.epoch, sampler.start = epoch, done * args.batch
        start, total, begin = time.time(), torch.zeros((), device=device), done
        for step, (image, target) in enumerate(train_loader, begin + 1):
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
            total += loss.detach()
            if step % args.save_steps == 0:
                value = (total / (step - begin)).item()
                if not np.isfinite(value):
                    raise RuntimeError("loss가 정상 값이 아닙니다")
                speed = (time.time() - start) / (step - begin)
                left = speed * (steps * (args.epochs - epoch + 1) - step) / 3600
                print(f"[progress] epoch {epoch}/{args.epochs} step {step}/{steps} "
                      f"loss {value:.4f} left {left:.1f}h", flush=True)
                checkpoint(epoch, step)
        done = 0
        iou, miou = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "loss": (total / max(steps - begin, 1)).item(), "miou": miou,
               "iou": iou, "seconds": time.time() - start,
               "gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
        history.append(row)
        print(json.dumps(row), flush=True)
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
        if miou > best:
            best = miou
            save_atomic({"model": model.state_dict(), "classes": CLASSES, "epoch": epoch,
                         "miou": miou, "iou": iou}, os.path.join(args.out, "best.pth"))
        checkpoint(epoch + 1, 0)


if __name__ == "__main__":
    main()
