"""사진 한 장 → 차종 + 부품 + 손상을 병렬로 계산해 한 화면(PNG)과 JSON으로 저장한다.

예) python pipeline/infer.py -i car.jpg
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision import transforms as T

PARTS = ["프론트범퍼", "리어범퍼", "타이어(휠)", "A필러", "C필러", "사이드미러", "앞도어", "뒷도어",
         "라디에이터그릴", "헤드램프", "리어램프", "보닛", "트렁크", "루프"]
DAMAGE = {"Scratched": ("긁힘", (255, 40, 40)), "Separated": ("이격", (0, 120, 255)),
          "Crushed": ("찌그러짐", (255, 190, 0)), "Breakage": ("파손", (190, 0, 255))}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


class CarClassifier:
    def __init__(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.names = ckpt["class_names"]
        self.net = torchvision.models.resnet50()
        self.net.fc = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(2048, len(self.names)))
        self.net.load_state_dict({k[len("resnet."):]: v for k, v in ckpt["model_state_dict"].items()})
        self.net.to(DEVICE).eval()
        self.tf = T.Compose([T.Resize((256, 256)), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])

    @torch.no_grad()
    def __call__(self, image):
        prob = self.net(self.tf(image)[None].to(DEVICE)).softmax(1)[0]
        value, index = prob.topk(3)
        return [(self.names[i], v) for v, i in zip(value.tolist(), index.tolist())]


class PartDetector:
    def __init__(self, repo, path, conf=0.3, nms=0.45):
        sys.path.insert(0, repo)
        from yolox.data.data_augment import ValTransform
        from yolox.exp import get_exp
        from yolox.utils import postprocess
        exp = get_exp(os.path.join(repo, "exps", "vehicle", "yolox_vehicle.py"), None)
        self.net = exp.get_model()
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
        self.net.to(DEVICE).eval()
        self.pre, self.post, self.conf, self.nms = ValTransform(legacy=False), postprocess, conf, nms

    @torch.no_grad()
    def __call__(self, image):
        bgr = np.array(image)[:, :, ::-1].copy()
        height, width = bgr.shape[:2]
        ratio = min(640 / height, 640 / width)
        x = torch.from_numpy(self.pre(bgr, None, (640, 640))[0])[None].float().to(DEVICE)
        out = self.post(self.net(x), len(PARTS), self.conf, self.nms, class_agnostic=True)[0]
        found = []
        for row in [] if out is None else out.cpu().numpy():
            score = float(row[4] * row[5])
            x1, y1 = [max(int(v / ratio), 0) for v in row[:2]]
            x2, y2 = min(int(row[2] / ratio), width), min(int(row[3] / ratio), height)
            if score >= self.conf and x2 > x1 and y2 > y1:
                found.append({"part": PARTS[int(row[6])], "score": score, "box": [x1, y1, x2, y2]})
        return sorted(found, key=lambda f: -f["score"])


class DamageSegmenter:
    def __init__(self, path, threshold=0.5, size=512):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.net = smp.Unet("resnet50", encoder_weights=None, classes=len(ckpt["classes"]))
        self.net.load_state_dict(ckpt["model"])
        self.net.to(DEVICE).eval()
        self.classes, self.threshold, self.size = ckpt["classes"], threshold, size
        self.info = {"epoch": ckpt["epoch"], "miou": ckpt["miou"]}
        self.tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    @torch.no_grad()
    def __call__(self, image):
        x = self.tf(image.resize((self.size, self.size), Image.BILINEAR))[None].to(DEVICE)
        prob = self.net(x).sigmoid()[0].cpu().numpy()
        return {c: cv2.resize(prob[i], image.size) > self.threshold for i, c in enumerate(self.classes)}


def combine(image, parts, masks, min_ratio=0.0005):
    """손상 덩어리마다 가장 많이 겹치는 부품 상자 하나에 넣는다(같으면 작은 상자)."""
    total = image.width * image.height
    report = {}
    for name, mask in masks.items():
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for k in range(1, count):
            if stats[k, cv2.CC_STAT_AREA] < total * min_ratio:
                mask[labels == k] = False  # 아주 작은 점은 잡음으로 보고 지움
                continue
            blob, best = labels == k, None
            for i, part in enumerate(parts):
                x1, y1, x2, y2 = part["box"]
                hit = int(blob[y1:y2, x1:x2].sum())
                key = (hit, -(x2 - x1) * (y2 - y1))
                if hit and (best is None or key > best[0]):
                    best = (key, i)
            index = best[1] if best else None
            area = best[0][0] if best else int(blob.sum())
            report[(index, name)] = report.get((index, name), 0) + area
    rows = []
    for (index, name), area in report.items():
        if index is None:
            rows.append({"part": None, "part_index": None, "damage": name, "ratio_percent": None})
        else:
            x1, y1, x2, y2 = parts[index]["box"]
            rows.append({"part": parts[index]["part"], "part_index": index, "damage": name,
                         "ratio_percent": 100 * area / ((x2 - x1) * (y2 - y1))})
    rows.sort(key=lambda r: (r["part"] is None, -(r["ratio_percent"] or 0)))
    return rows, {n: 100 * float(m.mean()) for n, m in masks.items() if m.any()}


def font(size):
    for name in ("malgunbd.ttf", "malgun.ttf"):
        path = os.path.join(r"C:\Windows\Fonts", name)
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def render(image, car, parts, masks, rows, ratios, path, max_size=(1120, 800), panel=470):
    """사진 한 장 위에 차종·부품·손상을 모두 겹쳐 그리고, 오른쪽에 정리한다."""
    scale = min(max_size[0] / image.width, max_size[1] / image.height)
    width, height, gap = int(image.width * scale), int(image.height * scale), 24
    black, gray, green = (30, 30, 30), (110, 115, 125), (0, 140, 70)

    # 1) 손상 영역을 칠하고 테두리를 그린다
    picture = image.resize((width, height)).convert("RGBA")
    edges = []
    for name, mask in masks.items():
        small = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        layer = Image.new("RGBA", picture.size, DAMAGE[name][1] + (255,))
        layer.putalpha(Image.fromarray(small * 110))
        picture = Image.alpha_composite(picture, layer)
        edges += [(c, DAMAGE[name][1]) for c in cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]]
    array = np.array(picture.convert("RGB"))
    for contour, color in edges:
        cv2.drawContours(array, [contour], -1, color, 2)
    picture = Image.fromarray(array)

    # 2) 부품 상자: 손상이 연결된 부품은 굵게
    draw = ImageDraw.Draw(picture)
    found = {}
    for r in rows:
        if r["part_index"] is not None:
            found.setdefault(r["part_index"], []).append(r)
    used, small_font = [], font(16)
    for i in sorted(range(len(parts)), key=lambda k: k not in found):
        part = parts[i]
        x1, y1, x2, y2 = [v * scale for v in part["box"]]
        draw.rectangle([x1, y1, x2, y2], outline=(0, 230, 0), width=5 if i in found else 2)
        text = part["part"]
        if i in found:
            text += "  " + ", ".join(f"{DAMAGE[r['damage']][0]} {r['ratio_percent']:.1f}%" for r in found[i])
        w, h = draw.textlength(text, small_font) + 10, 25
        x = max(0, min(x1, width - w))
        # 이름표가 서로 겹치지 않는 자리를 찾는다(자리가 없으면 상자만 표시)
        for y in [y1 - h, y1, y2 - h, y2] + [y1 + k * h for k in range(1, 6)]:
            box = (x, y, x + w, y + h)
            if 0 <= y <= height - h and not any(
                    box[0] < u[2] and u[0] < box[2] and box[1] < u[3] and u[1] < box[3] for u in used):
                used.append(box)
                draw.rectangle(box, fill=(0, 110, 60) if i in found else (60, 70, 80))
                draw.text((x + 5, y + 2), text, font=small_font, fill="white")
                break

    # 3) 차종은 오른쪽 맨 위, 이어서 손상과 연결 결과
    lines = [("차종", 22, gray), (f"{car[0][0].replace('_', ' ')}  {car[0][1] * 100:.1f}%", 28, black)]
    lines += [(f"{i}. {n.replace('_', ' ')}  {v * 100:.1f}%", 17, gray) for i, (n, v) in enumerate(car[1:], 2)]
    lines += [("", 12, black), ("부품별 손상 (부품 상자 넓이 기준)", 20, gray)]
    for r in rows:
        name = DAMAGE[r["damage"]][0]
        lines.append((f"{r['part']} - {name} {r['ratio_percent']:.1f}%" if r["part"] else f"부품 미확인 - {name}",
                      22, DAMAGE[r["damage"]][1]))
    if not rows:
        lines.append(("찾은 손상 없음", 22, black))
    if ratios:
        lines += [("", 12, black), ("손상 넓이 (사진 전체 기준)", 20, gray)]
        lines += [(f"■ {DAMAGE[n][0]}  {v:.1f}%", 21, DAMAGE[n][1]) for n, v in ratios.items()]
    lines += [("", 12, black), (f"찾은 부품 {len(parts)}개", 20, gray)]
    names = [p["part"] + f" {p['score'] * 100:.0f}%" for p in parts]
    lines += [("  ".join(names[k:k + 2]), 17, green) for k in range(0, len(names), 2)]
    total = sum(size + 13 for _, size, _ in lines)
    canvas = Image.new("RGB", (width + panel + gap * 3, max(height, total) + gap * 2), (245, 246, 248))
    canvas.paste(picture, (gap, gap))
    draw, y = ImageDraw.Draw(canvas), gap
    for text, size, color in lines:
        # 밝은 노랑은 흰 바탕에서 안 보이므로 글자만 어둡게
        draw.text((width + gap * 2, y), text, font=font(size), fill=(190, 125, 0) if color == DAMAGE["Crushed"][1] else color)
        y += size + 13
    canvas.save(path, format="PNG")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True, help="사진 파일 또는 폴더")
    parser.add_argument("-o", "--out", default="output/results")
    parser.add_argument("--vehicle-cnn", default=r"C:\Portfolio\Vehicle_CNN")
    parser.add_argument("--damage", default=os.path.join(MODELS, "weights", "unet_damage_best.pth"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--show", action="store_true", help="결과 이미지를 바로 열기")
    args = parser.parse_args()
    files = sorted(glob.glob(os.path.join(args.input, "*.jpg"))) if os.path.isdir(args.input) else [args.input]
    files = files[: args.limit] if args.limit else files
    os.makedirs(args.out, exist_ok=True)

    weights = os.path.join(args.vehicle_cnn, "weights")
    classify = CarClassifier(os.path.join(weights, "resnet50_car_classifier_best.pth"))
    detect = PartDetector(args.vehicle_cnn, os.path.join(weights, "yolox_vehicle_best.pth"))
    segment = DamageSegmenter(args.damage)
    models = (classify, detect, segment)

    with ThreadPoolExecutor(max_workers=3) as pool:
        warm = ImageOps.exif_transpose(Image.open(files[0])).convert("RGB")
        for model in models:
            model(warm)
        list(pool.map(lambda m: m(warm), models))
        serial_ms, parallel_ms = [], []
        for path in files:
            image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            start = time.perf_counter()
            for model in models:
                model(image)
            serial_ms.append(1000 * (time.perf_counter() - start))
            start = time.perf_counter()
            jobs = [pool.submit(model, image) for model in models]  # 세 모델 동시 실행
            car, parts, masks = [job.result() for job in jobs]
            parallel_ms.append(1000 * (time.perf_counter() - start))
            rows, ratios = combine(image, parts, masks)
            stem = os.path.join(args.out, os.path.splitext(os.path.basename(path))[0])
            render(image, car, parts, masks, rows, ratios, stem + ".png")
            with open(stem + ".json", "w", encoding="utf-8") as f:
                json.dump({"image": os.path.basename(path), "car_top3": car, "parts": parts,
                           "damage_percent_of_image": ratios, "report": rows}, f, ensure_ascii=False, indent=1)
            if args.show:
                os.startfile(os.path.abspath(stem + ".png"))
    print(f"사진 {len(files)}장, 손상 모델 {segment.info}")
    print(f"순차 {np.median(serial_ms):.1f}ms / 병렬 {np.median(parallel_ms):.1f}ms (중앙값)")


if __name__ == "__main__":
    main()
