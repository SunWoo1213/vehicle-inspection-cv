"""AI Hub 「차량 파손 이미지」 zip에서 필요한 장수만 꺼내 학습용으로 변환한다.

- 압축을 전부 풀지 않고 zip에서 바로 읽는다.
- 마스크는 PNG 한 장에 손상 4종을 비트로 저장한다(겹친 손상도 보존).
- 파일명 끝 번호(같은 차·사고로 추정)가 학습/검증/시연에 섞이지 않게 나눈다.
"""
import argparse
import io
import json
import os
import random
import zipfile
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

CLASSES = ["Scratched", "Separated", "Crushed", "Breakage"]


def case_id(stem):
    return stem.rsplit("_", 1)[-1]


def open_split(root, folder, prefix):
    base = os.path.join(root, "01.데이터", folder)
    images = zipfile.ZipFile(os.path.join(base, "1.원천데이터", f"{prefix}S_damage.zip"))
    labels = zipfile.ZipFile(os.path.join(base, "2.라벨링데이터", f"{prefix}L_damage.zip"))
    image_names = {os.path.basename(n)[:-4]: n for n in images.namelist() if n.endswith(".jpg")}
    label_names = {os.path.basename(n)[:-5]: n for n in labels.namelist() if n.endswith(".json")}
    stems = sorted(image_names.keys() & label_names.keys())
    return images, labels, image_names, label_names, stems


def read_label(labels, name):
    return json.loads(labels.read(name).decode("utf-8-sig"))


def make_mask(label, size):
    """원본 좌표를 size x size로 바꿔 손상 종류별 비트 마스크를 만든다."""
    width, height = label["images"]["width"], label["images"]["height"]
    mask = np.zeros((size, size), np.uint8)
    for bit, name in enumerate(CLASSES):
        layer = Image.new("1", (size, size))
        draw = ImageDraw.Draw(layer)
        for ann in label["annotations"]:
            if ann.get("damage") != name:
                continue
            for polygon in ann["segmentation"]:
                points = [(x * size / width, y * size / height) for x, y in polygon[0]]
                if len(points) >= 3:
                    draw.polygon(points, fill=1)
                for hole in polygon[1:]:
                    hole = [(x * size / width, y * size / height) for x, y in hole]
                    if len(hole) >= 3:
                        draw.polygon(hole, fill=0)
        mask |= np.array(layer, np.uint8) << bit
    return mask


def export(split, stems, source, out, size):
    images, labels, image_names, label_names, _ = source
    for sub in ("images", "masks"):
        os.makedirs(os.path.join(out, split, sub), exist_ok=True)
    skipped = 0
    for i, stem in enumerate(stems):
        label = read_label(labels, label_names[stem])
        raw = images.read(image_names[stem])
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        if image.size != (label["images"]["width"], label["images"]["height"]):
            skipped += 1  # 정답 좌표와 사진 크기가 다르면 제외
            continue
        if split == "demo":
            with open(os.path.join(out, split, "images", stem + ".jpg"), "wb") as f:
                f.write(raw)  # 시연용은 원본 크기 그대로
        else:
            image.resize((size, size), Image.BILINEAR).save(
                os.path.join(out, split, "images", stem + ".jpg"), quality=92)
        Image.fromarray(make_mask(label, size)).save(os.path.join(out, split, "masks", stem + ".png"))
        if (i + 1) % 1000 == 0:
            print(f"{split}: {i + 1}/{len(stems)}", flush=True)
    print(f"{split}: 완료 {len(stems) - skipped}장, 크기 불일치로 제외 {skipped}장", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="'160. 차량파손 이미지 데이터' 폴더")
    parser.add_argument("--out", default="data/damage")
    parser.add_argument("--train", type=int, default=10000)
    parser.add_argument("--val", type=int, default=1500)
    parser.add_argument("--demo", type=int, default=500)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} 폴더가 이미 있습니다. 다른 --out을 지정하세요.")
    rng = random.Random(0)

    train_src = open_split(args.root, "1.Training", "T")
    val_src = open_split(args.root, "2.Validation", "V")
    shared = {case_id(s) for s in train_src[4]} & {case_id(s) for s in val_src[4]}

    # 학습: 긁힘에 쏠리지 않게 손상 종류별로 같은 수를 목표로 고른다.
    candidates = [s for s in train_src[4] if case_id(s) not in shared]
    rng.shuffle(candidates)
    quota = {c: args.train // len(CLASSES) for c in CLASSES}
    train, counts = [], Counter()
    for stem in candidates:
        kinds = {a.get("damage") for a in read_label(train_src[1], train_src[3][stem])["annotations"]}
        need = [c for c in CLASSES if c in kinds and quota[c] > 0]
        if not need:
            continue
        quota[min(need, key=lambda c: (c == "Scratched", -quota[c]))] -= 1
        train.append(stem)
        counts.update(kinds)
        if not any(quota.values()):
            break
    print("학습 사진 수", len(train), "손상별 포함 사진 수", dict(counts), flush=True)

    # 검증과 시연: 검증용 zip에서 무작위. 같은 번호는 한쪽에만 넣는다.
    by_case = {}
    for stem in val_src[4]:
        if case_id(stem) not in shared:
            by_case.setdefault(case_id(stem), []).append(stem)
    cases = sorted(by_case)
    rng.shuffle(cases)
    val, demo = [], []
    for case in cases:
        if len(val) < args.val:
            val += by_case[case]
        elif len(demo) < args.demo:
            demo += by_case[case]
        else:
            break

    export("train", train, train_src, args.out, args.size)
    export("val", val[: args.val], val_src, args.out, args.size)
    export("demo", demo[: args.demo], val_src, args.out, args.size)


if __name__ == "__main__":
    main()
