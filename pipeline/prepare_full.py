"""손상 사진 전체를 학습용으로 변환한다. 여러 프로세스로 처리하고, 멈춰도 이어서 할 수 있다.

검증·시연 사진은 prepare_damage.py와 같은 것을 쓰므로 여기서는 학습 사진만 만든다.
"""
import argparse
import io
import os
from collections import Counter
from multiprocessing import Pool

from PIL import Image

from prepare_damage import case_id, make_mask, open_split, read_label

_source = None


def init_worker(root):
    global _source
    _source = open_split(root, "1.Training", "T")


def convert(job):
    """사진 한 장 변환. 마스크를 마지막에 완성하므로, 마스크가 있으면 끝난 사진이다."""
    stem, out, size = job
    images, labels, image_names, label_names, _ = _source
    image_path = os.path.join(out, "images", stem + ".jpg")
    mask_path = os.path.join(out, "masks", stem + ".png")
    if os.path.exists(mask_path):
        return "ok"
    try:
        label = read_label(labels, label_names[stem])
        image = Image.open(io.BytesIO(images.read(image_names[stem]))).convert("RGB")
        if image.size != (label["images"]["width"], label["images"]["height"]):
            return "size"
        mask = make_mask(label, size)
        image = image.resize((size, size), Image.BILINEAR)
    except Exception as error:
        return f"error {stem}: {error!r}"
    # 저장 오류(디스크 부족 등)는 숨기지 않고 멈추게 둔다.
    image.save(image_path, quality=92)
    Image.fromarray(mask).save(mask_path + ".tmp", format="PNG")
    os.replace(mask_path + ".tmp", mask_path)
    return "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default="data/damage_full/train")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    for sub in ("images", "masks"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    stems = open_split(args.root, "1.Training", "T")[4]
    val_stems = open_split(args.root, "2.Validation", "V")[4]
    val_cases = {case_id(s) for s in val_stems}
    stems = [s for s in stems if case_id(s) not in val_cases]  # 검증용과 겹치는 번호 제외
    if args.limit:
        stems = stems[: args.limit]
    jobs = [(s, args.out, args.size) for s in stems]
    print(f"대상 {len(jobs)}장", flush=True)
    result = Counter()
    with Pool(args.workers, init_worker, (args.root,)) as pool:
        for i, state in enumerate(pool.imap_unordered(convert, jobs, chunksize=64), 1):
            result["error" if state.startswith("error") else state] += 1
            if state.startswith("error"):
                print(state, flush=True)
            if i % 20000 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print(f"완료 {dict(result)}", flush=True)


if __name__ == "__main__":
    main()
