"""Read the Kermany chest X-rays, drop exact copies, split BY PATIENT, save 224x224 arrays.

    python ml/prepare.py path/to/chest_xray

The dataset's own train/test folders share patient numbers, which inflates scores.
Here every image of one patient lands in exactly one of train / val / test.
"""
import hashlib, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

SIZE = 224


def patient(path):
    """person12_virus_3.jpeg -> person12;  NORMAL2-IM-0117-0001.jpeg -> normal0117"""
    m = re.match(r"person(\d+)_", path.name)
    if m:
        return f"person{m[1]}"
    return "normal" + re.search(r"IM-(\d+)", path.name)[1]


def load(path):
    img = Image.open(path).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    return hashlib.md5(path.read_bytes()).hexdigest(), np.asarray(img, np.uint8)


def split(patients, seed=42):
    """patient id -> 'train' | 'val' | 'test' (70 / 15 / 15, same class mix in each)."""
    ids = sorted(set(patients))
    kind = [i.startswith("person") for i in ids]
    train, rest = train_test_split(ids, test_size=0.30, random_state=seed, stratify=kind)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed,
                                 stratify=[i.startswith("person") for i in rest])
    return {**dict.fromkeys(train, "train"), **dict.fromkeys(val, "val"), **dict.fromkeys(test, "test")}


def main(root):
    files = sorted(Path(root).rglob("*.jpeg"))
    assert files, f"no .jpeg files under {root}"
    seen, keep, images = set(), [], []
    with ProcessPoolExecutor() as pool:
        for path, (digest, img) in zip(files, pool.map(load, files, chunksize=32)):
            if digest not in seen:
                seen.add(digest); keep.append(path); images.append(img)
    people = [patient(p) for p in keep]
    where = split(people)
    part = np.array([where[p] for p in people])
    label = np.array([p.parent.name == "PNEUMONIA" for p in keep], np.uint8)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not {p for p, w in zip(people, part) if w == a} & {p for p, w in zip(people, part) if w == b}
    np.savez("data.npz", x=np.stack(images), y=label, part=part, name=[str(p.relative_to(root)) for p in keep])
    print(f"{len(files)} files, {len(files) - len(keep)} exact copies dropped, {len(set(people))} patients")
    for w in ("train", "val", "test"):
        print(f"{w:5} {(part == w).sum():5} images  {label[part == w].sum():5} pneumonia")


if __name__ == "__main__":
    main(sys.argv[1])
