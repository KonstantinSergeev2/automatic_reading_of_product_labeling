"""Сводка разделения. С параметром --save создаёт три списка исходных имён."""
import sys
import json
import random
import re
from collections import defaultdict
from pathlib import Path


def heat(name):
    value = re.search(r"Плавка №\s*\d{4}-([BВVZ]\d+)", name)
    if not value:
        raise ValueError(f"В названии отсутствует плавка: {name}")
    return value[1].replace("В", "B")


def split(dataset):
    # Ранее использованные плавки закреплены за разработкой и валидацией.
    fixed = json.loads((Path(__file__).parent / "groups.json").read_text(encoding="utf-8"))
    dev, val = set(fixed["train"]), set(fixed["validation"])
    if dev & val:
        raise ValueError("Одна плавка попала в две части")
    groups = defaultdict(list)
    for photo in sorted(dataset.glob("*.jpg")):
        groups[heat(photo.name)].append(photo.name)
    if len(groups) != 256 or not (dev | val) <= groups.keys():
        raise ValueError("Проверьте состав исходной папки dataset")

    rng = random.Random(2027)
    keys = sorted(groups)
    rng.shuffle(keys)  # В исходном опыте так назначались анонимные номера групп.
    for name, part in [("train", dev), ("validation", val), ("test", groups.keys() - dev - val)]:
        photos = sorted(file for key in part for file in groups[key])
        rng.shuffle(photos)
        print(name, len(part), "плавок,", len(photos), "фотографий")
        yield name, photos


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for name, photos in split(here.parent / "dataset"):
        if "--save" not in sys.argv:
            continue
        rows = [f"{name}_{i:04d}.jpg\t{file}" for i, file in enumerate(photos, 1)]
        (here / f"{name}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8-sig")

