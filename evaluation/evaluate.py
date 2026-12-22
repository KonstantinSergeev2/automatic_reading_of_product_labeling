"""Проверка интерфейса на обезличенных фотографиях."""

import json
import sys
import time
from statistics import median
from pathlib import Path
from zipfile import ZipFile

from streamlit.testing.v1 import AppTest

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent))
titles = ["Производитель", "Плавка", "Партия", "Лист"]


def read_field(test, title):
    prefix = f"**{title}:**"
    for item in test.markdown:
        if item.value.startswith(prefix):
            value = item.value.removeprefix(prefix).strip()
            return "" if value in ("Не найдено", "Формат не определён", "Не подтверждён") else value
    return ""


def main():
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    start = time.perf_counter()
    test = AppTest.from_file(str(folder.parent / "app.py"), default_timeout=120).run()
    if test.exception or test.error:
        raise RuntimeError((test.exception, test.error))
    print("Подготовка, с", round(time.perf_counter() - start, 3))
    correct = reviews = 0
    durations = []
    hits = [0] * len(titles)
    totals = [0] * len(titles)
    with ZipFile(folder / "test.zip") as photos:
        if sorted(photos.namelist()) != sorted(labels):
            raise ValueError("Список снимков отличается от эталонов")
        for name in photos.namelist():
            upload = (name, photos.read(name), "image/jpeg")
            start = time.perf_counter()
            test.file_uploader[0].set_value(upload).run()
            test.file_uploader[0].set_value(upload)
            test.button[0].click().run()
            duration = round(time.perf_counter() - start, 3)
            if test.exception or test.error:
                raise RuntimeError((name, test.exception, test.error))
            answer = [read_field(test, t) for t in titles]
            match = answer == labels[name]
            correct += match
            reviews += bool(test.warning)
            durations.append(duration)
            for i, expected in enumerate(labels[name]):
                if expected:
                    totals[i] += 1
                    hits[i] += answer[i] == expected
            status = "Совпало" if match else "Расхождение"
            print(name, status, *answer, duration)
    for title, hit, total in zip(titles, hits, totals):
        print(f"{title}: {hit}/{total}")
    print(f"Ручная проверка: {reviews}/{len(labels)}")
    print(f"Медиана {median(durations):.3f} с, максимум {max(durations):.3f} с")
    print(
        f"Все поля совпали на {correct} из {len(labels)} снимков ({correct / len(labels):.1%})"
    )


if __name__ == "__main__":
    main()
