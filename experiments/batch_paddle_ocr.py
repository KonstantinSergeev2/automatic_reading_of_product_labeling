import csv
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = OUTPUT_DIR / "paddle_raw_2000_seed2026.csv"

SAMPLE_SIZE = 2000
SEED = 2026

# Путь к моделям задаётся до импорта PaddleOCR.
os.environ["PADDLE_PDX_CACHE_HOME"] = str(PROJECT_DIR / "paddle_cache")

from paddleocr import PaddleOCR


def load_image(path):
    """Читаем изображение по пути с кириллицей."""
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Не удалось открыть изображение")

    return image


def hide_camera_label(image):
    """Закрываем плашку в верхнем левом углу."""
    prepared = image.copy()
    height, width = prepared.shape[:2]

    label_width = max(1, round(width * 120 / 1280))
    label_height = max(1, round(height * 45 / 720))

    prepared[:label_height, :label_width] = 0
    return prepared


def main():
    paths = sorted(DATASET_DIR.glob("*.jpg"))

    if len(paths) < SAMPLE_SIZE:
        raise ValueError(
            f"Найдено файлов: {len(paths)}. "
            f"Для выборки требуется: {SAMPLE_SIZE}"
        )

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Файл результата уже существует: {OUTPUT_FILE}. "
            "Он не будет перезаписан."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected = random.Random(SEED).sample(paths, SAMPLE_SIZE)

    print("Загрузка PaddleOCR", flush=True)

    ocr = PaddleOCR(
        lang="ru",
        ocr_version="PP-OCRv5",
        device="gpu:0",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    with OUTPUT_FILE.open(
        "x",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.writer(file, delimiter=";")

        writer.writerow([
            "файл",
            "текст_json",
            "уверенности_json",
            "секунды",
            "ошибка",
        ])
        file.flush()

        for number, path in enumerate(selected, start=1):
            started = time.perf_counter()

            try:
                image = load_image(path)
                prepared = hide_camera_label(image)
                results = ocr.predict(prepared)

                if results:
                    texts = list(results[0]["rec_texts"])
                    scores = [
                        float(score)
                        for score in results[0]["rec_scores"]
                    ]
                else:
                    texts = []
                    scores = []

                elapsed = time.perf_counter() - started

                writer.writerow([
                    path.name,
                    json.dumps(texts, ensure_ascii=False),
                    json.dumps(scores),
                    round(elapsed, 3),
                    "",
                ])

                print(
                    f"{number}/{SAMPLE_SIZE} | {elapsed:.2f} сек.",
                    flush=True,
                )

            except Exception as error:
                elapsed = time.perf_counter() - started

                writer.writerow([
                    path.name,
                    "[]",
                    "[]",
                    round(elapsed, 3),
                    str(error),
                ])

                print(
                    f"{number}/{SAMPLE_SIZE} | ошибка: {error}",
                    flush=True,
                )

            file.flush()

    print(f"Готово. Результат: {OUTPUT_FILE}", flush=True)


if __name__ == "__main__":
    main()