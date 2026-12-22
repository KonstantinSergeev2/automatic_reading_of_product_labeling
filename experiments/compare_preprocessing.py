import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = OUTPUT_DIR / "preprocessing_compare.csv"

# Фотографии из нашей рабочей выборки.
PHOTO_NUMBERS = (
    "30806",
    "30774",
    "31737",
    "19153",
    "19908",
    "19918",
)

# Задаём путь к скачанным моделям до импорта PaddleOCR.
os.environ["PADDLE_PDX_CACHE_HOME"] = str(PROJECT_DIR / "paddle_cache")

from paddleocr import PaddleOCR


def find_photo(number):
    """Ищем ровно один файл по номеру фотографии."""
    matches = list(DATASET_DIR.glob(f"Труба №{number} *"))

    if len(matches) != 1:
        raise ValueError(
            f"Для номера {number} найдено файлов: {len(matches)}"
        )

    return matches[0]


def load_image(path):
    """Открываем изображение, даже если путь содержит кириллицу."""
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Не удалось открыть изображение")

    return image


def hide_camera_label(image):
    """Закрываем область плашки в верхнем левом углу."""
    prepared = image.copy()
    height, width = prepared.shape[:2]

    label_width = max(1, round(width * 120 / 1280))
    label_height = max(1, round(height * 45 / 720))

    prepared[:label_height, :label_width] = 0
    return prepared


def increase_contrast(image):
    """Повышаем локальный контраст яркости с помощью CLAHE."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )
    lightness = clahe.apply(lightness)

    enhanced = cv2.merge((lightness, channel_a, channel_b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def make_variants(image):
    """Создаём варианты в памяти, не изменяя исходный файл."""
    original = hide_camera_label(image)

    # Для поворота на 180° дополнительно закрываем верхний левый
    # угол после поворота: там может оказаться плашка камеры.
    rotate_180 = cv2.rotate(original, cv2.ROTATE_180)
    rotate_180 = hide_camera_label(rotate_180)

    return (
        ("original", original),
        ("contrast", increase_contrast(original)),
        ("rotate_180", rotate_180),
        ("rotate_180_contrast", increase_contrast(rotate_180)),
        ("rotate_90_cw", cv2.rotate(original, cv2.ROTATE_90_CLOCKWISE)),
        ("rotate_90_ccw", cv2.rotate(original, cv2.ROTATE_90_COUNTERCLOCKWISE)),
    )


def main():
    paths = [find_photo(number) for number in PHOTO_NUMBERS]

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Результат уже существует и не будет перезаписан: {OUTPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
            "фото",
            "файл",
            "вариант",
            "текст_json",
            "уверенности_json",
            "секунды_ocr",
            "ошибка",
        ])
        file.flush()

        for number, path in zip(PHOTO_NUMBERS, paths):
            try:
                image = load_image(path)
            except Exception as error:
                writer.writerow([
                    number,
                    path.name,
                    "load",
                    "[]",
                    "[]",
                    "",
                    str(error),
                ])
                file.flush()
                print(f"Фото {number} | ошибка загрузки: {error}", flush=True)
                continue

            for variant_name, prepared in make_variants(image):
                started = time.perf_counter()

                try:
                    results = ocr.predict(prepared)
                    elapsed = time.perf_counter() - started

                    if results:
                        texts = list(results[0]["rec_texts"])
                        scores = [
                            float(score)
                            for score in results[0]["rec_scores"]
                        ]
                    else:
                        texts = []
                        scores = []

                    writer.writerow([
                        number,
                        path.name,
                        variant_name,
                        json.dumps(texts, ensure_ascii=False),
                        json.dumps(scores),
                        round(elapsed, 3),
                        "",
                    ])

                    print(
                        f"Фото {number} | {variant_name} | "
                        f"{elapsed:.2f} сек.",
                        flush=True,
                    )
                    print(f"Текст: {texts}", flush=True)

                except Exception as error:
                    elapsed = time.perf_counter() - started

                    writer.writerow([
                        number,
                        path.name,
                        variant_name,
                        "[]",
                        "[]",
                        round(elapsed, 3),
                        str(error),
                    ])

                    print(
                        f"Фото {number} | {variant_name} | ошибка: {error}",
                        flush=True,
                    )

                file.flush()

    print(f"Готово. Результат: {OUTPUT_FILE}", flush=True)


if __name__ == "__main__":
    main()