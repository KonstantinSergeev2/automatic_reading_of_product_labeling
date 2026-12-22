import sys
from pilot_ocr import decode_image, recognize_variants
import os
import time
from pathlib import Path
from statistics import median

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = Path(os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / "paddle_cache")))
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "1"

from paddleocr import PaddleOCR, TextRecognition

EXPECTED = {
    "31860": ("B106317", "19020-1001", None),
    "30806": ("B306000", "19050-1001", None),
    "19908": ("V30595", "37", "1279"),
    "19918": ("Z30672", "23", "1283"),
    "19995": ("V30593", "11", "1282"),
    "31737": ("B206121", "19050-1001", None),
    "30774": ("B105980", "19080-2000", None),
    "18986": ("B303529", "19240-1002", None),
    "18987": ("B303529", "19210-1001", None),
    "18992": ("B303529", "19210-2000", None),
    "19153": ("B302549", "19040-2000", None),
}
FIELDS = ("heat", "sheet", "batch")

def read_photo(number):
    photo, = (HERE / "photos" / "11").glob(f"*№{number} *.jpg")
    image = decode_image(photo.read_bytes())
    if image is None:
        raise ValueError(f"Не удалось прочитать фото {number}")
    return image


def recognize(ocr, image):
    attempts = recognize_variants(ocr, image)
    if not attempts:
        return None, None, None

    best_score = max(a["fields"]["completeness"] for a in attempts)
    best = [
        a["fields"] for a in attempts
        if a["fields"]["completeness"] == best_score
    ]
    result = []
    for field in FIELDS:
        values = {attempt[field] for attempt in best}
        result.append(next(iter(values)) if len(values) == 1 else "неоднозначно")
    return tuple(result)


def check_lines(model_dir):
    """Полное совпадение текста вырезки, включая пробелы и дефисы."""
    model = TextRecognition(
        model_name="cyrillic_PP-OCRv5_mobile_rec", model_dir=str(model_dir), device="gpu:0"
    )
    folder = HERE / "rec_pilot"
    lines = (folder / "rec_gt_train.txt").read_text(encoding="utf-8-sig").splitlines()
    correct = 0
    for row in lines:
        filename, expected = row.split("\t")
        result = model.predict(str(folder / filename))[0]
        correct += result["rec_text"] == expected
    print(f"Совпало учебных строк: {correct}/{len(lines)}")


def run(model_dir):
    ocr = PaddleOCR(
        text_detection_model_name="PP-OCRv5_server_det",
        text_recognition_model_name="cyrillic_PP-OCRv5_mobile_rec",
        text_recognition_model_dir=str(model_dir),
        device="gpu:0",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    warmup = np.full((720, 1280, 3), 255, dtype=np.uint8)
    cv2.putText(warmup, "OCR 0123456789", (180, 350),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4, cv2.LINE_AA)
    ocr.predict(warmup)

    results = {}
    times = []
    for number in EXPECTED:
        started = time.perf_counter()
        results[number] = recognize(ocr, read_photo(number))
        times.append(time.perf_counter() - started)
    return results, times


def summarize(name, results, times):
    exact = sum(results[n] == gold for n, gold in EXPECTED.items())
    counts = []
    for j in range(len(FIELDS)):
        required = [n for n, gold in EXPECTED.items() if gold[j] is not None]
        correct = sum(results[n][j] == EXPECTED[n][j] for n in required)
        counts.append(f"{correct}/{len(required)}")

    print(f"\n{name}: все поля {exact}/{len(EXPECTED)}")
    print(f"Плавка {counts[0]}, лист {counts[1]}, партия {counts[2]}")
    print(f"Время, медиана {median(times):.2f} с, максимум {max(times):.2f} с")


base_dir = CACHE / "official_models/cyrillic_PP-OCRv5_mobile_rec"
tuned_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "infer"
for directory in (base_dir, tuned_dir):
    if not (directory / "inference.yml").is_file():
        raise FileNotFoundError(directory / "inference.yml")

print("Исходная модель")
check_lines(base_dir)
print("Дообученная модель")
check_lines(tuned_dir)
base, base_times = run(base_dir)
tuned, tuned_times = run(tuned_dir)

for number, gold in EXPECTED.items():
    print(f"{number} | эталон {gold} | исходная {base[number]} | дообученная {tuned[number]}")

summarize("Исходная", base, base_times)
summarize("Дообученная", tuned, tuned_times)