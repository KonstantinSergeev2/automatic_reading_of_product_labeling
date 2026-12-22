"""Функции старой версии, с которой сравнивали две модели на 11 фото."""
import re
import cv2
import numpy as np

def decode_image(file_bytes):
    """Преобразуем загруженные байты в изображение OpenCV."""
    data = np.frombuffer(file_bytes, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def hide_camera_label(image):
    """Закрываем плашку в верхнем левом углу изображения."""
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


def enhance_dot_print(image):
    """Увеличиваем и соединяем элементы точечной маркировки."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enlarged = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(enlarged)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    connected = cv2.morphologyEx(contrast, cv2.MORPH_CLOSE, kernel)
    return cv2.cvtColor(connected, cv2.COLOR_GRAY2BGR)


def make_variants(image):
    """Подготавливаем варианты в памяти, не изменяя исходный файл."""
    original = hide_camera_label(image)

    # После поворота дополнительно закрываем верхний левый угол.
    # Там может оказаться плашка с перевёрнутого снимка.
    rotated_180 = cv2.rotate(original, cv2.ROTATE_180)
    rotated_180 = hide_camera_label(rotated_180)

    # Умеренное увеличение с полями помогает OCR на мелких надписях.
    enlarged = cv2.resize(original, None, fx=1.25, fy=1.25, interpolation=cv2.INTER_CUBIC)
    enlarged = cv2.copyMakeBorder(enlarged, 100, 100, 100, 100, cv2.BORDER_REPLICATE)

    return (
        ("Контраст", "original", increase_contrast(original)),
        ("Исходная ориентация", "original", original),
        (
            "Исходная ориентация с полями",
            "padded100",
            cv2.copyMakeBorder(original, 100, 100, 100, 100, cv2.BORDER_REPLICATE),
        ),
        (
            "Увеличение и контраст с полями",
            "scaled125_padded100",
            increase_contrast(enlarged),
        ),
        ("180 градусов и контраст", "180", increase_contrast(rotated_180)),
        ("180 градусов", "180", rotated_180),
        (
            "90 градусов по часовой",
            "90_cw",
            cv2.rotate(original, cv2.ROTATE_90_CLOCKWISE),
        ),
        (
            "90 градусов по часовой, точечная маркировка",
            "90_cw_2x",
            enhance_dot_print(cv2.rotate(original, cv2.ROTATE_90_CLOCKWISE)),
        ),
        (
            "90 градусов против часовой, точечная маркировка",
            "90_ccw_2x",
            enhance_dot_print(cv2.rotate(original, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        ),
        (
            "90 градусов против часовой",
            "90_ccw",
            cv2.rotate(original, cv2.ROTATE_90_COUNTERCLOCKWISE),
        ),
    )


def find_mmk_fields(texts):
    """Ищем кандидатов плавки и листа формата ММК."""
    heat_candidates = set()
    sheet_candidates = set()

    for text in texts:
        # Кириллическую В приводим к латинской B.
        normalized = text.upper().replace("В", "B")

        for match in re.finditer(
            r"(?<![A-ZА-Я0-9])B\d{6}(?!\d)",
            normalized,
        ):
            heat_candidates.add(match.group())

        # OCR иногда объединяет год, плавку и трёхзначную партию.
        # Например, 2023-B306000100 -> плавка B306000.
        for match in re.finditer(
            r"(?<!\d)20\d{2}[- ]B(\d{6})\d{3}(?!\d)",
            normalized,
        ):
            heat_candidates.add("B" + match.group(1))

        for match in re.finditer(
            r"(?<!\d)\d{5}-\d{4}(?!\d)",
            normalized,
        ):
            sheet_candidates.add(match.group())

    heat = next(iter(heat_candidates)) if len(heat_candidates) == 1 else None
    sheet = next(iter(sheet_candidates)) if len(sheet_candidates) == 1 else None

    return heat, sheet


def find_ural_fields(texts):
    """Ищем кандидатов, сохраняя частичные и неоднозначные результаты."""
    heats = set()
    pairs = set()
    for text in texts:
        normalized = text.upper()
        # OCR иногда объединяет заказ и плавку в одну строку без пробела.
        for match in re.finditer(r"(?<![A-ZА-Я])([ZV]\d{5})(?!\d)", normalized):
            heats.add(match.group(1))
            tail = normalized[match.end():]
            pair = re.match(r"\s+(\d{3,5})\s*[- ]\s*(\d{1,2})(?!\d)", tail)
            if pair:
                pairs.add((pair.group(1), pair.group(2)))
    heat = next(iter(heats)) if len(heats) == 1 else None
    batch, sheet = next(iter(pairs)) if heat and len(pairs) == 1 else (None, None)
    return heat, batch, sheet


def extract_candidates(texts):
    """Получаем кандидатов и оценку полноты результата."""
    mmk_heat, mmk_sheet = find_mmk_fields(texts)
    ural_heat, ural_batch, ural_sheet = find_ural_fields(texts)

    ural_complete = all(
        value is not None
        for value in (ural_heat, ural_batch, ural_sheet)
    )
    mmk_complete = all(
        value is not None
        for value in (mmk_heat, mmk_sheet)
    )

    # При совпадении двух полных форматов не выбираем производителя.
    if ural_heat and (mmk_heat or mmk_sheet):
        return {
            "format": "Неоднозначный формат",
            "heat": None,
            "batch": None,
            "sheet": None,
            "completeness": 0,
        }

    if ural_heat:
        return {
            "format": "Возможная Уральская Сталь",
            "heat": ural_heat,
            "batch": ural_batch,
            "sheet": ural_sheet,
            "completeness": sum(value is not None for value in (ural_heat, ural_batch, ural_sheet)) / 3,
        }

    if mmk_heat or mmk_sheet:
        completeness = sum(
            value is not None
            for value in (mmk_heat, mmk_sheet)
        ) / 2

        return {
            "format": "Возможный формат ММК",
            "heat": mmk_heat,
            "batch": None,
            "sheet": mmk_sheet,
            "completeness": completeness,
        }

    return {
        "format": "Формат не определён",
        "heat": None,
        "batch": None,
        "sheet": None,
        "completeness": 0,
    }


def restore_polygons(polygons, rotation, original_shape):
    """Переносим рамки с повёрнутого изображения на исходное."""
    height, width = original_shape[:2]
    restored = []
    scale = 2.0 if rotation.endswith("_2x") else 1.0
    base_rotation = rotation.removesuffix("_2x")

    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.float64).copy() / scale
        x = points[:, 0].copy()
        y = points[:, 1].copy()

        if base_rotation == "scaled125_padded100":
            points[:, 0] = (x - 100) / 1.25
            points[:, 1] = (y - 100) / 1.25

        elif base_rotation == "padded100":
            points[:, 0] = x - 100
            points[:, 1] = y - 100

        elif base_rotation == "180":
            points[:, 0] = width - 1 - x
            points[:, 1] = height - 1 - y

        elif base_rotation == "90_cw":
            points[:, 0] = y
            points[:, 1] = height - 1 - x

        elif base_rotation == "90_ccw":
            points[:, 0] = width - 1 - y
            points[:, 1] = x

        points[:, 0] = np.clip(np.rint(points[:, 0]), 0, width - 1)
        points[:, 1] = np.clip(np.rint(points[:, 1]), 0, height - 1)
        restored.append(points.astype(np.int32))

    return restored


def recognize_variants(ocr, image):
    """Запускаем OCR на каждом варианте изображения."""
    attempts = []

    for name, rotation, prepared in make_variants(image):
        results = ocr.predict(prepared)

        if not results:
            continue

        result = results[0]
        texts = list(result["rec_texts"])
        scores = [float(score) for score in result["rec_scores"]]
        polygons = result["rec_polys"]
        fields = extract_candidates(texts)

        attempts.append({
            "name": name,
            "rotation": rotation,
            "texts": texts,
            "scores": scores,
            "polygons": polygons,
            "fields": fields,
        })

    return attempts
