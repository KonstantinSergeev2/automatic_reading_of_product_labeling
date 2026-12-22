import os
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from marking import deskew, dotted_fields

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / "paddle_cache"))
os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "1"
MMK = "ММК"
URAL = "Уральская Сталь"
SEVER = "Северсталь"
PRIMARY = "cyrillic_PP-OCRv5_mobile_rec"
SECONDARY = "eslav_PP-OCRv5_mobile_rec"


@st.cache_resource
def load_ocr(model):
    from paddleocr import PaddleOCR
    import paddle

    device = (
        "gpu:0"
        if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count()
        else "cpu"
    )
    reader = PaddleOCR(
        text_detection_model_name="PP-OCRv5_server_det",
        text_recognition_model_name=model,
        device=device,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    blank = np.full((720, 1280, 3), 255, np.uint8)
    cv2.putText(blank, "OCR 0123456789", (160, 320), 0, 2, (0, 0, 0), 4)
    reader.predict(blank)
    return reader


def parse(texts):
    """Ключ результата содержит производителя, плавку, партию и лист."""
    normalized = [
        t.upper().replace("В", "B").replace("\u2013", "-").strip() for t in texts
    ]
    heat = sheet = ural_heat = None
    for line in normalized:
        # После года и разделителя OCR иногда путает B с 8 или 2.
        m = re.search(r"(?<!\d)20\d{2}[- ]+[B82](\d{6})(?:[ ,]*\d{3})?(?!\d)", line)
        if not m:
            m = re.search(r"(?<![A-Z0-9])B(\d{6})(?!\d)", line)
        if m:
            heat = "B" + m[1]
        m = re.fullmatch(r"[. ]*(\d{5})[- ]+(\d{4})[. ]*", line)
        if m:
            sheet = m[1] + "-" + m[2]
        match = re.search(r"([VZ]\d{5})(?!\d)", line)
        if match:
            ural_heat = match[1]
        m = re.search(r"([VZ]\d{5})[ -]+(\d{4})[ #*.-]+(\d{1,2})(?!\d)", line)
        if m:
            return URAL, *m.groups()
        # На точечной печати Z может выглядеть как 7. Проверяем всю структуру.
        m = re.fullmatch(r"\d{10} *\d *7(\d{5}) +(\d{4}) +(\d{1,2})", line)
        if m and any(re.search(r"[KК]\d{2}", s) for s in normalized):
            return URAL, "Z" + m[1], m[2], m[3]
    if any("СЕBЕРСТАЛЬ" in t or "SEVERSTAL" in t for t in normalized):
        numbers = [t for t in normalized if re.fullmatch(r"\d{6}", t)]
        sheets = [t for t in normalized if re.fullmatch(r"\d{4}[- ]\d{1,2}", t)]
        if not sheets:
            sheets = [
                a + "-" + b
                for a, b in zip(normalized, normalized[1:])
                if re.fullmatch(r"\d{4}", a) and re.fullmatch(r"\d{1,2}", b)
            ]
        return (
            SEVER,
            numbers[0] if len(numbers) == 1 else None,
            None,
            sheets[0].replace(" ", "-") if len(sheets) == 1 else None,
        )
    if ural_heat and not heat:
        return URAL, ural_heat, None, None
    if heat or sheet:
        return MMK, heat, None, sheet
    return None, None, None, None


def prepare(image):
    scale = 1280 / max(image.shape[:2])
    base = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    # Маскируем плашку камеры также при загрузке перевёрнутого кадра.
    for region in (gray[:60, :140], gray[-60:, -140:]):
        region[:] = np.median(region)
    aligned = deskew(gray)
    views = []
    if aligned is not None:
        crop, matrix = aligned
        views.append(("Выравнивание", crop, matrix))
    views.append(("Весь кадр", gray, np.eye(2, 3)))
    return views, scale, base


def orientations(view):
    name, gray, matrix = view
    yield name, gray, matrix
    flipped = -matrix.copy()
    flipped[:, 2] += [gray.shape[1] - 1, gray.shape[0] - 1]
    yield (
        ("Поворот 270°" if name == "Поворот 90°" else name + " 180°"),
        cv2.flip(gray, -1),
        flipped,
    )


def read_dots(view):
    candidates = []
    for name, crop, matrix in orientations(view):
        hit = dotted_fields(crop)
        if hit:
            score, text, strengths, boxes = hit
            fields = parse([f"{text[:6]} {text[6:10]} {text[10:]}"])
            if fields[0] == URAL:
                candidates.append(
                    dict(
                        fields=fields,
                        score=score,
                        matrix=matrix,
                        name=name + ", точечный шрифт",
                        view=crop,
                        confidence=[
                            score,
                            np.mean(strengths[:6]),
                            np.mean(strengths[6:10]),
                            np.mean(strengths[10:]),
                        ],
                        boxes=boxes,
                        review=score < 0.63 or min(strengths) < 0.44,
                    )
                )
    if candidates:
        return max(candidates, key=lambda item: item["score"])


def variants(name, gray, matrix):
    yield "", gray, matrix
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    else:
        yield " с контрастом", cv2.createCLAHE(2, (12, 5)).apply(gray), matrix
    if name.startswith("Поворот"):
        large = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        yield " со сглаживанием", cv2.GaussianBlur(large, (9, 9), 2), matrix * 2
        enhanced = cv2.createCLAHE(2, (8, 8)).apply(large)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        yield (
            " с соединением точек",
            cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel),
            matrix * 2,
        )
    if name.startswith("Выравнивание"):
        enhanced = cv2.createCLAHE(3, (10, 5)).apply(gray)
        yield " с увеличением", cv2.resize(enhanced, None, fx=1.5, fy=1.5), matrix * 1.5
        ink = cv2.subtract(gray, cv2.GaussianBlur(gray, (29, 29), 6))
        ink = cv2.convertScaleAbs(ink, alpha=220 / max(8, np.percentile(ink, 99.8)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
        yield " с соединением штрихов", closed, matrix
        yield " с инверсией", 255 - closed, matrix
        yield " со сглаживанием", cv2.GaussianBlur(ink, (7, 7), 1.5), matrix


def read_paddle(reader, views):
    attempts = []
    for view in views:
        for name, gray, matrix in orientations(view):
            for suffix, variant, transform in variants(name, gray, matrix):
                image = (
                    variant
                    if variant.ndim == 3
                    else cv2.cvtColor(variant, cv2.COLOR_GRAY2BGR)
                )
                res = reader.predict(image)[0]
                texts = list(res["rec_texts"])
                fields = parse(texts)
                scores = [
                    float(s)
                    for t, s in zip(texts, res["rec_scores"])
                    if sum(ch.isdigit() for ch in t) >= 4
                ]
                attempts.append(
                    dict(
                        fields=fields,
                        name=name + suffix,
                        matrix=transform,
                        texts=texts,
                        line_scores=res["rec_scores"],
                        view=variant,
                        boxes=res["rec_polys"],
                        score=float(np.mean(scores)) if scores else 0.0,
                    )
                )
    return attempts


def complete(fields):
    producer, heat, batch, sheet = fields
    return bool(heat and sheet and (producer != URAL or batch))


def choose(attempts):
    """Повторяемость полей и оценка OCR помогают разрешить расхождения."""
    groups = defaultdict(list)
    for attempt in attempts:
        groups[attempt["fields"]].append(attempt)

    def rank(fields):
        votes = groups[fields]
        # У точечной печати несколько почти одинаковых фильтров могут
        # повторять одну ошибку. Берём два сильнейших подтверждения.
        scores = sorted((v["score"] for v in votes), reverse=True)
        if fields[0] == URAL:
            scores = scores[:2]
        typical = fields[0] == MMK and (fields[3] or "").startswith("19")
        return (
            complete(fields),
            sum(bool(f) for f in fields),
            typical,
            # Для точечного шрифта приоритет у чтения после поворота на 90°.
            fields[0] == URAL and any("Поворот" in v["name"] for v in votes),
            sum(scores),
            scores[0],
        )

    full = {key for key in groups if complete(key)}
    winner = max(groups, key=rank)
    best = max(groups[winner], key=lambda item: item["score"]).copy()
    best["review"] = (
        not complete(winner)
        or best["score"] < 0.83
        or len(groups[winner]) < 2
        or len(full) > 1
        or winner[0] in (URAL, SEVER)
    )
    if winner[0] == MMK and not any(
        re.search(r"[BВ]\d{6}", t.upper())
        for item in groups[winner]
        for t in item["texts"]
    ):
        best["review"] = True
    # Для каждого поля учитываем только попытки, где оно нашлось.
    confidence = []
    for i, value in enumerate(winner):
        votes = [a for a in attempts if a["fields"][i]]
        support = sum(a["score"] for a in votes if a["fields"][i] == value)
        confidence.append(support / len(votes) if votes else 0)
    best["confidence"] = confidence
    return best, full


def suggest_fields(attempts, fields):
    """Отдельные подсказки для сверки. Основные поля не меняем."""
    producer, heat, _, sheet = fields
    votes = {1: defaultdict(list), 3: defaultdict(list)}
    for attempt in attempts:
        for text, score in zip(attempt["texts"], attempt["line_scores"]):
            line = text.upper().replace("В", "B").replace("\u2013", "-").strip()
            if producer in (MMK, None):
                # Сохраняем фрагмент после года, даже если OCR исказил букву.
                m = re.fullmatch(r"20\d{2}[- ]+([A-ZА-Я0-9]\d{4,8})(?: +\d{1,3})?", line)
                if not heat and m:
                    votes[1][m[1]].append(float(score))
                compact = re.sub(r"[ .,:]", "", line)
                m = re.fullmatch(r"(19\d{3})-*(\d{4})", compact)
                if not sheet and m:
                    votes[3][m[1] + "-" + m[2]].append(float(score))
                elif not sheet and heat and re.fullmatch(r"\d{2,4}-\d{4}", line):
                    # Неполную строку берём только рядом с той же плавкой.
                    if attempt["fields"][1] == heat:
                        votes[3][line].append(float(score))
            if producer in (URAL, None):
                m = re.search(r"(?<!\d)([VZ7]\d{5})[ -]*(\d{4})[ -]+(\d{1,2})$", line)
                if m and (not heat or heat == m[1]):
                    if not heat:
                        votes[1][m[1]].append(float(score))
                    if not sheet:
                        votes[3][m[3]].append(float(score))

    hints = {}
    for i, options in votes.items():
        if options:
            number = max(options, key=lambda n: (i == 3 and len(n) == 10, sum(options[n])))
            count = sum(len(scores) for scores in options.values())
            hints[i] = number, sum(options[number]) / count
    return hints


def recognize(reader, image):
    views, scale, color = prepare(image)
    aligned = deskew(views[-1][1], dots=True)
    dot = read_dots(("Выравнивание", *aligned)) if aligned is not None else None
    hint = None
    attempts = []
    if dot and not dot["review"]:
        best = dot
    else:
        attempts = read_paddle(reader, views)
        best, full = choose(attempts)
        if not dot and (not full or best["fields"][0] == URAL):
            color[:60, :140] = 0
            color[-60:, -140:] = 0
            rotated = cv2.rotate(color, cv2.ROTATE_90_CLOCKWISE)
            transform = np.array([[0.0, -1.0, color.shape[0] - 1], [1.0, 0.0, 0.0]])
            views.append(("Поворот 90°", rotated, transform))
            attempts.extend(read_paddle(reader, views[-1:]))
            best, full = choose(attempts)
        if dot and (not full or dot["score"] >= 0.60):
            best = dot
        elif len(full) > 1:
            try:
                extra = read_paddle(load_ocr(SECONDARY), views)
                _, other = choose(extra)
                common = full & other
                if len(common) == 1:
                    hint = next(iter(common))
            except Exception as exc:
                st.warning(f"Дополнительная проверка недоступна. {exc}")
    if not complete(best["fields"]):
        best["suggestions"] = suggest_fields(attempts, best["fields"])
    marked = image.copy()
    inverse = cv2.invertAffineTransform(best["matrix"]) / scale
    for box in best["boxes"]:
        points = cv2.transform(np.float32([box]), inverse)[0]
        cv2.polylines(marked, [np.rint(points).astype(np.int32)], True, (0, 210, 0), 2)
    # Для оператора берём цветной оригинал и только геометрию выбранного кадра.
    height, width = best["view"].shape[:2]
    preview = cv2.warpAffine(
        image, inverse, (width, height),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(245, 248, 242),
    )
    if len(best["boxes"]) and best["fields"][0]:
        points = np.float32(best["boxes"]).reshape(-1, 2)
        x, y, w, h = cv2.boundingRect(points)
        pad = max(50, w // 5)
        preview = preview[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    best["view"] = preview
    return best, marked, hint


@st.fragment
def show_photos(original, marked, processed):
    left, right = st.columns(2, gap="medium")
    with left:
        st.subheader("Исходное фото")
        boxes = st.checkbox("Показать рамки", value=True)
        st.image(marked if boxes else original, channels="BGR", width="stretch")
    with right:
        st.subheader("Маркировка крупным планом")
        angle = st.pills(
            "Повернуть для сверки",
            [0, 90, 180, 270],
            default=0,
            format_func=lambda a: f"{a}°",
            label_visibility="collapsed",
        )
        preview = np.rot90(processed, -((angle or 0) // 90)).copy()
        st.image(preview, channels="BGR", width="stretch")


def main():
    st.set_page_config(page_title="Маркировка листов", layout="wide")
    st.title("Маркировка металлических листов")
    st.caption(
        "Загрузите один снимок в формате JPG, JPEG или PNG. Сверьте результат с изображением."
    )
    try:
        with st.spinner("Подготавливаем PaddleOCR..."):
            reader = load_ocr(PRIMARY)
    except Exception as exc:
        st.error(f"Не удалось загрузить PaddleOCR. {exc}")
        return
    upload = st.file_uploader("Загрузите фотографию листа", type=["jpg", "jpeg", "png"])
    if upload is None or not st.button("Распознать", type="primary"):
        return
    start = time.perf_counter()
    try:
        data = np.frombuffer(upload.getvalue(), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if (
            image is None
            or min(image.shape[:2]) < 32
            or max(image.shape[:2]) > 12 * min(image.shape[:2])
        ):
            st.error("Проверьте файл. Требуется фотография листа.")
            return
        with st.spinner("Читаем маркировку..."):
            result, marked, hint = recognize(reader, image)
    except Exception as exc:
        st.error(f"Ошибка обработки. {exc}")
        return
    producer, heat, batch, sheet = result["fields"]
    titles = ["Производитель", "Плавка", "Партия", "Лист"]
    columns = st.columns(4 if producer == URAL else 3)
    scores = result["confidence"]
    for i, title in enumerate(titles):
        if title == "Партия" and producer != URAL:
            continue
        value = result["fields"][i]
        with columns.pop(0).container(border=True):
            missing = "Формат не определён" if i == 0 else "Не найдено"
            if i in result.get("suggestions", {}):
                number, score = result["suggestions"][i]
                st.write(f"**{title}:**")
                st.write(f"Возможный фрагмент: **{number}**")
                st.caption(f"Предположение · оценка {score:.0%}. Сверьте с фото.")
            else:
                st.write(f"**{title}:**", value or missing)
                st.caption(f"Уверенность {scores[i]:.0%}" if value else "Нет оценки")
    st.caption(
        "Проценты отражают согласие вариантов OCR или сходство с точечным шрифтом. Они не гарантируют правильность ответа."
    )
    if result["review"]:
        st.warning("Требуется ручная проверка. Сверьте поля с фотографией.")
    if hint:
        st.info("Вариант для сверки: " + " ".join(f for f in hint if f))
    if complete(result["fields"]):
        st.code(" ".join(part for part in (heat, batch, sheet) if part), language=None)
    show_photos(image, marked, result["view"])
    st.caption(f"Время обработки: {time.perf_counter() - start:.2f} с")


if __name__ == "__main__":
    main()
