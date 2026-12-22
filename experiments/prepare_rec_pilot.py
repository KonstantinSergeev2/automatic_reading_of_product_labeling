from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np


project = Path(__file__).resolve().parent
archive_path = project / "Marking_02.zip"
output = project / "rec_pilot"

# На этом кадре после выравнивания обе строки нужно довернуть на 180.
upside_down_frames = {"38440"}


def crop_line(image, box, flip):
    left, top, right, bottom, angle = (
        float(box.attrib[key])
        for key in ("xtl", "ytl", "xbr", "ybr", "rotation")
    )
    width, height = right - left, bottom - top
    center = ((left + right) / 2, (top + bottom) / 2)

    if height > width:
        width, height = height, width
        angle += 90

    # Выравниваем длинную сторону по горизонтали.
    angle = (angle + 90) % 180 - 90
    if flip:
        angle += 180

    scale = 2
    size = (round(width * scale), round(height * scale))
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    matrix[:, 2] += np.array(size) / 2 - np.array(center)

    return cv2.warpAffine(image, matrix, size, flags=cv2.INTER_CUBIC)


samples = []
with ZipFile(archive_path) as archive:
    annotations = ET.fromstring(archive.read("annotations.xml"))
    photos = {
        Path(member).name: member
        for member in archive.namelist()
        if member.startswith("images/") and member.lower().endswith(".jpg")
    }

    for frame in annotations.findall("image"):
        name = Path(frame.attrib["name"]).name
        number = name.split("№", 1)[1].split()[0]
        data = np.frombuffer(archive.read(photos[name]), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Не удалось открыть фото №{number}")

        for index, box in enumerate(frame.findall("box[@label='text_line']"), 1):
            text = (box.findtext("attribute[@name='transcription']") or "").strip()
            if not text or any(char in text for char in "\t\r\n"):
                raise ValueError(f"Проверь транскрипцию кадра №{number}, рамка {index}")

            crop = crop_line(image, box, number in upside_down_frames)
            samples.append((f"{number}_{index}.png", crop, text))

if len(samples) != 15:
    raise ValueError(f"Ожидалось 15 размеченных строк, найдено {len(samples)}")

(output / "images").mkdir(parents=True, exist_ok=True)
labels = []

for filename, crop, text in samples:
    ok, png = cv2.imencode(".png", crop)
    if not ok:
        raise RuntimeError(f"Не удалось сохранить {filename}")
    (output / "images" / filename).write_bytes(png.tobytes())
    labels.append(f"images/{filename}\t{text}")

(output / "rec_gt_train.txt").write_text(
    "\n".join(labels) + "\n", encoding="utf-8"
)
print(f"Готово: {len(labels)} вырезок и меток в {output}")