import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
src = here / "PaddleOCR-src"
config = here / "config.yml"
labels = here / "rec_pilot" / "rec_gt_train.txt"
output = "output/repeat"

if not (src / "tools/train.py").is_file():
    raise SystemExit("Распакуйте PaddleOCR-src.zip рядом со скриптом.")
if len(labels.read_text(encoding="utf-8-sig").splitlines()) != 15:
    raise SystemExit("Проверьте 15 строк разметки.")
if (src / output).exists():
    raise SystemExit("Папка output/repeat уже есть. Сохраните её под другим именем.")


def run(script, *options):
    command = [sys.executable, f"tools/{script}.py", "-c", str(config), "-o", *options]
    subprocess.run(command, cwd=src, check=True)


run("train", f"Global.save_model_dir={output}")
run(
    "export_model",
    f"Global.pretrained_model={output}/iter_epoch_3",
    f"Global.save_inference_dir={output}/infer",
)
print("Результат третьей эпохи", src / output / "infer")

