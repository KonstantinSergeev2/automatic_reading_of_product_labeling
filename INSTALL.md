# Установка и запуск

## 1. Подготовка

Пример рассчитан на Python 3.11 x64 и видеокарту NVIDIA. Сборка PaddlePaddle проверена на Windows с RTX 5070 Ti. Для загрузки пакетов и моделей нужен интернет. Рабочую папку с уже настроенным окружением переустанавливать не нужно.

Распакуйте архив вместе с папкой `.streamlit`. Откройте PowerShell в каталоге, где лежит `app.py`. Проверьте Python и драйвер.

```powershell
py -3.11 --version
nvidia-smi
```

Если команда не найдена, сначала установите [Python 3.11](https://www.python.org/downloads/) или [драйвер NVIDIA](https://www.nvidia.com/Download/index.aspx).

## 2. Установка в отдельное окружение

```powershell
py -3.11 -m venv .venv-paddle
$python = ".\.venv-paddle\Scripts\python.exe"
```

Сначала установите вычислительную библиотеку PaddlePaddle. Для повторения эксперимента ниже указана точная сборка с поддержкой GPU.

```powershell
& $python -m pip install "https://paddle-qa.bj.bcebos.com/paddle-pipeline/Develop-TagBuild-Training-Windows-Gpu-Cuda12.9-Cudnn9.9-Trt10.5-Mkl-Avx-VS2019-SelfBuiltPypiUse/86d658f56ebf3a5a7b2b33ace48f22d10680d311/paddlepaddle_gpu-3.0.0.dev20250717-cp311-cp311-win_amd64.whl#sha256=ad6ec6ccc7b5f60161d0fa6a23fb7fe01351c8cb62efefabd66a6f411fb13460"
```

Для другой платформы или если ссылка недоступна, выберите совместимую сборку по [инструкции PaddlePaddle](https://www.paddlepaddle.org.cn/install/quick). Результаты на другой сборке могут отличаться.

Затем установите остальные зависимости и проверьте окружение.

```powershell
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python -c "import paddle; paddle.set_device('gpu:0'); print((paddle.ones([2])+1).numpy())"
```

Ожидаемый результат последней команды `[2. 2.]`. Если возникла ошибка CUDA, проверьте драйвер и сборку PaddlePaddle.

## 3. Запуск и проверка

```powershell
.\.venv-paddle\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

Откройте адрес из терминала, обычно http://localhost:8501. Дождитесь поля загрузки. При первом запуске программа скачивает модели, поэтому он может занять больше времени. Выберите фото и нажмите "Распознать". Должны появиться поля с оценками, исходное фото и цветной фрагмент. Кнопки поворота меняют только просмотр. Для остановки нажмите Ctrl+C в терминале.

Если модели не загружаются, проверьте подключение и права на запись в `paddle_cache`. Для работы без интернета после установки можно перенести готовую папку `paddle_cache`. В `official_models` должны быть `PP-OCRv5_server_det`, `cyrillic_PP-OCRv5_mobile_rec` и `eslav_PP-OCRv5_mobile_rec`. Последняя модель нужна при конфликте ответов. Переменная PADDLE_PDX_CACHE_HOME может указывать на другой каталог.