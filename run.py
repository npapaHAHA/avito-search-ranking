import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run():
    parser = argparse.ArgumentParser(
        description="Воспроизведение решения на данных из исходного ZIP."
    )
    parser.add_argument("archive", type=Path, help="Путь к исходному ZIP с данными")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Заново обучить ансамбль и рассчитать NDCG на отложенном дне",
    )
    parser.add_argument(
        "--cpu", action="store_true", help="Использовать CPU для RuBERT, нейросети и CatBoost"
    )
    args = parser.parse_args()
    archive = args.archive.resolve()
    os.chdir(ROOT)
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    (work / "temp").mkdir(exist_ok=True)
    os.environ.update(
        TEMP=str(work / "temp"),
        TMP=str(work / "temp"),
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        POLARS_MAX_THREADS="6",
        OMP_NUM_THREADS="6",
        OPENBLAS_NUM_THREADS="1",
        CUDA_CACHE_PATH=str(work / "temp" / "cuda"),
    )
    os.environ.update(
        HF_HOME=str(work / "temp" / "hf"),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TORCH_HOME=str(work / "temp" / "torch"),
        XDG_CACHE_HOME=str(work / "temp"),
        RAYON_NUM_THREADS="6",
        MPLCONFIGDIR=str(work / "temp" / "mpl"),
    )
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["MODEL_DEVICE"] = "CPU"
    if (ROOT / "outputs" / "RuBERT-Plus" / "submission-top10.txt").exists() or (
        ROOT / "outputs" / "RuBERT-Plus" / "submission.csv"
    ).exists():
        raise FileExistsError(
            "В outputs уже есть ответ. Сохраните его в отдельной папке перед повторным запуском."
        )
    required = [
        "test.csv.gz",
        "sample_submission.csv",
        "packed_sample_submission.csv",
        "pack_submission.py",
    ]
    if args.train:
        required.append("train.csv.gz")
    with zipfile.ZipFile(archive) as z:
        for name in required:
            (member,) = [x for x in z.namelist() if Path(x).name == name]
            with z.open(member) as src, (work / name).open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
    if not args.train:
        for name in [p.name for p in (ROOT / "models").iterdir() if p.is_file()]:
            shutil.copy2(ROOT / "models" / name, work / name)

    def step(name, *flags):
        subprocess.run([sys.executable, "-u", str(ROOT / "src" / name), *flags], check=True)

    step("pipeline.py", "train" if args.train else "predict")

    days = (["0", "1", "2", "3", "4"] if args.train else []) + ["8", "9", "10", "11", "12"]
    step("encode_ru.py", *days)
    step("semantic.py", *days)
    step("session_plus.py", *days)
    step("word_plus.py", *days)
    step("price_plus.py", *days)
    if args.train:
        step("control.py", "2", "3", "4")
        step("solution.py", "train")
        step("ru_rank.py", "2", "3", "4", "5")
        step("neural_ru.py", "2", "3", "4", "5")
        step("plus_models.py", "lgb", "2", "3", "4", "5")
        step("plus_models.py", "cat", "2", "3", "4", "5")
        step("deep_plus.py", "2", "3", "4", "5")
        step("audit_plus.py")
    else:
        step("solution.py", "predict")
        step("ru_rank.py", "predict")
        step("neural_ru.py", "predict")
        step("plus_models.py", "lgb", "predict")
        step("plus_models.py", "cat", "predict")
        step("deep_plus.py", "0")
    step("pack_plus.py")


if __name__ == "__main__":
    run()
