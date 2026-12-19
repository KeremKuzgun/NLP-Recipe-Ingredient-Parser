import sys
import subprocess
import time
import json
from pathlib import Path

import spacy


BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

CONFIG_PATH = BASE_DIR / "config.cfg"

TRAIN_PATH = DATA_DIR / "train.spacy"
VAL_PATH = DATA_DIR / "val.spacy"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def run_command(arguments):

    command = [
        sys.executable,
        "-m",
        "spacy",
        *arguments
    ]

    subprocess.run(
        command,
        cwd=BASE_DIR,
        check=True
    )


def main():

    print("=== SPACY NER MODEL EGITIMI ===")

    print("spaCy surumu:", spacy.__version__)

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    if not VAL_PATH.exists():
        raise FileNotFoundError(VAL_PATH)

    print("\nKonfigurasyon olusturuluyor...")

    # 1. NER model konfigurasyonu
    run_command([
        "init",
        "config",
        str(CONFIG_PATH),
        "--lang", "en",
        "--pipeline", "ner",
        "--optimize", "efficiency",
        "--force"
    ])

    # 2. Model egitimi
    print("\nModel egitimi basliyor...")

    start_time = time.perf_counter()

    run_command([
        "train",
        str(CONFIG_PATH),

        "--output",
        str(MODEL_DIR),

        "--paths.train",
        str(TRAIN_PATH),

        "--paths.dev",
        str(VAL_PATH),

        "--training.max_epochs",
        "15",

        "--training.max_steps",
        "20000",

        "--training.patience",
        "2500",

        "--training.eval_frequency",
        "500",

        "--system.seed",
        "42"
    ])

    elapsed = time.perf_counter() - start_time

    # 3. En iyi modeli yukle
    best_model_path = MODEL_DIR / "model-best"

    print("\n=== EGITIM TAMAMLANDI ===")

    print(
        "Egitim suresi (dakika):",
        round(elapsed / 60, 2)
    )

    print("Model konumu:", best_model_path)

    nlp = spacy.load(best_model_path)

    print("Model bilesenleri:", nlp.pipe_names)

    print(
        "Model etiketleri:",
        nlp.get_pipe("ner").labels
    )

    # 4. Egitim bilgilerini kaydet
    summary = {
        "spacy_version": spacy.__version__,
        "language": "en",
        "model": "spaCy NER",
        "max_epochs": 15,
        "max_steps": 20000,
        "patience": 2500,
        "eval_frequency": 500,
        "seed": 42,
        "training_seconds": elapsed,
        "training_minutes": elapsed / 60,
        "labels": list(
            nlp.get_pipe("ner").labels
        ),
        "validation_scores": nlp.meta.get(
            "performance", {}
        )
    }

    with open(
        RESULTS_DIR / "training_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # 5. Ornek tahminler
    examples = [
        "2 cups whole wheat flour",
        "1/2 teaspoon black pepper",
        "3 large eggs",
        "1 1/4 cups chopped tomatoes",
        "250 grams unsalted butter",
        "Salt to taste",
        "2-3 tablespoons olive oil",
        "1 medium onion, finely chopped",
        "Fresh parsley for garnish",
        "1 cup warm milk"
    ]

    print("\n=== ORNEK MODEL TAHMINLERI ===")

    for text in examples:

        doc = nlp(text)

        print("\nInput:", text)

        for entity in doc.ents:
            print(
                entity.label_,
                ":",
                entity.text
            )

    print("\n=== TUM ISLEMLER TAMAMLANDI ===")


if __name__ == "__main__":
    main()
