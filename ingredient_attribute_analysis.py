import re
from pathlib import Path
from collections import Counter

import pandas as pd
import spacy
from spacy.tokens import DocBin

from inference_v2 import analyze_v2
from ingredient_normalization import normalize_ingredient_name


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "model-best"
TRAIN_CSV = BASE_DIR / "data" / "train.csv"
TRAIN_SPACY = BASE_DIR / "data" / "train.spacy"


# =====================================
# 1. INCELENECEK MALZEME NITELIKLERI
# =====================================

CASES = [
    ("1 cup powdered sugar", "powdered sugar"),
    ("1 cup brown sugar", "brown sugar"),
    ("500 grams ground beef", "ground beef"),
    ("500 grams cooked beef", "cooked beef"),
    ("1 teaspoon dried oregano", "dried oregano"),
    ("1 cup mixed vegetables", "mixed vegetables"),
    ("2 cups baking flour", "baking flour"),
    ("200 grams smoked salmon", "smoked salmon"),
    ("3 tablespoons unsalted butter", "unsalted butter"),
    ("3 tablespoons melted butter", "melted butter"),
    ("3 tablespoons peanut butter", "peanut butter"),
    ("3 tablespoons melted unsalted butter",
     "melted unsalted butter")
]

PATTERNS = {
    phrase: re.compile(
        rf"(?<!\w){re.escape(phrase)}(?!\w)",
        re.IGNORECASE
    )
    for _, phrase in CASES
}


# =====================================
# 2. HAM MODEL VE SON ISLEME ANALIZI
# =====================================

def analyze_predictions(nlp):

    print("\n=== MODEL TAHMIN ANALIZI ===")

    for text, phrase in CASES:

        result = analyze_v2(text, nlp)

        print("\n" + "=" * 60)
        print("Girdi:", text)

        print(
            "Normalize girdi:",
            result["normalized_input"]
        )

        print(
            "Ham NER etiketleri:",
            result["raw_entities"]["MALZEME"]
        )

        print(
            "Regex son isleme once:",
            result["regex_before_postprocessing"]["MALZEME"]
        )

        print(
            "Regex son isleme sonra:",
            result["regex"]["MALZEME"]
        )

        print(
            "spaCy son isleme once:",
            result["spacy_before_postprocessing"]["MALZEME"]
        )

        print(
            "spaCy son isleme sonra:",
            result["spacy"]["MALZEME"]
        )

        print(
            "Tam ifadeye normalizasyon:",
            normalize_ingredient_name(phrase)
        )


# =====================================
# 3. NYT EGITIM CSV ANALIZI
# =====================================

def analyze_training_csv():

    print("\n=== NYT EGITIM VERISI ANALIZI ===")

    df = pd.read_csv(
        TRAIN_CSV,
        keep_default_na=False
    )

    print("Toplam egitim kaydi:", len(df))

    inputs = df["input"].astype(str)

    for phrase, pattern in PATTERNS.items():

        mask = inputs.str.contains(
            pattern,
            na=False
        )

        matched = df.loc[mask]

        labels = Counter(
            matched["name"]
            .astype(str)
            .str.strip()
            .str.casefold()
        )

        print("\nIfade:", phrase)
        print("Gecen kayit sayisi:", len(matched))

        print("En sik referans etiketleri:")

        if not labels:
            print("  Kayit bulunamadi.")

        for label, count in labels.most_common(5):

            print(f"  {label}: {count}")


# =====================================
# 4. MODELIN GERCEK EGITIM ETIKETLERI
# =====================================

def analyze_spacy_training(nlp):

    print("\n=== SPACY EGITIM ETIKETLERI ===")

    doc_bin = DocBin().from_disk(TRAIN_SPACY)

    counts = {
        phrase: Counter()
        for phrase in PATTERNS
    }

    total = 0

    for doc in doc_bin.get_docs(nlp.vocab):

        total += 1

        text = doc.text

        for phrase, pattern in PATTERNS.items():

            match = pattern.search(text)

            if not match:
                continue

            # Incelenen ifadeyle cakisan
            # MALZEME etiketlerini bul.

            labels = [
                ent.text.strip().casefold()
                for ent in doc.ents
                if ent.label_ == "MALZEME"
                and ent.start_char < match.end()
                and ent.end_char > match.start()
            ]

            label = (
                " | ".join(labels)
                if labels
                else "[ETIKET YOK]"
            )

            counts[phrase][label] += 1

    print("Incelenen egitim dokumani:", total)

    for phrase, labels in counts.items():

        print("\nIfade:", phrase)

        print(
            "Gecen egitim kaydi:",
            sum(labels.values())
        )

        print("Modelin egitimde gordugu etiketler:")

        if not labels:
            print("  Kayit bulunamadi.")

        for label, count in labels.most_common(5):

            print(f"  {label}: {count}")


# =====================================
# 5. ANA PROGRAM
# =====================================

if __name__ == "__main__":

    print("spaCy modeli yukleniyor...")

    nlp = spacy.load(MODEL_PATH)

    analyze_predictions(nlp)

    analyze_training_csv()

    analyze_spacy_training(nlp)

    print("\n=== ANALIZ TAMAMLANDI ===")
