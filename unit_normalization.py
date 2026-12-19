import re
from fractions import Fraction


UNIT_ALIASES = {
    "kg": ("kilogram", "kilograms"),
    "kgs": ("kilogram", "kilograms"),
    "kilogram": ("kilogram", "kilograms"),
    "kilograms": ("kilogram", "kilograms"),
    "kilogramme": ("kilogram", "kilograms"),
    "kilogrammes": ("kilogram", "kilograms"),

    "g": ("gram", "grams"),
    "gm": ("gram", "grams"),
    "gms": ("gram", "grams"),
    "gram": ("gram", "grams"),
    "grams": ("gram", "grams"),
    "gramme": ("gram", "grams"),
    "grammes": ("gram", "grams"),

    "ml": ("milliliter", "milliliters"),
    "milliliter": ("milliliter", "milliliters"),
    "milliliters": ("milliliter", "milliliters"),
    "millilitre": ("milliliter", "milliliters"),
    "millilitres": ("milliliter", "milliliters"),

    "l": ("liter", "liters"),
    "liter": ("liter", "liters"),
    "liters": ("liter", "liters"),
    "litre": ("liter", "liters"),
    "litres": ("liter", "liters")
}


NUMBER = (
    r"(?:\d+\s+\d+/\d+"
    r"|\d+/\d+"
    r"|\d+(?:\.\d+)?"
    r"|\.\d+)"
)

UNIT_PATTERN = "|".join(
    re.escape(unit)
    for unit in sorted(
        UNIT_ALIASES,
        key=len,
        reverse=True
    )
)

METRIC_PATTERN = re.compile(
    rf"^(?P<amount>{NUMBER}"
    rf"(?:\s*(?:-|–|—|\bto\b)\s*{NUMBER})?)"
    rf"\s*(?P<unit>{UNIT_PATTERN})"
    rf"\.?(?=\s|$)",
    re.IGNORECASE
)


def is_singular(amount):

    try:

        value = sum(
            Fraction(part)
            for part in amount.split()
        )

        return value == 1

    except (ValueError, ZeroDivisionError):

        return False


def normalize_units(text):

    if not isinstance(text, str):

        return text

    match = METRIC_PATTERN.match(text)

    if not match:

        return text

    amount = match.group("amount")

    unit = match.group("unit").lower()

    singular, plural = UNIT_ALIASES[unit]

    standard_unit = (
        singular if is_singular(amount)
        else plural
    )

    remaining = text[match.end():].strip()

    if not remaining:

        return text

    return (
        f"{amount} "
        f"{standard_unit} "
        f"{remaining}"
    )


# =====================================
# 1. NORMALIZASYON TESTLERI
# =====================================

def run_normalization_tests():

    test_cases = [

        (
            "0.75 kg chicken breast",
            "0.75 kilograms chicken breast"
        ),
        (
            "250g flour",
            "250 grams flour"
        ),
        (
            "500 ml milk",
            "500 milliliters milk"
        ),
        (
            "2 L water",
            "2 liters water"
        ),
        (
            "1 kg potatoes",
            "1 kilogram potatoes"
        ),
        (
            "200 grammes butter",
            "200 grams butter"
        ),
        (
            "100 gm sugar",
            "100 grams sugar"
        ),
        (
            "250 mL orange juice",
            "250 milliliters orange juice"
        ),
        (
            "1/2 l water",
            "1/2 liters water"
        ),
        (
            "2-3 kg tomatoes",
            "2-3 kilograms tomatoes"
        ),
        (
            "1 kg. rice",
            "1 kilogram rice"
        ),
        (
            "1.5kg chicken",
            "1.5 kilograms chicken"
        ),

        # Regresyon testleri

        (
            "2 cups milk",
            "2 cups milk"
        ),
        (
            "3 large eggs",
            "3 large eggs"
        ),
        (
            "2 limes",
            "2 limes"
        ),
        (
            "2 cups half-and-half",
            "2 cups half-and-half"
        ),
        (
            "Salt to taste",
            "Salt to taste"
        ),
        (
            "1 tablespoon olive oil",
            "1 tablespoon olive oil"
        ),
        (
            "2 green apples",
            "2 green apples"
        )
    ]

    passed = 0

    print("=== BIRIM NORMALIZASYONU TESTLERI ===")

    for original, expected in test_cases:

        actual = normalize_units(original)

        success = actual == expected

        if success:

            passed += 1

        print("\nOrijinal:", original)
        print("Beklenen:", expected)
        print("Sonuc:", actual)
        print("Test:", "PASS" if success else "FAIL")

    print("\n=== NORMALIZASYON SONUCLARI ===")

    print("Toplam:", len(test_cases))
    print("Basarili:", passed)
    print("Basarisiz:", len(test_cases) - passed)


# =====================================
# 2. GERCEK MODEL TESTLERI
# =====================================

def run_model_tests():

    from pathlib import Path

    import pandas as pd
    import spacy

    from quantity_normalization import (
        normalize_quantity
    )

    from evaluate import (
        get_regex_prediction,
        get_spacy_prediction
    )

    base_dir = Path(__file__).resolve().parent

    nlp = spacy.load(
        base_dir / "models" / "model-best"
    )

    results_dir = base_dir / "results"

    results_dir.mkdir(exist_ok=True)

    test_cases = [
        (
            "0.75 kg boneless chicken breast",
            "kilogram"
        ),
        ("250g flour", "gram"),
        ("500 ml milk", "milliliter"),
        ("2 L water", "liter"),
        ("1 kg potatoes", "kilogram"),
        ("200 grammes butter", "gram"),
        ("100 gm sugar", "gram"),
        ("250 mL orange juice", "milliliter"),
        ("1/2 l water", "liter"),
        ("2-3 kg tomatoes", "kilogram"),
        ("1 kg. rice", "kilogram"),
        ("1.5kg chicken", "kilogram"),

        # Normal girdilerin korunmasi

        ("2 cups milk", "cup"),
        ("3 large eggs", None),
        ("2 limes", None),
        ("1 tablespoon olive oil", "tablespoon"),

        # Yazili miktar + metrik birim

        ("Two kg potatoes", "kilogram"),
        ("Half a litre of milk", "liter")
    ]

    scores = {
        "Regex_once": 0,
        "Regex_sonra": 0,
        "spaCy_once": 0,
        "spaCy_sonra": 0
    }

    records = []

    print("\n=== GERCEK MODEL BIRIM TESTLERI ===")

    for text, expected_unit in test_cases:

        before_text = normalize_quantity(text)

        after_text = normalize_units(before_text)

        regex_before = get_regex_prediction(
            before_text
        )

        regex_after = get_regex_prediction(
            after_text
        )

        spacy_before, _ = get_spacy_prediction(
            nlp(before_text)
        )

        spacy_after, _ = get_spacy_prediction(
            nlp(after_text)
        )

        predictions = {
            "Regex_once": regex_before["BIRIM"],
            "Regex_sonra": regex_after["BIRIM"],
            "spaCy_once": spacy_before["BIRIM"],
            "spaCy_sonra": spacy_after["BIRIM"]
        }

        record = {
            "input": text,
            "before_input": before_text,
            "after_input": after_text,
            "expected_unit": expected_unit
        }

        print("\n" + "=" * 50)

        print("Orijinal:", text)
        print("Normalize:", after_text)
        print("Beklenen birim:", expected_unit or "-")

        for method, unit in predictions.items():

            correct = unit == expected_unit

            if correct:

                scores[method] += 1

            status = "PASS" if correct else "FAIL"

            print(
                f"{method}: {unit or '-'} | {status}"
            )

            record[method] = unit

            record[f"{method}_correct"] = correct

        # Diger alanlardaki degisimleri de sakla

        for method, prediction in [
            ("Regex_once", regex_before),
            ("Regex_sonra", regex_after),
            ("spaCy_once", spacy_before),
            ("spaCy_sonra", spacy_after)
        ]:

            record[f"{method}_miktar"] = (
                prediction["MIKTAR"]
            )

            record[f"{method}_malzeme"] = (
                prediction["MALZEME"]
            )

        records.append(record)

    total = len(test_cases)

    print("\n=== MODEL BIRIM BASARISI ===")

    for method, correct in scores.items():

        print(
            f"{method}: "
            f"{correct}/{total} "
            f"(%{correct / total * 100:.2f})"
        )

    print("\n=== IYILESTIRME FARKLARI ===")

    for method in ["Regex", "spaCy"]:

        before = scores[f"{method}_once"]

        after = scores[f"{method}_sonra"]

        print(
            f"{method}: "
            f"{before} -> {after} "
            f"({after - before:+d})"
        )

    output_path = (
        results_dir / "v2_unit_predictions.csv"
    )

    pd.DataFrame(records).to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nKaydedilen dosya:", output_path)


if __name__ == "__main__":

    run_normalization_tests()

    run_model_tests()

    print("\n=== TUM TESTLER TAMAMLANDI ===")
