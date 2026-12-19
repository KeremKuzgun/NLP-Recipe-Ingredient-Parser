import re
from pathlib import Path

from unit_normalization import NUMBER


# Paket boyutunda kullanilan olcu birimleri
SIZE_UNIT = (
    r"(?:ounces?|oz|"
    r"pounds?|lbs?|"
    r"kilograms?|kgs?|"
    r"grams?|g|"
    r"milliliters?|ml|"
    r"liters?|l)"
)

# Paket turleri
PACKAGE_UNIT = (
    r"(?:cans?|packages?|packets?|"
    r"bottles?|boxes|box|bags?|"
    r"jars?|cartons?|tubs?|containers?)"
)

PACKAGE_PATTERN = re.compile(
    rf"^(?P<amount>{NUMBER})\s*"
    rf"\(\s*"
    rf"(?P<size>{NUMBER}\s*[-–]?\s*"
    rf"{SIZE_UNIT}\.?)"
    rf"\s*\)\s*"
    rf"(?P<package>{PACKAGE_UNIT})"
    rf"\s+(?P<ingredient>.+)$",
    re.IGNORECASE
)


# =====================================
# 1. PAKET NORMALIZASYONU
# =====================================

def normalize_packages(text):

    if not isinstance(text, str):
        return text, None

    match = PACKAGE_PATTERN.match(text.strip())

    if not match:
        return text, None

    amount = match.group("amount")
    package = match.group("package")
    ingredient = match.group("ingredient")
    package_size = match.group("size")

    normalized = (
        f"{amount} {package} {ingredient}"
    )

    return normalized, package_size


# =====================================
# 2. NORMALIZASYON TESTLERI
# =====================================

def run_normalization_tests():

    cases = [
        (
            "2 (14-ounce) cans diced tomatoes",
            "2 cans diced tomatoes",
            "14-ounce"
        ),
        (
            "1 (8-ounce) package cream cheese",
            "1 package cream cheese",
            "8-ounce"
        ),
        (
            "3 (12 oz) bottles beer",
            "3 bottles beer",
            "12 oz"
        ),
        (
            "2 (500 g) packages pasta",
            "2 packages pasta",
            "500 g"
        ),
        (
            "1 (250ml) bottle olive oil",
            "1 bottle olive oil",
            "250ml"
        ),
        (
            "2 (1-pound) bags flour",
            "2 bags flour",
            "1-pound"
        ),
        (
            "1 (16 oz.) box spaghetti",
            "1 box spaghetti",
            "16 oz."
        ),
        (
            "2 (400-gram) cans chickpeas",
            "2 cans chickpeas",
            "400-gram"
        ),

        # Regresyon testleri

        (
            "2 cups flour",
            "2 cups flour",
            None
        ),
        (
            "1 cup milk (optional)",
            "1 cup milk (optional)",
            None
        ),
        (
            "2 (large) eggs",
            "2 (large) eggs",
            None
        ),
        (
            "3 cloves garlic, minced",
            "3 cloves garlic, minced",
            None
        ),
        (
            "1 (chopped) onion",
            "1 (chopped) onion",
            None
        ),
        (
            "2 tablespoons (30 ml) olive oil",
            "2 tablespoons (30 ml) olive oil",
            None
        )
    ]

    passed = 0

    print("=== PAKET NORMALIZASYONU TESTLERI ===")

    for original, expected, expected_size in cases:

        actual, size = normalize_packages(original)

        success = (
            actual == expected
            and size == expected_size
        )

        passed += int(success)

        print("\nOrijinal:", original)
        print("Beklenen:", expected)
        print("Sonuc:", actual)
        print("Paket boyutu:", size or "-")
        print("Test:", "PASS" if success else "FAIL")

    print("\n=== NORMALIZASYON SONUCLARI ===")
    print("Toplam:", len(cases))
    print("Basarili:", passed)
    print("Basarisiz:", len(cases) - passed)

    if passed != len(cases):
        raise RuntimeError(
            "Normalizasyon testleri basarisiz."
        )


# =====================================
# 3. GERCEK MODEL TESTLERI
# =====================================

def run_model_tests():

    import pandas as pd
    import spacy

    from quantity_normalization import (
        normalize_quantity
    )

    from unit_normalization import (
        normalize_units
    )

    from evaluate import (
        get_regex_prediction,
        get_spacy_prediction,
        values_equal,
        display_value
    )

    base_dir = Path(__file__).resolve().parent

    results_dir = base_dir / "results"
    results_dir.mkdir(exist_ok=True)

    nlp = spacy.load(
        base_dir / "models" / "model-best"
    )

    fields = [
        "MIKTAR",
        "BIRIM",
        "MALZEME"
    ]

    cases = [
        (
            "2 (14-ounce) cans diced tomatoes",
            2, "can", "tomatoes"
        ),
        (
            "1 (8-ounce) package cream cheese",
            1, "package", "cream cheese"
        ),
        (
            "3 (12 oz) bottles beer",
            3, "bottle", "beer"
        ),
        (
            "2 (500 g) packages pasta",
            2, "package", "pasta"
        ),
        (
            "1 (250ml) bottle olive oil",
            1, "bottle", "olive oil"
        ),
        (
            "2 (1-pound) bags flour",
            2, "bag", "flour"
        ),
        (
            "1 (16 oz.) box spaghetti",
            1, "box", "spaghetti"
        ),
        (
            "2 (400-gram) cans chickpeas",
            2, "can", "chickpeas"
        ),

        # Regresyon kontrolleri

        (
            "2 cups milk",
            2, "cup", "milk"
        ),
        (
            "3 large eggs",
            3, None, "eggs"
        ),
        (
            "1 cup milk (optional)",
            1, "cup", "milk"
        ),
        (
            "2 tablespoons olive oil",
            2, "tablespoon", "olive oil"
        )
    ]

    methods = [
        "Regex_once",
        "Regex_sonra",
        "spaCy_once",
        "spaCy_sonra"
    ]

    scores = {
        method: {
            field: 0
            for field in fields + ["EXACT"]
        }
        for method in methods
    }

    records = []

    print("\n=== GERCEK MODEL PAKET TESTLERI ===")

    for text, qty, unit, name in cases:

        # Onceki V2 iyilestirmelerini uygula

        before = normalize_units(
            normalize_quantity(text)
        )

        after, package_size = (
            normalize_packages(before)
        )

        expected = {
            "MIKTAR": (qty, None),
            "BIRIM": unit,
            "MALZEME": name
        }

        spacy_before, _ = get_spacy_prediction(
            nlp(before)
        )

        spacy_after, _ = get_spacy_prediction(
            nlp(after)
        )

        predictions = {
            "Regex_once":
                get_regex_prediction(before),

            "Regex_sonra":
                get_regex_prediction(after),

            "spaCy_once": spacy_before,

            "spaCy_sonra": spacy_after
        }

        record = {
            "input": text,
            "before_input": before,
            "normalized_input": after,
            "package_size": package_size
        }

        print("\n" + "=" * 60)
        print("Orijinal:", text)
        print("Normalize:", after)
        print("Paket boyutu:", package_size or "-")

        print("\nBeklenen:")

        for field in fields:

            value = display_value(expected[field])

            record[f"expected_{field}"] = value

            print(f"{field}: {value or '-'}")

        for method, prediction in predictions.items():

            print(f"\n{method}:")

            all_correct = True

            for field in fields:

                correct = values_equal(
                    field,
                    expected[field],
                    prediction[field]
                )

                if correct:
                    scores[method][field] += 1

                else:
                    all_correct = False

                value = display_value(
                    prediction[field]
                )

                status = (
                    "PASS" if correct else "FAIL"
                )

                print(
                    f"  {field}: "
                    f"{value or '-'} | {status}"
                )

                record[f"{method}_{field}"] = value

                record[
                    f"{method}_{field}_correct"
                ] = correct

            scores[method]["EXACT"] += int(
                all_correct
            )

            record[
                f"{method}_exact_match"
            ] = all_correct

        records.append(record)

    # =================================
    # 4. SONUC TABLOSU
    # =================================

    total = len(cases)

    summary = []

    for method, score in scores.items():

        summary.append({
            "method": method,
            "MIKTAR": score["MIKTAR"],
            "BIRIM": score["BIRIM"],
            "MALZEME": score["MALZEME"],
            "EXACT": score["EXACT"],
            "EXACT_pct": round(
                score["EXACT"] / total * 100,
                2
            )
        })

    summary_df = pd.DataFrame(summary)

    print("\n=== GENEL MODEL SONUCLARI ===")
    print("Toplam test:", total)

    print(
        summary_df.to_string(index=False)
    )

    print("\n=== IYILESTIRME FARKLARI ===")

    for method in ["Regex", "spaCy"]:

        old = scores[f"{method}_once"]
        new = scores[f"{method}_sonra"]

        print(f"\n{method}:")

        for field in fields + ["EXACT"]:

            difference = new[field] - old[field]

            print(
                f"{field}: "
                f"{old[field]} -> {new[field]} "
                f"({difference:+d})"
            )

    pd.DataFrame(records).to_csv(
        results_dir / "v2_package_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary_df.to_csv(
        results_dir / "v2_package_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== KAYDEDILEN DOSYALAR ===")
    print("results/v2_package_predictions.csv")
    print("results/v2_package_summary.csv")


if __name__ == "__main__":

    run_normalization_tests()

    run_model_tests()

    print("\n=== TUM TESTLER TAMAMLANDI ===")
