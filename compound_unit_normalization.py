import re
from pathlib import Path

from unit_normalization import NUMBER


DIMENSION_ALIASES = {
    "inch": "inch",
    "inches": "inch",
    "in": "inch",
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "cm": "cm",
    "millimeter": "mm",
    "millimeters": "mm",
    "mm": "mm"
}

BASE_UNIT_ALIASES = {
    "piece": "piece",
    "pieces": "piece",
    "slice": "slice",
    "slices": "slice",
    "stick": "stick",
    "sticks": "stick"
}


def build_pattern(values):

    return "|".join(
        re.escape(value)
        for value in sorted(
            values,
            key=len,
            reverse=True
        )
    )


DIMENSION_PATTERN = build_pattern(
    DIMENSION_ALIASES
)

BASE_UNIT_PATTERN = build_pattern(
    BASE_UNIT_ALIASES
)

SIZE_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"

COMPOUND_PATTERN = re.compile(
    rf"^(?P<amount>{NUMBER})\s+"
    rf"(?P<size>{SIZE_NUMBER})"
    rf"\s*[-–]?\s*"
    rf"(?P<dimension>{DIMENSION_PATTERN})\.?"
    rf"\s+"
    rf"(?P<base>{BASE_UNIT_PATTERN})"
    rf"\s+(?P<ingredient>.+)$",
    re.IGNORECASE
)


# =====================================
# 1. COK PARCALI BIRIM NORMALIZASYONU
# =====================================

def normalize_compound_units(text):

    if not isinstance(text, str):

        return text, None

    match = COMPOUND_PATTERN.match(
        text.strip()
    )

    if not match:

        return text, None

    amount = match.group("amount")

    size = match.group("size")

    dimension = DIMENSION_ALIASES[
        match.group("dimension").lower()
    ]

    raw_base = match.group("base")

    base = BASE_UNIT_ALIASES[
        raw_base.lower()
    ]

    ingredient = match.group("ingredient")

    dimension_text = f"{size}-{dimension}"

    compound_unit = (
        f"{dimension_text} {base}"
    )

    normalized = (
        f"{amount} {raw_base} {ingredient}"
    )

    metadata = {
        "size": size,
        "dimension": dimension,
        "dimension_text": dimension_text,
        "base_unit": base,
        "compound_unit": compound_unit
    }

    return normalized, metadata


# =====================================
# 2. BOYUT BILGISINI GERI EKLE
# =====================================

def restore_compound_unit(
    prediction,
    metadata
):

    result = prediction.copy()

    if metadata is None:

        return result

    predicted_unit = result.get("BIRIM")

    # Model temel birimi dogru bulmali.
    # Eksik tahmini otomatik tamamlamiyoruz.

    if predicted_unit == metadata["base_unit"]:

        result["BIRIM"] = (
            metadata["compound_unit"]
        )

    return result


# =====================================
# 3. NORMALIZASYON TESTLERI
# =====================================

def run_normalization_tests():

    cases = [

        (
            "1 2-inch piece of fresh ginger",
            "1 piece of fresh ginger",
            "2-inch piece"
        ),
        (
            "2 3-inch sticks of cinnamon",
            "2 sticks of cinnamon",
            "3-inch stick"
        ),
        (
            "3 2-inch slices of bread",
            "3 slices of bread",
            "2-inch slice"
        ),
        (
            "1 5 cm piece ginger",
            "1 piece ginger",
            "5-cm piece"
        ),
        (
            "2 1.5-inch pieces chocolate",
            "2 pieces chocolate",
            "1.5-inch piece"
        ),
        (
            "4 10-mm slices cucumber",
            "4 slices cucumber",
            "10-mm slice"
        ),
        (
            "1 4-centimeter piece ginger",
            "1 piece ginger",
            "4-cm piece"
        ),
        (
            "2 6-in. sticks celery",
            "2 sticks celery",
            "6-inch stick"
        ),

        # Regresyon kontrolleri

        (
            "2 cups milk",
            "2 cups milk",
            None
        ),
        (
            "1 1/2 cups flour",
            "1 1/2 cups flour",
            None
        ),
        (
            "2 inch ginger",
            "2 inch ginger",
            None
        ),
        (
            "3 large eggs",
            "3 large eggs",
            None
        ),
        (
            "2 sticks butter",
            "2 sticks butter",
            None
        ),
        (
            "1 1/2-inch piece ginger",
            "1 1/2-inch piece ginger",
            None
        )
    ]

    passed = 0

    print(
        "=== COK PARCALI BIRIM "
        "NORMALIZASYONU ==="
    )

    for original, expected, expected_unit in cases:

        actual, metadata = (
            normalize_compound_units(original)
        )

        unit = (
            metadata["compound_unit"]
            if metadata
            else None
        )

        success = (
            actual == expected
            and unit == expected_unit
        )

        passed += int(success)

        print("\nOrijinal:", original)
        print("Beklenen:", expected)
        print("Sonuc:", actual)
        print("Birlesik birim:", unit or "-")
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
# 4. GERCEK MODEL TESTLERI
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

    from package_normalization import (
        normalize_packages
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
            "1 2-inch piece of fresh ginger",
            1, "2-inch piece", "ginger"
        ),
        (
            "2 3-inch sticks of cinnamon",
            2, "3-inch stick", "cinnamon"
        ),
        (
            "3 2-inch slices of bread",
            3, "2-inch slice", "bread"
        ),
        (
            "1 5 cm piece ginger",
            1, "5-cm piece", "ginger"
        ),
        (
            "2 1.5-inch pieces chocolate",
            2, "1.5-inch piece", "chocolate"
        ),
        (
            "4 10-mm slices cucumber",
            4, "10-mm slice", "cucumber"
        ),
        (
            "1 4-centimeter piece ginger",
            1, "4-cm piece", "ginger"
        ),
        (
            "2 6-in. sticks celery",
            2, "6-inch stick", "celery"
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
            "1 1/2 cups flour",
            1.5, "cup", "flour"
        ),
        (
            "2 sticks butter",
            2, "stick", "butter"
        ),
        (
            "2 (14-ounce) cans diced tomatoes",
            2, "can", "tomatoes"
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

    print(
        "\n=== GERCEK MODEL "
        "BIRLESIK BIRIM TESTLERI ==="
    )

    for text, qty, unit, name in cases:

        # Onceki V2 iyilestirmeleri

        before = normalize_quantity(text)

        before = normalize_units(before)

        before, package_size = (
            normalize_packages(before)
        )

        # Yeni iyilestirme

        after, metadata = (
            normalize_compound_units(before)
        )

        expected = {
            "MIKTAR": (qty, None),
            "BIRIM": unit,
            "MALZEME": name
        }

        regex_before = (
            get_regex_prediction(before)
        )

        regex_after = (
            get_regex_prediction(after)
        )

        spacy_before, _ = (
            get_spacy_prediction(nlp(before))
        )

        spacy_after, _ = (
            get_spacy_prediction(nlp(after))
        )

        regex_after = restore_compound_unit(
            regex_after,
            metadata
        )

        spacy_after = restore_compound_unit(
            spacy_after,
            metadata
        )

        predictions = {
            "Regex_once": regex_before,
            "Regex_sonra": regex_after,
            "spaCy_once": spacy_before,
            "spaCy_sonra": spacy_after
        }

        record = {
            "input": text,
            "before_input": before,
            "normalized_input": after,
            "package_size": package_size,
            "compound_unit": (
                metadata["compound_unit"]
                if metadata
                else ""
            )
        }

        print("\n" + "=" * 60)
        print("Orijinal:", text)
        print("Normalize:", after)
        print(
            "Birlesik birim:",
            record["compound_unit"] or "-"
        )

        print("\nBeklenen:")

        for field in fields:

            value = display_value(
                expected[field]
            )

            record[f"expected_{field}"] = value

            print(
                f"{field}: {value or '-'}"
            )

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
    # 5. SONUC TABLOSU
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
        results_dir
        / "v2_compound_unit_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary_df.to_csv(
        results_dir
        / "v2_compound_unit_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== KAYDEDILEN DOSYALAR ===")

    print("results/v2_compound_unit_predictions.csv")
    print("results/v2_compound_unit_summary.csv")


if __name__ == "__main__":

    run_normalization_tests()

    run_model_tests()

    print("\n=== TUM TESTLER TAMAMLANDI ===")
