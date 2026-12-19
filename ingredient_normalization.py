import re
from pathlib import Path


# Hazirlama bicimini belirten ifadeler

PREPARATION_PATTERNS = [
    r"(?:(?:very|extra)\s+)?"
    r"(?:(?:finely|roughly|thinly|"
    r"thickly|coarsely|freshly)\s+)?"
    r"(?:chopped|sliced|diced|minced|"
    r"grated|shredded|crushed|peeled|slivered)",

    r"(?:warm|warmed|boiling|melted|"
    r"softened|cooled|thawed)",

    r"freshly\s+ground(?=\s+(?:"
    r"black pepper|white pepper|pepper)\b)"
]

PREPARATION_PATTERN = re.compile(
    r"^(?:" +
    "|".join(PREPARATION_PATTERNS) +
    r")\s+",
    re.IGNORECASE
)


# =====================================
# 1. MALZEME ADI NORMALIZASYONU
# =====================================

def normalize_ingredient_name(name):

    if not isinstance(name, str):
        return name

    original = name.strip()
    result = original

    # Birden fazla hazirlama ifadesi
    # bulunuyorsa sirayla temizle.

    while True:

        cleaned = PREPARATION_PATTERN.sub(
            "",
            result,
            count=1
        ).strip()

        if cleaned == result:
            break

        # Malzeme adinin tamamen silinmesini
        # veya baglacla baslamasini engelle.

        if not cleaned or not any(
            char.isalpha() for char in cleaned
        ):
            break

        if re.match(
            r"^(?:and|or|with|of)\b",
            cleaned,
            re.IGNORECASE
        ):
            break

        result = cleaned

    return result or original


def normalize_prediction(prediction):

    result = prediction.copy()

    result["MALZEME"] = (
        normalize_ingredient_name(
            result.get("MALZEME")
        )
    )

    return result


# =====================================
# 2. NORMALIZASYON TESTLERI
# =====================================

def run_normalization_tests():

    cases = [
        ("warm milk", "milk"),
        ("melted butter", "butter"),
        ("boiling water", "water"),
        ("very finely chopped onions", "onions"),
        ("thinly sliced cucumber", "cucumber"),
        ("freshly ground black pepper", "black pepper"),
        ("slivered almonds", "almonds"),
        ("softened butter", "butter"),
        ("peeled chopped tomatoes", "tomatoes"),
        ("roughly chopped walnuts", "walnuts"),

        # Malzemenin anlamini koruma testleri

        ("black pepper", "black pepper"),
        ("sweet potatoes", "sweet potatoes"),
        ("olive oil", "olive oil"),
        ("brown sugar", "brown sugar"),
        ("ground beef", "ground beef"),
        ("smoked salmon", "smoked salmon"),
        ("dried oregano", "dried oregano"),
        ("roasted garlic", "roasted garlic"),
        ("unsalted butter", "unsalted butter"),
        ("extra virgin olive oil", "extra virgin olive oil"),
        ("all-purpose flour", "all-purpose flour"),
        ("boneless chicken breast", "boneless chicken breast"),
        ("freshly ground beef", "freshly ground beef"),
        ("half-and-half", "half-and-half"),

        # Bos ve sinir durumlari

        (None, None),
        ("", ""),
        ("melted", "melted")
    ]

    passed = 0

    print("=== MALZEME NORMALIZASYONU TESTLERI ===")

    for original, expected in cases:

        actual = normalize_ingredient_name(
            original
        )

        success = actual == expected
        passed += int(success)

        print("\nOrijinal:", original)
        print("Beklenen:", expected)
        print("Sonuc:", actual)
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

    from package_normalization import (
        normalize_packages
    )

    from compound_unit_normalization import (
        normalize_compound_units,
        restore_compound_unit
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

    fields = ["MIKTAR", "BIRIM", "MALZEME"]

    cases = [

        # Hazirlama aciklamalari

        (
            "Half a cup of warm milk",
            0.5, "cup", "milk"
        ),
        (
            "Two tablespoons of melted butter",
            2, "tablespoon", "butter"
        ),
        (
            "1 1/4 cups boiling water",
            1.25, "cup", "water"
        ),
        (
            "3 cups very finely chopped onions",
            3, "cup", "onions"
        ),
        (
            "2 cups thinly sliced cucumber",
            2, "cup", "cucumber"
        ),
        (
            "Freshly ground black pepper to taste",
            None, None, "black pepper"
        ),
        (
            "1 cup slivered almonds",
            1, "cup", "almonds"
        ),
        (
            "2 tablespoons softened butter",
            2, "tablespoon", "butter"
        ),
        (
            "3 cups roughly chopped walnuts",
            3, "cup", "walnuts"
        ),

        # Malzeme adlarini koruma testleri

        (
            "2 teaspoons black pepper",
            2, "teaspoon", "black pepper"
        ),
        (
            "3 sweet potatoes",
            3, None, "sweet potatoes"
        ),
        (
            "2 tablespoons olive oil",
            2, "tablespoon", "olive oil"
        ),
        (
            "1 cup brown sugar",
            1, "cup", "brown sugar"
        ),
        (
            "500 grams ground beef",
            500, "gram", "ground beef"
        ),
        (
            "200 grams smoked salmon",
            200, "gram", "smoked salmon"
        ),
        (
            "1 teaspoon dried oregano",
            1, "teaspoon", "dried oregano"
        ),
        (
            "2 cloves roasted garlic",
            2, "clove", "roasted garlic"
        ),
        (
            "250 grams unsalted butter",
            250, "gram", "unsalted butter"
        ),
        (
            "1 tablespoon extra virgin olive oil",
            1, "tablespoon", "extra virgin olive oil"
        ),
        (
            "2 cups all-purpose flour",
            2, "cup", "all-purpose flour"
        ),

        # Onceki iyilestirmelerin korunmasi

        (
            "2 (14-ounce) cans diced tomatoes",
            2, "can", "tomatoes"
        ),
        (
            "1 2-inch piece of fresh ginger",
            1, "2-inch piece", "ginger"
        ),
        (
            "1½ cups flour",
            1.5, "cup", "flour"
        ),
        (
            "2 cups half-and-half",
            2, "cup", "half-and-half"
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

    regressions = {
        "Regex": [],
        "spaCy": []
    }

    improvements = {
        "Regex": [],
        "spaCy": []
    }

    print("\n=== GERCEK MODEL MALZEME TESTLERI ===")

    for text, qty, unit, name in cases:

        # Onceki V2 katmanlari

        normalized = normalize_quantity(text)
        normalized = normalize_units(normalized)

        normalized, package_size = (
            normalize_packages(normalized)
        )

        normalized, metadata = (
            normalize_compound_units(normalized)
        )

        expected = {
            "MIKTAR": (
                (qty, None)
                if qty is not None
                else None
            ),
            "BIRIM": unit,
            "MALZEME": name
        }

        regex_before = get_regex_prediction(
            normalized
        )

        spacy_before, _ = get_spacy_prediction(
            nlp(normalized)
        )

        regex_before = restore_compound_unit(
            regex_before,
            metadata
        )

        spacy_before = restore_compound_unit(
            spacy_before,
            metadata
        )

        # Yeni malzeme adi son isleme katmani

        regex_after = normalize_prediction(
            regex_before
        )

        spacy_after = normalize_prediction(
            spacy_before
        )

        predictions = {
            "Regex_once": regex_before,
            "Regex_sonra": regex_after,
            "spaCy_once": spacy_before,
            "spaCy_sonra": spacy_after
        }

        record = {
            "input": text,
            "normalized_input": normalized,
            "package_size": package_size
        }

        print("\n" + "=" * 65)

        print("Orijinal:", text)
        print("Normalize:", normalized)
        print("Beklenen malzeme:", name)

        for field in fields:

            record[f"expected_{field}"] = (
                display_value(expected[field])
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

                scores[method][field] += int(
                    correct
                )

                if not correct:
                    all_correct = False

                value = display_value(
                    prediction[field]
                )

                record[f"{method}_{field}"] = value

                record[
                    f"{method}_{field}_correct"
                ] = correct

                status = (
                    "PASS" if correct else "FAIL"
                )

                print(
                    f"  {field}: "
                    f"{value or '-'} | {status}"
                )

            scores[method]["EXACT"] += int(
                all_correct
            )

            record[
                f"{method}_exact_match"
            ] = all_correct

        # Yeni katman dogru bir sonucu bozdu mu?

        for method in ["Regex", "spaCy"]:

            before_correct = record[
                f"{method}_once_MALZEME_correct"
            ]

            after_correct = record[
                f"{method}_sonra_MALZEME_correct"
            ]

            if before_correct and not after_correct:

                regressions[method].append(text)

            elif not before_correct and after_correct:

                improvements[method].append(text)

        records.append(record)

    # =================================
    # 4. GENEL SONUCLAR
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

    # =================================
    # 5. REGRESYON ANALIZI
    # =================================

    print("\n=== REGRESYON ANALIZI ===")

    for method in ["Regex", "spaCy"]:

        print(f"\n{method}:")

        print(
            "Duzeltilen malzeme hatasi:",
            len(improvements[method])
        )

        print(
            "Yeni olusan malzeme hatasi:",
            len(regressions[method])
        )

        for text in improvements[method]:

            print("DUZELDI:", text)

        for text in regressions[method]:

            print("BOZULDU:", text)

    # =================================
    # 6. SONUCLARI KAYDET
    # =================================

    pd.DataFrame(records).to_csv(
        results_dir
        / "v2_ingredient_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary_df.to_csv(
        results_dir
        / "v2_ingredient_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== KAYDEDILEN DOSYALAR ===")
    print("results/v2_ingredient_predictions.csv")
    print("results/v2_ingredient_summary.csv")


if __name__ == "__main__":

    run_normalization_tests()

    run_model_tests()

    print("\n=== TUM TESTLER TAMAMLANDI ===")
