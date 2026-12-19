from pathlib import Path

import pandas as pd
import spacy

from quantity_normalization import normalize_quantity
from unit_normalization import normalize_units
from package_normalization import normalize_packages

from compound_unit_normalization import (
    normalize_compound_units,
    restore_compound_unit
)

from ingredient_normalization import normalize_prediction

from evaluate import (
    get_regex_prediction,
    get_spacy_prediction,
    normalize_amount,
    display_value,
    values_equal
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model-best"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

FIELDS = ["MIKTAR", "BIRIM", "MALZEME"]
METHODS = ["Regex", "spaCy"]


# =====================================
# 1. ORIJINAL V1 COZUMLEME
# =====================================

def analyze_v1(text, nlp):

    regex_result = get_regex_prediction(text)

    spacy_result, _ = get_spacy_prediction(
        nlp(text)
    )

    return {
        "regex": regex_result,
        "spacy": spacy_result
    }


# =====================================
# 2. ORTAK V2 ON ISLEME
# =====================================

def preprocess_v2(text):

    quantity_text = normalize_quantity(text)

    unit_text = normalize_units(quantity_text)

    package_text, package_size = (
        normalize_packages(unit_text)
    )

    normalized_text, compound_metadata = (
        normalize_compound_units(package_text)
    )

    return {
        "original_input": text,
        "quantity_text": quantity_text,
        "unit_text": unit_text,
        "package_text": package_text,
        "normalized_input": normalized_text,
        "package_size": package_size,
        "compound_metadata": compound_metadata,
        "changed": text != normalized_text
    }


# =====================================
# 3. ORTAK V2 SON ISLEME
# =====================================

def postprocess_v2(prediction, metadata):

    result = restore_compound_unit(
        prediction,
        metadata
    )

    result = normalize_prediction(result)

    return result


# =====================================
# 4. TAM V2 COZUMLEME HATTI
# =====================================

def analyze_v2(text, nlp):

    preprocessing = preprocess_v2(text)

    normalized_text = (
        preprocessing["normalized_input"]
    )

    metadata = (
        preprocessing["compound_metadata"]
    )

    # Regex tahmini

    regex_raw = get_regex_prediction(
        normalized_text
    )

    # spaCy tahmini

    doc = nlp(normalized_text)

    spacy_raw, raw_entities = (
        get_spacy_prediction(doc)
    )

    # Ortak son isleme

    regex_result = postprocess_v2(
        regex_raw,
        metadata
    )

    spacy_result = postprocess_v2(
        spacy_raw,
        metadata
    )

    return {
        **preprocessing,

        "regex": regex_result,
        "spacy": spacy_result,

        "regex_before_postprocessing": regex_raw,
        "spacy_before_postprocessing": spacy_raw,

        "raw_entities": raw_entities,

        "entity_offset_source": "normalized_input",

        "entities": [
            {
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char
            }
            for ent in doc.ents
        ]
    }


# =====================================
# 5. ONCEKI TEST DOSYALARI
# =====================================

TEST_SUITES = [
    {
        "name": "Miktar normalizasyonu",
        "file": "v2_quantity_predictions.csv",
        "fields": FIELDS,
        "previous_suffix": "V2"
    },
    {
        "name": "Metrik birimler",
        "file": "v2_unit_predictions.csv",
        "fields": ["BIRIM"],
        "previous_suffix": "sonra"
    },
    {
        "name": "Paket normalizasyonu",
        "file": "v2_package_predictions.csv",
        "fields": FIELDS,
        "previous_suffix": "sonra"
    },
    {
        "name": "Cok parcali birimler",
        "file": "v2_compound_unit_predictions.csv",
        "fields": FIELDS,
        "previous_suffix": "sonra"
    },
    {
        "name": "Malzeme normalizasyonu",
        "file": "v2_ingredient_predictions.csv",
        "fields": FIELDS,
        "previous_suffix": "sonra"
    }
]


def get_expected_value(row, field, unit_only):

    if unit_only:

        return row["expected_unit"] or None

    value = row[f"expected_{field}"]

    if not value:
        return None

    if field == "MIKTAR":
        return normalize_amount(value)

    return value


def get_previous_correct(
    row,
    method,
    field,
    suffix,
    unit_only
):

    if unit_only:

        column = f"{method}_{suffix}_correct"

    else:

        column = (
            f"{method}_{suffix}_{field}_correct"
        )

    value = row[column].strip().lower()

    if value not in ("true", "false"):

        raise ValueError(
            f"Gecersiz test degeri: {column}"
        )

    return value == "true"


# =====================================
# 6. BIRLESIK REGRESYON TESTLERI
# =====================================

def run_regression_tests(nlp):

    summaries = []
    predictions = []
    regressions = []

    total_cases = 0

    print("=== V2 BIRLESIK REGRESYON TESTLERI ===")

    for suite in TEST_SUITES:

        path = RESULTS_DIR / suite["file"]

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False
        )

        if df.empty:
            raise ValueError(f"Bos test dosyasi: {path}")

        fields = suite["fields"]

        unit_only = fields == ["BIRIM"]

        total = len(df)
        total_cases += total

        print("\n" + "=" * 65)
        print("Test grubu:", suite["name"])
        print("Ornek sayisi:", total)

        scores = {
            method: {
                "previous": 0,
                "v1": 0,
                "v2": 0,
                "improved": 0,
                "regressed": 0,
                "regressed_rows": 0
            }
            for method in METHODS
        }

        for _, row in df.iterrows():

            text = row["input"]

            v1 = analyze_v1(text, nlp)

            v2 = analyze_v2(text, nlp)

            record = {
                "suite": suite["name"],
                "input": text,
                "normalized_input": (
                    v2["normalized_input"]
                ),
                "package_size": v2["package_size"]
            }

            for method in METHODS:

                key = method.lower()

                previous_checks = []
                v1_checks = []
                v2_checks = []

                regressed_fields = []

                for field in fields:

                    expected = get_expected_value(
                        row,
                        field,
                        unit_only
                    )

                    previous_correct = (
                        get_previous_correct(
                            row,
                            method,
                            field,
                            suite["previous_suffix"],
                            unit_only
                        )
                    )

                    v1_value = v1[key][field]
                    v2_value = v2[key][field]

                    v1_correct = values_equal(
                        field,
                        expected,
                        v1_value
                    )

                    v2_correct = values_equal(
                        field,
                        expected,
                        v2_value
                    )

                    previous_checks.append(
                        previous_correct
                    )

                    v1_checks.append(v1_correct)
                    v2_checks.append(v2_correct)

                    record[f"expected_{field}"] = (
                        display_value(expected)
                    )

                    record[
                        f"{method}_V1_{field}"
                    ] = display_value(v1_value)

                    record[
                        f"{method}_V2_{field}"
                    ] = display_value(v2_value)

                    record[
                        f"{method}_V2_{field}_correct"
                    ] = v2_correct

                    # Daha once dogru olan alan bozuldu mu?

                    if previous_correct and not v2_correct:

                        regressed_fields.append(field)

                        regressions.append({
                            "suite": suite["name"],
                            "method": method,
                            "input": text,
                            "field": field,
                            "expected": display_value(
                                expected
                            ),
                            "actual": display_value(
                                v2_value
                            )
                        })

                previous_ok = all(previous_checks)
                v1_ok = all(v1_checks)
                v2_ok = all(v2_checks)

                scores[method]["previous"] += int(
                    previous_ok
                )

                scores[method]["v1"] += int(v1_ok)
                scores[method]["v2"] += int(v2_ok)

                scores[method]["improved"] += int(
                    not previous_ok and v2_ok
                )

                scores[method]["regressed"] += int(
                    previous_ok and not v2_ok
                )

                scores[method]["regressed_rows"] += int(
                    bool(regressed_fields)
                )

                record[
                    f"{method}_V2_correct"
                ] = v2_ok

                if regressed_fields:

                    print(
                        "REGRESYON:",
                        method,
                        text,
                        regressed_fields
                    )

            predictions.append(record)

        # Her test grubunun ozetini kaydet

        for method, score in scores.items():

            summaries.append({
                "suite": suite["name"],
                "method": method,
                "metric": (
                    "Unit Accuracy"
                    if unit_only
                    else "Exact Match"
                ),
                "total": total,
                "v1_correct": score["v1"],
                "previous_correct": score["previous"],
                "v2_correct": score["v2"],
                "v1_pct": round(
                    score["v1"] / total * 100,
                    2
                ),
                "v2_pct": round(
                    score["v2"] / total * 100,
                    2
                ),
                "improved": score["improved"],
                "regressed": score["regressed"],
                "regressed_rows": score["regressed_rows"]
            })

            print(
                f"{method}: "
                f"V1={score['v1']}/{total} | "
                f"Onceki={score['previous']}/{total} | "
                f"Tam V2={score['v2']}/{total}"
            )

    # =================================
    # 7. GENEL SONUCLAR
    # =================================

    summary_df = pd.DataFrame(summaries)

    print("\n=== GENEL V2 SONUCLARI ===")

    print(
        summary_df[[
            "suite",
            "method",
            "total",
            "v1_correct",
            "previous_correct",
            "v2_correct",
            "v2_pct",
            "regressed_rows"
        ]].to_string(index=False)
    )

    print("\n=== REGRESYON OZETI ===")

    print("Test grubu:", len(TEST_SUITES))
    print("Toplam test senaryosu:", total_cases)

    unique_inputs = {
        record["input"]
        for record in predictions
    }

    print(
        "Benzersiz girdi:",
        len(unique_inputs)
    )

    print(
        "Yeni olusan alan hatasi:",
        len(regressions)
    )

    if regressions:

        for item in regressions:

            print(
                item["method"],
                item["field"],
                item["input"],
                "| Beklenen:", item["expected"],
                "| Sonuc:", item["actual"]
            )

    else:

        print(
            "Onceki testlere gore "
            "yeni alan hatasi bulunmadi."
        )

    # =================================
    # 8. SONUCLARI KAYDET
    # =================================

    summary_df.to_csv(
        RESULTS_DIR / "v2_combined_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(predictions).to_csv(
        RESULTS_DIR / "v2_combined_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame(
        regressions,
        columns=[
            "suite",
            "method",
            "input",
            "field",
            "expected",
            "actual"
        ]
    ).to_csv(
        RESULTS_DIR / "v2_combined_regressions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== KAYDEDILEN DOSYALAR ===")
    print("results/v2_combined_summary.csv")
    print("results/v2_combined_predictions.csv")
    print("results/v2_combined_regressions.csv")

    print("\n=== TUM TESTLER TAMAMLANDI ===")


if __name__ == "__main__":

    print("spaCy modeli yukleniyor...")

    nlp = spacy.load(MODEL_PATH)

    run_regression_tests(nlp)
