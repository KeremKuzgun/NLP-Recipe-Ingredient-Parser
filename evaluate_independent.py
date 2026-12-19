import csv
import json
import math

from pathlib import Path
from collections import Counter
from datetime import datetime

import pandas as pd
import spacy

from build_independent_test import (
    verify_manifest,
    file_hash,
    input_key,
    load_existing_inputs
)

from evaluate import (
    FIELDS,
    normalize_text,
    normalize_unit,
    values_equal,
    update_counts,
    calculate_metrics,
    display_value
)

from inference_v2 import analyze_v2

from analysis_service import (
    analyze_v1,
    analyze_ingredient_line
)


# =====================================
# 1. DOSYA YOLLARI
# =====================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR / "data" / "independent"
    / "independent_clean.csv"
)

MODEL_PATH = BASE_DIR / "models" / "model-best"

RESULTS_DIR = (
    BASE_DIR / "results" / "independent"
)

METHODS = [

    "Regex_V1",
    "Regex_V2",
    "Regex_Plus",

    "spaCy_V1",
    "spaCy_V2",
    "spaCy_Plus"
]

PLUS_METHODS = [
    "Regex_Plus",
    "spaCy_Plus"
]

UNRELIABLE_STATUS = {

    "missing_input",

    "ambiguous_input",

    "ambiguous_or_missing_span"
}


# =====================================
# 2. REFERANS ETIKETLERINI OKU
# =====================================

def parse_optional_number(value):

    value = value.strip()

    if not value:
        return None

    number = float(value)

    if not math.isfinite(number) or number < 0:

        raise ValueError(
            f"Gecersiz referans miktari: {value}"
        )

    return number


def build_gold(row):

    qty = parse_optional_number(row["qty"])

    end = parse_optional_number(
        row["range_end"]
    )

    if end is not None and (
        qty is None or end < qty
    ):

        raise ValueError(
            "Gecersiz referans miktar araligi."
        )

    amount = (
        None
        if qty is None
        else (qty, end)
    )

    return {

        "MIKTAR": amount,

        "BIRIM": normalize_unit(row["unit"]),

        "MALZEME": normalize_text(row["name"])
    }


def get_gold_preparation(row):

    preparation = json.loads(
        row["preparation"]
    )

    if not isinstance(preparation, list):

        raise ValueError(
            "Hazirlanma etiketi liste olmali."
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in preparation
    ):

        raise ValueError(
            "Gecersiz hazirlanma etiketi."
        )

    return [
        normalize_text(item)
        for item in preparation
    ]


# =====================================
# 3. VERI SETINI DOGRULA
# =====================================

def load_dataset(manifest):

    with DATA_PATH.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    if len(rows) != manifest["planned_test_size"]:

        raise SystemExit(
            "Test ornek sayisi uyumsuz."
        )

    categories = Counter(
        row["category"] for row in rows
    )

    if dict(categories) != manifest["categories"]:

        raise SystemExit(
            "Kategori dagilimi uyumsuz."
        )

    ids = [
        int(row["id"]) for row in rows
    ]

    if len(set(ids)) != len(ids):

        raise SystemExit(
            "Tekrarlanan ID bulundu."
        )

    keys = [
        input_key(row["input"])
        for row in rows
    ]

    if len(set(keys)) != len(keys):

        raise SystemExit(
            "Veri setinde tekrar bulundu."
        )

    existing = load_existing_inputs()

    overlaps = [

        row["input"]

        for row in rows

        if input_key(row["input"]) in existing
    ]

    if overlaps:

        raise SystemExit(
            f"Eski veriyle cakisma: {overlaps}"
        )

    for row in rows:

        if not all(

            row[field].strip()

            for field in (
                "input",
                "name",
                "ingredient_identity"
            )
        ):

            raise SystemExit(
                f"Eksik etiket: ID {row['id']}"
            )

        build_gold(row)

        get_gold_preparation(row)

    print("\nVeri kontrolleri: PASS")

    print("Toplam ornek:", len(rows))

    print("Dahili tekrar: 0")

    print("Eski veriyle cakisma: 0")

    return rows


# =====================================
# 4. TAHMINLERI HAZIRLA
# =====================================

def empty_prediction():

    return dict.fromkeys(
        FIELDS, None
    )


def extract_plus(service, method):

    prediction = empty_prediction()

    preparation = None

    if (
        not service["valid"]

        or service["prediction"] is None
    ):

        return prediction, preparation

    if (
        service["structure"]["structure"]
        != "single_or_unresolved"
    ):

        return prediction, preparation

    prediction = dict(
        service["prediction"][method]
    )

    details = service["details"]

    if not details:

        prediction["MALZEME"] = None

        return prediction, preparation

    detail = details[method]

    if (
        detail["preparation_status"]
        in UNRELIABLE_STATUS
    ):

        # Guvenilir malzeme konumu yoksa
        # basarili tahmin kabul edilmez.

        prediction["MALZEME"] = None

        return prediction, preparation

    prediction["MALZEME"] = normalize_text(
        detail["ingredient_identity"]
    )

    preparation = [

        normalize_text(item)

        for item in detail["preparation"]
    ]

    return prediction, preparation


def predict_all(text, nlp):

    # Akademik V1 ve V2 davranislari.

    v1 = analyze_v1(text, nlp)

    v2 = analyze_v2(text, nlp)

    # Gelistirilmis uygulama katmani.

    service = analyze_ingredient_line(
        text,
        nlp,
        version="V2"
    )

    regex_plus, regex_prep = extract_plus(
        service, "regex"
    )

    spacy_plus, spacy_prep = extract_plus(
        service, "spacy"
    )

    predictions = {

        "Regex_V1": v1["regex"],

        "Regex_V2": v2["regex"],

        "Regex_Plus": regex_plus,

        "spaCy_V1": v1["spacy"],

        "spaCy_V2": v2["spacy"],

        "spaCy_Plus": spacy_plus
    }

    preparations = {

        "Regex_Plus": regex_prep,

        "spaCy_Plus": spacy_prep
    }

    return predictions, preparations, service


# =====================================
# 5. METRIK YARDIMCILARI
# =====================================

def new_counts():

    return dict(
        tp=0,
        fp=0,
        fn=0,
        tn=0
    )


def metric_row(method, field, counts):

    return {

        "method": method,

        "field": field,

        **counts,

        **calculate_metrics(counts)
    }


def percentage(value, total):

    return (
        value / total * 100
        if total else 0
    )


# =====================================
# 6. ANA DEGERLENDIRME
# =====================================

def main():

    print("=== EK TEST DEGERLENDIRMESI ===")

    if RESULTS_DIR.exists():

        raise SystemExit(
            "Sonuc klasoru zaten mevcut. "
            "Eski deneyin uzerine yazilmadi."
        )

    manifest = verify_manifest()

    dataset_hash = file_hash(DATA_PATH)

    rows = load_dataset(manifest)

    total = len(rows)

    print("\nspaCy modeli yukleniyor...")

    nlp = spacy.load(MODEL_PATH)

    counts = {

        method: {

            field: new_counts()

            for field in FIELDS
        }

        for method in METHODS
    }

    exact = Counter()

    category_totals = Counter()

    category_correct = Counter()

    predictions_log = []

    errors_log = []

    preparation_scores = {

        method: {

            "exact": 0,

            "positive_total": 0,

            "positive_exact": 0,

            "unavailable": 0,

            "joint_exact": 0
        }

        for method in PLUS_METHODS
    }

    rejected_inputs = 0

    review_inputs = 0

    print("\n=== MODEL TAHMINLERI ===")

    for index, row in enumerate(rows, 1):

        text = row["input"]

        category = row["category"]

        gold = build_gold(row)

        gold_prep = get_gold_preparation(row)

        predictions, preparations, service = (
            predict_all(text, nlp)
        )

        category_totals[category] += 1

        rejected_inputs += int(
            not service["valid"]
        )

        review_inputs += int(
            service["requires_review"]
        )

        record = {

            "id": row["id"],

            "category": category,

            "input": text,

            "source": row["source"],

            "service_valid": service["valid"],

            "requires_review":
                service["requires_review"],

            "gold_preparation":
                json.dumps(
                    gold_prep,
                    ensure_ascii=False
                )
        }

        for field in FIELDS:

            record[f"gold_{field}"] = (
                display_value(gold[field])
            )

        # Alti yontemi ayni referansla
        # karsilastir.

        for method in METHODS:

            prediction = predictions[method]

            method_gold = dict(gold)

            # Plus sistemlerde ayrintili
            # malzeme kimligini degerlendir.

            if method in PLUS_METHODS:

                method_gold["MALZEME"] = (
                    normalize_text(
                        row["ingredient_identity"]
                    )
                )

            field_results = []

            for field in FIELDS:

                expected = method_gold[field]

                actual = prediction[field]

                correct = values_equal(
                    field,
                    expected,
                    actual
                )

                field_results.append(correct)

                update_counts(
                    counts[method][field],
                    field,
                    expected,
                    actual
                )

                record[
                    f"{method}_{field}"
                ] = display_value(actual)

                record[
                    f"{method}_{field}_correct"
                ] = correct

                if not correct:

                    errors_log.append({

                        "id": row["id"],

                        "category": category,

                        "input": text,

                        "method": method,

                        "field": field,

                        "expected":
                            display_value(expected),

                        "predicted":
                            display_value(actual)
                    })

            all_correct = all(field_results)

            exact[method] += int(all_correct)

            category_correct[
                method, category
            ] += int(all_correct)

            record[
                f"{method}_exact_match"
            ] = all_correct

            # Hazirlanma bilgisi sadece
            # Plus sistemlerde degerlendirilir.

            if method in PLUS_METHODS:

                actual_prep = preparations[method]

                score = preparation_scores[method]

                prep_ok = (
                    actual_prep is not None
                    and actual_prep == gold_prep
                )

                score["exact"] += int(prep_ok)

                score["unavailable"] += int(
                    actual_prep is None
                )

                if gold_prep:

                    score["positive_total"] += 1

                    score["positive_exact"] += int(
                        prep_ok
                    )

                score["joint_exact"] += int(
                    all_correct and prep_ok
                )

                record[
                    f"{method}_preparation"
                ] = json.dumps(
                    actual_prep,
                    ensure_ascii=False
                )

                record[
                    f"{method}_preparation_correct"
                ] = prep_ok

                if not prep_ok:

                    errors_log.append({

                        "id": row["id"],

                        "category": category,

                        "input": text,

                        "method": method,

                        "field": "PREPARATION",

                        "expected":
                            json.dumps(gold_prep),

                        "predicted":
                            json.dumps(actual_prep)
                    })

        predictions_log.append(record)

        if index % 10 == 0 or index == total:

            print(
                f"Islenen ornek: {index}/{total}"
            )

    # =================================
    # 7. PRECISION RECALL F1
    # =================================

    metric_rows = []

    exact_rows = []

    category_rows = []

    preparation_rows = []

    for method in METHODS:

        micro = new_counts()

        field_scores = []

        for field in FIELDS:

            c = counts[method][field]

            score = metric_row(
                method, field, c
            )

            metric_rows.append(score)

            field_scores.append(score)

            for key in micro:

                micro[key] += c[key]

        metric_rows.append(
            metric_row(
                method, "MICRO", micro
            )
        )

        macro = {

            key: sum(
                score[key]
                for score in field_scores
            ) / len(FIELDS)

            for key in (
                "precision_pct",
                "recall_pct",
                "f1_pct"
            )
        }

        metric_rows.append({

            "method": method,

            "field": "MACRO",

            **macro
        })

        exact_rows.append({

            "method": method,

            "correct_rows": exact[method],

            "total_rows": total,

            "exact_match_pct":
                percentage(
                    exact[method], total
                )
        })

        for category, size in (
            category_totals.items()
        ):

            correct = category_correct[
                method, category
            ]

            category_rows.append({

                "method": method,

                "category": category,

                "total": size,

                "correct": correct,

                "exact_match_pct":
                    percentage(correct, size)
            })

    # =================================
    # 8. HAZIRLANMA BILGISI BASARISI
    # =================================

    for method, score in (
        preparation_scores.items()
    ):

        preparation_rows.append({

            "method": method,

            "total": total,

            "correct": score["exact"],

            "accuracy_pct":
                percentage(
                    score["exact"], total
                ),

            "positive_total":
                score["positive_total"],

            "positive_correct":
                score["positive_exact"],

            "positive_exact_pct":
                percentage(
                    score["positive_exact"],
                    score["positive_total"]
                ),

            "unavailable":
                score["unavailable"],

            "all_four_fields_correct":
                score["joint_exact"],

            "all_four_fields_pct":
                percentage(
                    score["joint_exact"], total
                )
        })

    # =================================
    # 9. SONUC TABLOLARI
    # =================================

    metrics_df = pd.DataFrame(metric_rows)

    exact_df = pd.DataFrame(exact_rows)

    category_df = pd.DataFrame(category_rows)

    preparation_df = pd.DataFrame(
        preparation_rows
    )

    predictions_df = pd.DataFrame(
        predictions_log
    )

    errors_df = pd.DataFrame(

        errors_log,

        columns=[
            "id",
            "category",
            "input",
            "method",
            "field",
            "expected",
            "predicted"
        ]
    )

    f1_table = metrics_df.pivot(

        index="field",

        columns="method",

        values="f1_pct"

    ).reindex(
        FIELDS + ["MICRO", "MACRO"]
    )[METHODS]

    # =================================
    # 10. DOSYA BUTUNLUGUNU TEKRAR KONTROL ET
    # =================================

    verify_manifest()

    if file_hash(DATA_PATH) != dataset_hash:

        raise SystemExit(
            "Test veri seti deney sirasinda degisti."
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    outputs = {

        "independent_metrics.csv":
            metrics_df,

        "independent_exact_match.csv":
            exact_df,

        "independent_category_metrics.csv":
            category_df,

        "independent_preparation_metrics.csv":
            preparation_df,

        "independent_predictions.csv":
            predictions_df,

        "independent_errors.csv":
            errors_df,

        "independent_f1_comparison.csv":
            f1_table.reset_index()
    }

    for filename, dataframe in outputs.items():

        dataframe.to_csv(

            RESULTS_DIR / filename,

            index=False,

            encoding="utf-8-sig"
        )

    # Deneyin kaynak ve sinirlarini kaydet.

    report = {

        "timestamp":
            datetime.now().isoformat(),

        "dataset_size": total,

        "dataset_sha256": dataset_hash,

        "dataset_type":
            "assistant_generated_synthetic",

        "review_status":
            "assistant_checked_human_review_unconfirmed",

        "source_counts":
            dict(
                Counter(
                    row["source"] for row in rows
                )
            ),

        "frozen_file_count":
            len(manifest["file_hashes"]),

        "frozen_files_unchanged": True,

        "normalized_overlap_count": 0,

        "rejected_inputs": rejected_inputs,

        "review_inputs": review_inputs,

        "methods": METHODS,

        "limitations": [

            "Small synthetic evaluation dataset.",

            "Independent human annotation "
            "not confirmed.",

            "No exact normalized overlap does "
            "not exclude semantic similarity.",

            "Results are not directly comparable "
            "to NYT annotation scores.",

            "Plus systems include rule-based "
            "enrichment, not model retraining.",

            "Unavailable preparation predictions "
            "are counted as incorrect."
        ]
    }

    (
        RESULTS_DIR / "independent_report.json"
    ).write_text(

        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),

        encoding="utf-8"
    )

    # =================================
    # 11. TERMINAL OZETI
    # =================================

    print("\n=== F1 KARSILASTIRMASI (%) ===")

    print(
        f1_table.round(2).to_string()
    )

    print("\n=== EXACT MATCH (%) ===")

    print(
        exact_df.round(2).to_string(
            index=False
        )
    )

    print("\n=== HAZIRLANMA BILGISI ===")

    print(
        preparation_df.round(2).to_string(
            index=False
        )
    )

    print("\n=== MICRO F1 IYILESMESI ===")

    for prefix in ("Regex", "spaCy"):

        v1 = f1_table.loc[
            "MICRO", f"{prefix}_V1"
        ]

        v2 = f1_table.loc[
            "MICRO", f"{prefix}_V2"
        ]

        plus = f1_table.loc[
            "MICRO", f"{prefix}_Plus"
        ]

        print(f"\n{prefix}:")

        print(
            "V1 -> V2:",
            round(v2 - v1, 2),
            "yuzde puan"
        )

        print(
            "V2 -> Plus:",
            round(plus - v2, 2),
            "yuzde puan"
        )

        print(
            "V1 -> Plus:",
            round(plus - v1, 2),
            "yuzde puan"
        )

    print("\n=== GENEL OZET ===")

    print("Test ornegi:", total)

    print("Degerlendirilen sistem:", len(METHODS))

    print("Toplam sistem tahmini:", total * len(METHODS))

    print("Reddedilen girdi:", rejected_inputs)

    print("Inceleme gereken girdi:", review_inputs)

    print("Dosya butunlugu: PASS")

    print("Eski veriyle cakisma: 0")

    print("Insan incelemesi: DOGRULANMADI")

    print("Hata kaydi:", len(errors_log))

    print("Sonuc klasoru:", RESULTS_DIR)

    print("\nDEGERLENDIRME TAMAMLANDI.")


if __name__ == "__main__":

    main()
