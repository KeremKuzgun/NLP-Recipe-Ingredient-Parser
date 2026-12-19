from pathlib import Path
import time

import pandas as pd
import spacy

from inference_v2 import analyze_v1, analyze_v2

from evaluate import (
    get_gold,
    values_equal,
    display_value
)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "test.csv"
MODEL_PATH = BASE_DIR / "models" / "model-best"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

FIELDS = ["MIKTAR", "BIRIM", "MALZEME"]

METHODS = [
    "Regex_V1",
    "Regex_V2",
    "spaCy_V1",
    "spaCy_V2"
]


# =====================================
# 1. GUVENLI REFERANS VERISI OKUMA
# =====================================

class GoldRow(dict):

    def __getattr__(self, key):

        try:
            return self[key]

        except KeyError as error:
            raise AttributeError(key) from error


# =====================================
# 2. METRIK HESAPLAMA
# =====================================

def calculate_metrics(tp, fp, fn):

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0
    )

    return {
        "precision_pct": precision * 100,
        "recall_pct": recall * 100,
        "f1_pct": f1 * 100
    }


def update_counts(counts, gold, predicted, correct):

    if correct:

        if gold is not None:
            counts["tp"] += 1

    else:

        if predicted is not None:
            counts["fp"] += 1

        if gold is not None:
            counts["fn"] += 1


# =====================================
# 3. V1 REFERANS SONUCLARINI DOGRULA
# =====================================

def verify_baseline(metrics_df, exact_df):

    original_metrics = pd.read_csv(
        RESULTS_DIR / "comparison_metrics.csv"
    )

    original_exact = pd.read_csv(
        RESULTS_DIR / "exact_match.csv"
    )

    errors = []

    for method in ["Regex", "spaCy"]:

        for field in FIELDS + ["MICRO", "MACRO"]:

            old = original_metrics[
                (original_metrics["method"] == method)
                & (original_metrics["field"] == field)
            ].iloc[0]

            new = metrics_df[
                (metrics_df["method"] == f"{method}_V1")
                & (metrics_df["field"] == field)
            ].iloc[0]

            for metric in [
                "precision_pct",
                "recall_pct",
                "f1_pct"
            ]:

                difference = abs(
                    float(old[metric])
                    - float(new[metric])
                )

                if difference > 0.011:

                    errors.append(
                        f"{method} / {field} / {metric}: "
                        f"{old[metric]} != {new[metric]}"
                    )

        old_exact = original_exact[
            original_exact["method"] == method
        ].iloc[0]

        new_exact = exact_df[
            exact_df["method"] == f"{method}_V1"
        ].iloc[0]

        if (
            int(old_exact["correct_rows"])
            != int(new_exact["correct_rows"])
            or int(old_exact["total_rows"])
            != int(new_exact["total_rows"])
        ):

            errors.append(
                f"{method}: Exact Match uyusmuyor."
            )

    print("\n=== V1 DOGRULAMA ===")

    if errors:

        for error in errors:
            print(error)

        print("\nDOGRULAMA BASARISIZ!")

        print(
            "Yeni sonuc dosyalari kaydedilmedi."
        )

        return False

    print(
        "V1 sonuclari orijinal deneyle uyumlu."
    )

    return True


# =====================================
# 4. ANA DEGERLENDIRME
# =====================================

def main():

    start_time = time.perf_counter()

    print("Test verisi yukleniyor...")

    # Bos birimler NaN olarak okunmayacak.
    df = pd.read_csv(
        DATA_PATH,
        keep_default_na=False
    )

    total = len(df)

    if total != 7935:

        raise ValueError(
            f"7935 kayit bekleniyordu: {total}"
        )

    print("Test kaydi:", total)

    # Series.name indeks sorununu engelle.
    rows = [
        GoldRow(record)
        for record in df.to_dict(
            orient="records"
        )
    ]

    # =================================
    # REFERANS ETIKET ON KONTROLU
    # =================================

    print("\n=== REFERANS ETIKET KONTROLU ===")

    for row in rows[:5]:

        gold = get_gold(row)

        print("\nGirdi:", row["input"])

        print(
            "CSV malzeme adi:",
            row["name"]
        )

        print(
            "Referans miktar:",
            display_value(gold["MIKTAR"])
        )

        print(
            "Referans birim:",
            display_value(gold["BIRIM"])
        )

        print(
            "Referans malzeme:",
            display_value(gold["MALZEME"])
        )

    print("\nspaCy modeli yukleniyor...")

    nlp = spacy.load(MODEL_PATH)

    counters = {
        method: {
            field: {
                "tp": 0,
                "fp": 0,
                "fn": 0
            }
            for field in FIELDS
        }
        for method in METHODS
    }

    exact_counts = {
        method: 0
        for method in METHODS
    }

    changes = {
        method: {
            "both_correct": 0,
            "improved": 0,
            "regressed": 0,
            "both_wrong": 0
        }
        for method in ["Regex", "spaCy"]
    }

    field_changes = {
        method: {
            field: {
                "improved": 0,
                "regressed": 0
            }
            for field in FIELDS
        }
        for method in ["Regex", "spaCy"]
    }

    records = []
    regression_records = []
    improvement_records = []

    changed_input_count = 0

    print("\n=== V1 VE V2 GENEL DEGERLENDIRME ===")

    for index, row in enumerate(rows, start=1):

        text = str(row["input"])

        gold = get_gold(row)

        v1 = analyze_v1(text, nlp)

        v2 = analyze_v2(text, nlp)

        changed_input_count += int(
            v2["changed"]
        )

        predictions = {
            "Regex_V1": v1["regex"],
            "Regex_V2": v2["regex"],
            "spaCy_V1": v1["spacy"],
            "spaCy_V2": v2["spacy"]
        }

        record = {
            "input": text,
            "normalized_input": v2["normalized_input"],
            "input_changed": v2["changed"],
            "package_size": v2["package_size"]
        }

        correctness = {}

        for field in FIELDS:

            record[f"gold_{field}"] = (
                display_value(gold[field])
            )

        # Dort yontemin tahminlerini puanla.

        for method, prediction in predictions.items():

            correctness[method] = {}

            for field in FIELDS:

                expected = gold[field]

                actual = prediction[field]

                correct = values_equal(
                    field,
                    expected,
                    actual
                )

                correctness[method][field] = correct

                update_counts(
                    counters[method][field],
                    expected,
                    actual,
                    correct
                )

                record[f"{method}_{field}"] = (
                    display_value(actual)
                )

                record[
                    f"{method}_{field}_correct"
                ] = correct

            exact = all(
                correctness[method].values()
            )

            exact_counts[method] += int(exact)

            record[
                f"{method}_exact_match"
            ] = exact

        # V1 ve V2 arasindaki degisim.

        for method in ["Regex", "spaCy"]:

            before_method = f"{method}_V1"
            after_method = f"{method}_V2"

            before_ok = all(
                correctness[before_method].values()
            )

            after_ok = all(
                correctness[after_method].values()
            )

            if before_ok and after_ok:

                changes[method]["both_correct"] += 1

            elif not before_ok and after_ok:

                changes[method]["improved"] += 1

            elif before_ok and not after_ok:

                changes[method]["regressed"] += 1

            else:

                changes[method]["both_wrong"] += 1

            # Alan bazinda degisim

            for field in FIELDS:

                before_correct = correctness[
                    before_method
                ][field]

                after_correct = correctness[
                    after_method
                ][field]

                change_record = {
                    "method": method,
                    "field": field,
                    "input": text,
                    "normalized_input": (
                        v2["normalized_input"]
                    ),
                    "gold": display_value(
                        gold[field]
                    ),
                    "v1": display_value(
                        predictions[before_method][field]
                    ),
                    "v2": display_value(
                        predictions[after_method][field]
                    )
                }

                if before_correct and not after_correct:

                    field_changes[method][field][
                        "regressed"
                    ] += 1

                    regression_records.append(
                        change_record
                    )

                elif not before_correct and after_correct:

                    field_changes[method][field][
                        "improved"
                    ] += 1

                    improvement_records.append(
                        change_record
                    )

        records.append(record)

        if index % 500 == 0 or index == total:

            print(
                f"Islenen: {index}/{total} "
                f"(%{index / total * 100:.1f})"
            )

    # =================================
    # 5. PRECISION, RECALL VE F1
    # =================================

    metric_rows = []
    exact_rows = []

    for method in METHODS:

        field_metrics = []

        for field in FIELDS:

            counts = counters[method][field]

            metrics = calculate_metrics(
                **counts
            )

            field_metrics.append(metrics)

            metric_rows.append({
                "method": method,
                "field": field,
                **counts,
                **metrics
            })

        # Micro ortalama

        total_counts = {
            name: sum(
                counters[method][field][name]
                for field in FIELDS
            )
            for name in ["tp", "fp", "fn"]
        }

        micro = calculate_metrics(
            **total_counts
        )

        metric_rows.append({
            "method": method,
            "field": "MICRO",
            **total_counts,
            **micro
        })

        # Macro ortalama

        macro = {
            metric: sum(
                item[metric]
                for item in field_metrics
            ) / len(FIELDS)
            for metric in [
                "precision_pct",
                "recall_pct",
                "f1_pct"
            ]
        }

        metric_rows.append({
            "method": method,
            "field": "MACRO",
            **macro
        })

        exact_rows.append({
            "method": method,
            "correct_rows": exact_counts[method],
            "total_rows": total,
            "exact_match_pct": (
                exact_counts[method] / total * 100
            )
        })

    metrics_df = pd.DataFrame(metric_rows)

    exact_df = pd.DataFrame(exact_rows)

    print("\n=== PRECISION, RECALL VE F1 ===")

    print(
        metrics_df[[
            "method",
            "field",
            "precision_pct",
            "recall_pct",
            "f1_pct"
        ]].round(2).to_string(index=False)
    )

    print("\n=== EXACT MATCH ===")

    print(
        exact_df.round(2).to_string(index=False)
    )

    # =================================
    # 6. ZORUNLU V1 DOGRULAMASI
    # =================================

    if not verify_baseline(
        metrics_df,
        exact_df
    ):

        raise RuntimeError(
            "V1 referans dogrulamasi basarisiz. "
            "V2 sonuclari kullanilamaz."
        )

    # =================================
    # 7. F1 IYILESTIRME TABLOSU
    # =================================

    f1_table = metrics_df.pivot(
        index="field",
        columns="method",
        values="f1_pct"
    ).reindex(
        FIELDS + ["MICRO", "MACRO"]
    )

    f1_table = f1_table[METHODS]

    f1_table["Regex_fark"] = (
        f1_table["Regex_V2"]
        - f1_table["Regex_V1"]
    )

    f1_table["spaCy_fark"] = (
        f1_table["spaCy_V2"]
        - f1_table["spaCy_V1"]
    )

    print("\n=== F1 IYILESTIRME TABLOSU ===")

    print(
        f1_table.round(2).to_string()
    )

    # =================================
    # 8. REGRESYON ANALIZI
    # =================================

    change_rows = []
    field_change_rows = []

    print("\n=== SATIR BAZINDA DEGISIM ===")

    for method, change in changes.items():

        net_change = (
            change["improved"]
            - change["regressed"]
        )

        print(f"\n{method}:")

        print(
            "Her iki surumde dogru:",
            change["both_correct"]
        )

        print(
            "V2 ile duzelen:",
            change["improved"]
        )

        print(
            "V2 ile bozulan:",
            change["regressed"]
        )

        print(
            "Her iki surumde yanlis:",
            change["both_wrong"]
        )

        print("Net degisim:", net_change)

        change_rows.append({
            "method": method,
            **change,
            "net_change": net_change
        })

        for field in FIELDS:

            field_change = field_changes[
                method
            ][field]

            field_change_rows.append({
                "method": method,
                "field": field,
                **field_change,
                "net_change": (
                    field_change["improved"]
                    - field_change["regressed"]
                )
            })

    field_changes_df = pd.DataFrame(
        field_change_rows
    )

    print("\n=== ALAN BAZINDA DEGISIM ===")

    print(
        field_changes_df.to_string(index=False)
    )

    # =================================
    # 9. SONUCLARI KAYDET
    # =================================

    change_columns = [
        "method",
        "field",
        "input",
        "normalized_input",
        "gold",
        "v1",
        "v2"
    ]

    output_files = {
        "v2_full_metrics.csv": metrics_df,

        "v2_full_exact_match.csv": exact_df,

        "v2_full_f1_comparison.csv": (
            f1_table.reset_index()
        ),

        "v2_full_predictions.csv": (
            pd.DataFrame(records)
        ),

        "v2_full_row_changes.csv": (
            pd.DataFrame(change_rows)
        ),

        "v2_full_field_changes.csv": (
            field_changes_df
        ),

        "v2_full_regressions.csv": (
            pd.DataFrame(
                regression_records,
                columns=change_columns
            )
        ),

        "v2_full_improvements.csv": (
            pd.DataFrame(
                improvement_records,
                columns=change_columns
            )
        )
    }

    print("\n=== KAYDEDILEN DOSYALAR ===")

    for filename, dataframe in output_files.items():

        dataframe.to_csv(
            RESULTS_DIR / filename,
            index=False,
            encoding="utf-8-sig"
        )

        print(f"results/{filename}")

    elapsed = time.perf_counter() - start_time

    print("\n=== GENEL OZET ===")

    print("Toplam test kaydi:", total)

    print(
        "Degerlendirilen yontem:",
        len(METHODS)
    )

    print(
        "Degistirilen girdi:",
        changed_input_count
    )

    print(
        "Duzeltilen alan hatasi:",
        len(improvement_records)
    )

    print(
        "Yeni olusan alan hatasi:",
        len(regression_records)
    )

    print(
        "Toplam sure:",
        round(elapsed, 2),
        "saniye"
    )

    print("\n=== DEGERLENDIRME TAMAMLANDI ===")


if __name__ == "__main__":

    main()
