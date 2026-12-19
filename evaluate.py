
import argparse
import json
import math
import re

from fractions import Fraction
from pathlib import Path

import pandas as pd
import spacy

from regex_parser import parse_ingredient, UNIT_MAP


BASE_DIR = Path(__file__).resolve().parent
TEST_PATH = BASE_DIR / "data" / "test.csv"
MODEL_PATH = BASE_DIR / "models" / "model-best"
RESULTS_DIR = BASE_DIR / "results"

FIELDS = ["MIKTAR", "BIRIM", "MALZEME"]
METHODS = ["Regex", "spaCy"]

AMOUNT_TOLERANCE = 0.00500001

UNICODE_FRACTIONS = {
    "½": "1/2", "¼": "1/4", "¾": "3/4",
    "⅓": "1/3", "⅔": "2/3", "⅛": "1/8",
    "⅜": "3/8", "⅝": "5/8", "⅞": "7/8",
    "⅙": "1/6", "⅚": "5/6"
}

NUMBER = r"(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?|\.\d+)"

AMOUNT_PATTERN = re.compile(
    rf"(?P<qty>{NUMBER})(?:\s*(?:-|–|—|\bto\b)\s*"
    rf"(?P<end>{NUMBER}))?",
    re.IGNORECASE
)

UNIT_NORMALIZATION = {
    **UNIT_MAP,
    "leaf": "leaf",
    "leaves": "leaf",
    "loaf": "loaf",
    "loaves": "loaf",
    "l": "liter"
}


# =====================================
# 1. ORTAK NORMALIZASYON
# =====================================

def normalize_text(value):

    if value is None:
        return None

    return re.sub(
        r"\s+", " ", str(value)
    ).strip().casefold() or None


def normalize_unit(value):

    value = normalize_text(value)

    if not value:
        return None

    value = value.rstrip(".")

    return UNIT_NORMALIZATION.get(
        value, value
    )


# =====================================
# 2. GUVENLI SAYISAL ISLEMLER
# =====================================

def finite_number(value):

    if value is None or isinstance(value, bool):
        return None

    try:
        number = float(value)

    except (ValueError, TypeError, OverflowError):
        return None

    return number if math.isfinite(number) else None


def parse_number(value):

    if not isinstance(value, str):
        return None

    try:

        return finite_number(
            sum(
                Fraction(part)
                for part in value.split()
            )
        )

    except (
        ValueError,
        ZeroDivisionError,
        TypeError,
        OverflowError
    ):

        return None


def normalize_amount(value):

    if value is None or (
        isinstance(value, str) and not value
    ):
        return None

    original = value

    if not isinstance(value, str):

        return f"INVALID: {original}"

    for symbol, replacement in UNICODE_FRACTIONS.items():

        value = value.replace(
            symbol, " " + replacement
        )

    value = re.sub(
        r"\s+",
        " ",
        value.replace("⁄", "/")
    ).strip()

    match = AMOUNT_PATTERN.fullmatch(value)

    if match is None:

        return f"INVALID: {original}"

    qty = parse_number(
        match.group("qty")
    )

    end = parse_number(
        match.group("end")
    )

    if qty is None or (
        match.group("end") and end is None
    ):

        return f"INVALID: {original}"

    return qty, end


# =====================================
# 3. NYT REFERANS ETIKETLERI
# =====================================

def get_gold(row):

    qty = float(row.qty)

    end = float(row.range_end or 0)

    amount = (
        None
        if qty == 0 and end == 0
        else (qty, end if end != 0 else None)
    )

    return {
        "MIKTAR": amount,
        "BIRIM": normalize_unit(row.unit),
        "MALZEME": normalize_text(row.name)
    }


# =====================================
# 4. REGEX TAHMINLERI
# =====================================

def get_regex_prediction(text):

    result = parse_ingredient(text)

    amount = None

    if result["qty"] is not None:

        amount = (
            float(result["qty"]),
            result["range_end"]
        )

    return {
        "MIKTAR": amount,
        "BIRIM": normalize_unit(result["unit"]),
        "MALZEME": normalize_text(result["name"])
    }


# =====================================
# 5. SPACY TAHMINLERI
# =====================================

def get_spacy_prediction(doc):

    entities = {
        field: []
        for field in FIELDS
    }

    for entity in doc.ents:

        if entity.label_ in entities:

            entities[entity.label_].append(
                entity.text
            )

    qty = next(
        iter(entities["MIKTAR"]), None
    )

    unit = next(
        iter(entities["BIRIM"]), None
    )

    name = next(
        iter(entities["MALZEME"]), None
    )

    return {
        "MIKTAR": normalize_amount(qty),
        "BIRIM": normalize_unit(unit),
        "MALZEME": normalize_text(name)
    }, entities


# =====================================
# 6. GUVENLI ALAN KARSILASTIRMASI
# =====================================

def numbers_equal(first, second):

    if first is None or second is None:

        return first is None and second is None

    a = finite_number(first)
    b = finite_number(second)

    return (
        a is not None
        and b is not None
        and math.isclose(
            a,
            b,
            rel_tol=0,
            abs_tol=AMOUNT_TOLERANCE
        )
    )


def valid_amount(value):

    return (
        isinstance(value, tuple)
        and len(value) == 2
        and finite_number(value[0]) is not None
        and (
            value[1] is None
            or finite_number(value[1]) is not None
        )
    )


def values_equal(field, gold, predicted):

    if gold is None or predicted is None:

        return (
            gold is None
            and predicted is None
        )

    if field == "MIKTAR":

        if (
            not valid_amount(gold)
            or not valid_amount(predicted)
        ):

            return False

        return (
            numbers_equal(
                gold[0], predicted[0]
            )
            and numbers_equal(
                gold[1], predicted[1]
            )
        )

    return gold == predicted


# =====================================
# 7. METRIK HESAPLAMA
# =====================================

def update_counts(counts, field, gold, predicted):

    if gold is None and predicted is None:

        counts["tn"] += 1

    elif gold is None:

        counts["fp"] += 1

    elif predicted is None:

        counts["fn"] += 1

    elif values_equal(field, gold, predicted):

        counts["tp"] += 1

    else:

        counts["fp"] += 1
        counts["fn"] += 1


def calculate_metrics(counts):

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]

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


def display_value(value):

    if value is None:

        return ""

    if isinstance(value, tuple) and valid_amount(value):

        qty, end = map(
            finite_number, value
        )

        return (
            f"{qty:g}-{end:g}"
            if end is not None
            else f"{qty:g}"
        )

    return str(value)


# =====================================
# 8. ANA DEGERLENDIRME
# =====================================

def main():

    print("=== REGEX VS SPACY DEGERLENDIRME ===")

    df = pd.read_csv(
        TEST_PATH,
        keep_default_na=False
    )

    if df.empty:

        raise ValueError(
            "Test veri seti bos."
        )

    print(
        "Test kayit sayisi:",
        len(df)
    )

    nlp = spacy.load(MODEL_PATH)

    counts = {

        method: {

            field: dict(
                tp=0,
                fp=0,
                fn=0,
                tn=0
            )

            for field in FIELDS
        }

        for method in METHODS
    }

    exact_matches = dict.fromkeys(
        METHODS, 0
    )

    predictions = []

    docs = nlp.pipe(
        df["input"].tolist(),
        batch_size=128
    )

    for i, (row, doc) in enumerate(
        zip(
            df.itertuples(index=False),
            docs
        ),
        1
    ):

        text = row.input

        gold = get_gold(row)

        regex_result = get_regex_prediction(text)

        spacy_result, raw_entities = (
            get_spacy_prediction(doc)
        )

        record = {
            "input": text,
            "spacy_raw_entities": json.dumps(
                raw_entities,
                ensure_ascii=False
            )
        }

        for field in FIELDS:

            record[f"gold_{field}"] = (
                display_value(gold[field])
            )

        method_results = {
            "Regex": regex_result,
            "spaCy": spacy_result
        }

        for method, result in method_results.items():

            all_correct = True

            for field in FIELDS:

                correct = values_equal(
                    field,
                    gold[field],
                    result[field]
                )

                update_counts(
                    counts[method][field],
                    field,
                    gold[field],
                    result[field]
                )

                record[f"{method}_{field}"] = (
                    display_value(result[field])
                )

                record[
                    f"{method}_{field}_correct"
                ] = correct

                all_correct = (
                    all_correct and correct
                )

            record[
                f"{method}_exact_match"
            ] = all_correct

            exact_matches[method] += int(
                all_correct
            )

        predictions.append(record)

        if i % 1000 == 0 or i == len(df):

            print(
                f"Islenen kayit: {i}/{len(df)}"
            )

    # =================================
    # METRIK TABLOLARI
    # =================================

    metric_rows = []
    exact_rows = []

    for method in METHODS:

        field_scores = []

        micro_counts = dict(
            tp=0,
            fp=0,
            fn=0,
            tn=0
        )

        for field in FIELDS:

            c = counts[method][field]

            scores = calculate_metrics(c)

            field_scores.append(scores)

            metric_rows.append({
                "method": method,
                "field": field,
                **c,
                "support": c["tp"] + c["fn"],
                **scores
            })

            for key in micro_counts:

                micro_counts[key] += c[key]

        metric_rows.append({
            "method": method,
            "field": "MICRO",
            **micro_counts,
            "support": (
                micro_counts["tp"]
                + micro_counts["fn"]
            ),
            **calculate_metrics(micro_counts)
        })

        macro = {

            key: sum(
                s[key] for s in field_scores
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
            "correct_rows": exact_matches[method],
            "total_rows": len(df),
            "exact_match_pct": (
                exact_matches[method]
                / len(df) * 100
            )
        })

    metrics_df = pd.DataFrame(
        metric_rows
    )

    exact_df = pd.DataFrame(
        exact_rows
    )

    predictions_df = pd.DataFrame(
        predictions
    )

    # =================================
    # SONUC DOSYALARINI KAYDET
    # =================================

    RESULTS_DIR.mkdir(exist_ok=True)

    outputs = {

        "comparison_metrics.csv": metrics_df,

        "exact_match.csv": exact_df,

        "test_predictions.csv": predictions_df
    }

    for method in METHODS:

        outputs[
            f"{method.lower()}_test_errors.csv"
        ] = predictions_df[
            ~predictions_df[
                f"{method}_exact_match"
            ]
        ]

    for filename, frame in outputs.items():

        frame.to_csv(
            RESULTS_DIR / filename,
            index=False,
            encoding="utf-8-sig"
        )

    print(
        "\n=== PRECISION / RECALL / F1 (%) ==="
    )

    print(

        metrics_df[
            [
                "method",
                "field",
                "precision_pct",
                "recall_pct",
                "f1_pct"
            ]
        ].round(2).to_string(index=False)
    )

    print("\n=== EXACT MATCH (%) ===")

    print(
        exact_df.round(2).to_string(
            index=False
        )
    )

    micro = metrics_df[
        metrics_df["field"] == "MICRO"
    ].set_index("method")

    regex_f1 = micro.loc[
        "Regex", "f1_pct"
    ]

    spacy_f1 = micro.loc[
        "spaCy", "f1_pct"
    ]

    print(
        "\nRegex F1:",
        round(regex_f1, 2)
    )

    print(
        "spaCy F1:",
        round(spacy_f1, 2)
    )

    print(
        "spaCy - Regex farki:",
        round(spacy_f1 - regex_f1, 2),
        "yuzde puan"
    )

    print("\n=== KAYDEDILEN DOSYALAR ===")

    for filename in outputs:

        print("results/" + filename)

    print(
        "\n=== DEGERLENDIRME TAMAMLANDI ==="
    )


# =====================================
# 9. OTOMATIK GUVENLIK TESTLERI
# =====================================

def run_tests():

    cases = [

        (None, None, True),

        (None, (1, None), False),

        ((1, None), None, False),

        ((1, None), (1.004, None), True),

        ((1, None), (1.005, None), True),

        ((1, None), (1.006, None), False),

        ((2, 4), (2, 4.004), True),

        ((2, 4), (2, None), False),

        ((2, 4), (2, 4.006), False),

        ("INVALID: 1/0", (1, None), False),

        ((1, None), "INVALID: 1/0", False),

        ("INVALID", "INVALID", False),

        ((), (1, None), False),

        ((1,), (1, None), False),

        ((1, None), (1,), False),

        ((1, None, 2), (1, None), False),

        ((None, None), (None, None), False),

        (("x", None), (1, None), False),

        ((1, "x"), (1, 2), False),

        ((float("nan"), None), (1, None), False),

        (
            (float("inf"), None),
            (float("inf"), None),
            False
        ),

        ((1, float("-inf")), (1, 2), False),

        ((10**310, None), (1, None), False),

        ((True, None), (1, None), False),

        ([1, None], (1, None), False),

        ((0, None), (0, None), True),

        (("1", None), (1, None), True)
    ]

    checks = [

        (
            f"Miktar {i}",
            values_equal("MIKTAR", a, b)
            == expected
        )

        for i, (a, b, expected)
        in enumerate(cases, 1)
    ]

    checks += [

        (
            "Kesir",
            normalize_amount("1/2")
            == (0.5, None)
        ),

        (
            "Sifir payda",
            normalize_amount("1/0")
            == "INVALID: 1/0"
        ),

        (
            "Tasmanin engellenmesi",
            normalize_amount("9" * 310)
            .startswith("INVALID:")
        ),

        (
            "Birim esitligi",
            values_equal(
                "BIRIM", "cup", "cup"
            )
        ),

        (
            "Malzeme farki",
            not values_equal(
                "MALZEME", "milk", "water"
            )
        ),

        (
            "Gecersiz tuple gosterimi",
            display_value((1,)) == "(1,)"
        )
    ]

    c = dict(
        tp=0,
        fp=0,
        fn=0,
        tn=0
    )

    for a, b in [

        (None, None),

        (None, (1, None)),

        ((1, None), None),

        ((1, None), (1, None)),

        ((1, None), "INVALID: 1/0")
    ]:

        update_counts(
            c, "MIKTAR", a, b
        )

    checks.append((

        "TP FP FN TN",

        c == dict(
            tp=1,
            fp=2,
            fn=2,
            tn=1
        )
    ))

    for label, ok in checks:

        print(
            f"{'PASS' if ok else 'FAIL'}"
            f" | {label}"
        )

    passed = sum(
        ok for _, ok in checks
    )

    print(
        f"\nTest sonucu: "
        f"{passed}/{len(checks)}"
    )

    if passed != len(checks):

        raise SystemExit(1)


# =====================================
# 10. ANA PROGRAM
# =====================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--self-test",
        action="store_true"
    )

    args = parser.parse_args()

    if args.self_test:

        run_tests()

    else:

        main()
