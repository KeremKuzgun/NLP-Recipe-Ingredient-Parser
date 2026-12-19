import json
import time

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import spacy

from evaluate import (
    FIELDS,
    get_gold,
    get_regex_prediction,
    get_spacy_prediction,
    values_equal,
    update_counts,
    calculate_metrics
)

from inference_v2 import (
    analyze_v1,
    analyze_v2,
    preprocess_v2,
    postprocess_v2
)

from quantity_normalization import normalize_quantity
from unit_normalization import normalize_units
from package_normalization import normalize_packages

from compound_unit_normalization import (
    normalize_compound_units,
    restore_compound_unit
)

from ingredient_normalization import normalize_prediction

from build_independent_test import (
    verify_manifest,
    file_hash
)


# =====================================
# 1. DENEY AYARLARI
# =====================================

BASE = Path(__file__).resolve().parent

DATA_PATH = BASE / "data" / "val.csv"

MODEL_PATH = BASE / "models" / "model-best"

RESULTS_DIR = BASE / "results" / "ablation"

LAYERS = (
    "quantity",
    "unit",
    "package",
    "compound",
    "ingredient"
)

VARIANTS = {
    "V1": frozenset(),
    "V2_full": frozenset(LAYERS)
}

VARIANTS.update({

    f"without_{layer}":
        frozenset(LAYERS) - {layer}

    for layer in LAYERS
})

METHODS = ("regex", "spacy")


# =====================================
# 2. KATMAN SECIMLI ON ISLEME
# =====================================

def prepare(text, active):

    metadata = None

    if "quantity" in active:
        text = normalize_quantity(text)

    if "unit" in active:
        text = normalize_units(text)

    if "package" in active:
        text, _ = normalize_packages(text)

    if "compound" in active:

        text, metadata = (
            normalize_compound_units(text)
        )

    return text, metadata


# =====================================
# 3. KATMAN SECIMLI SON ISLEME
# =====================================

def finish(prediction, metadata, active):

    result = prediction.copy()

    if "compound" in active:

        result = restore_compound_unit(
            result,
            metadata
        )

    if "ingredient" in active:

        result = normalize_prediction(
            result
        )

    return result


def new_counts():

    return dict(
        tp=0,
        fp=0,
        fn=0,
        tn=0
    )


# =====================================
# 4. ORIJINAL PIPELINE UYUMLULUGU
# =====================================

def check_pipeline(nlp, texts):

    for text in texts:

        for version, reference in [

            ("V1", analyze_v1),

            ("V2_full", analyze_v2)

        ]:

            active = VARIANTS[version]

            normalized, metadata = prepare(
                text,
                active
            )

            doc = next(
                nlp.pipe(
                    [normalized],
                    batch_size=128
                )
            )

            raw = {

                "regex":
                    get_regex_prediction(normalized),

                "spacy":
                    get_spacy_prediction(doc)[0]
            }

            expected = reference(
                text,
                nlp
            )

            for method in METHODS:

                actual = finish(
                    raw[method],
                    metadata,
                    active
                )

                if actual != expected[method]:

                    raise RuntimeError(

                        f"Pipeline uyumsuz: "
                        f"{version} / {method} / {text}"
                    )


# =====================================
# 5. TEK DENEYI DEGERLENDIR
# =====================================

def evaluate_variant(
    name,
    active,
    texts,
    golds,
    nlp
):

    prepared = [

        prepare(text, active)

        for text in texts
    ]

    counts = {

        method: {

            field: new_counts()

            for field in FIELDS
        }

        for method in METHODS
    }

    exact = {
        method: []
        for method in METHODS
    }

    docs = nlp.pipe(

        (item[0] for item in prepared),

        batch_size=128
    )

    for text, gold, (normalized, metadata), doc in zip(

        texts,
        golds,
        prepared,
        docs,
        strict=True
    ):

        # Tam V2 ile orijinal on islemenin
        # birebir uyumlu oldugunu dogrula.

        if name == "V2_full":

            reference = preprocess_v2(text)

            expected = (

                reference["normalized_input"],

                reference["compound_metadata"]
            )

            if (normalized, metadata) != expected:

                raise RuntimeError(
                    "V2 on isleme uyumsuz."
                )

        raw = {

            "regex":
                get_regex_prediction(normalized),

            "spacy":
                get_spacy_prediction(doc)[0]
        }

        for method in METHODS:

            pred = finish(
                raw[method],
                metadata,
                active
            )

            if name == "V2_full":

                expected = postprocess_v2(
                    raw[method],
                    metadata
                )

                if pred != expected:

                    raise RuntimeError(
                        "V2 son isleme uyumsuz."
                    )

            correct = []

            for field in FIELDS:

                actual = pred[field]

                expected = gold[field]

                correct.append(

                    values_equal(
                        field,
                        expected,
                        actual
                    )
                )

                update_counts(

                    counts[method][field],

                    field,

                    expected,

                    actual
                )

            exact[method].append(
                all(correct)
            )

    # Alan bazli metrikler.

    rows = []

    for method in METHODS:

        micro = new_counts()

        scores = []

        for field in FIELDS:

            c = counts[method][field]

            score = calculate_metrics(c)

            scores.append(score)

            rows.append(dict(

                variant=name,

                method=method,

                field=field,

                **c,

                **score
            ))

            for key in micro:

                micro[key] += c[key]

        rows.append(dict(

            variant=name,

            method=method,

            field="MICRO",

            **micro,

            **calculate_metrics(micro)
        ))

        macro = {

            key: sum(
                score[key] for score in scores
            ) / len(scores)

            for key in scores[0]
        }

        rows.append(dict(

            variant=name,

            method=method,

            field="MACRO",

            **macro
        ))

    return rows, exact


# =====================================
# 6. KATKI ANALIZI
# =====================================

def contribution_table(metrics, exact):

    rows = []

    lookup = metrics.set_index(

        ["variant", "method", "field"]

    )["f1_pct"]

    for layer in LAYERS:

        variant = f"without_{layer}"

        for method in METHODS:

            full = exact["V2_full"][method]

            reduced = exact[variant][method]

            n = len(full)

            row = dict(
                layer=layer,
                method=method
            )

            for field in FIELDS + [
                "MICRO",
                "MACRO"
            ]:

                full_score = lookup.loc[
                    "V2_full", method, field
                ]

                reduced_score = lookup.loc[
                    variant, method, field
                ]

                row[f"{field}_delta_pp"] = (
                    full_score - reduced_score
                )

            row["full_only_correct"] = sum(

                a and not b

                for a, b in zip(
                    full,
                    reduced,
                    strict=True
                )
            )

            row["without_only_correct"] = sum(

                b and not a

                for a, b in zip(
                    full,
                    reduced,
                    strict=True
                )
            )

            row["exact_delta_pp"] = (

                100 * (sum(full) - sum(reduced))
                / n
            )

            rows.append(row)

    return pd.DataFrame(rows)


# =====================================
# 7. ANA PROGRAM
# =====================================

def main():

    start = time.perf_counter()

    print("=== ABLATION STUDY ===")

    if RESULTS_DIR.exists():

        raise SystemExit(
            "Ablation sonuc klasoru zaten mevcut."
        )

    manifest = verify_manifest()

    dataset_hash = file_hash(DATA_PATH)

    df = pd.read_csv(
        DATA_PATH,
        keep_default_na=False
    )

    if len(df) != 7935:

        raise SystemExit(
            "Dogrulama veri seti boyutu uyumsuz."
        )

    texts = df["input"].tolist()

    golds = [

        get_gold(SimpleNamespace(**row))

        for row in df.to_dict("records")
    ]

    print("Veri kumesi: val.csv")

    print("Ornek sayisi:", len(texts))

    print("Deney konfigurasyonu:", len(VARIANTS))

    print("Yontem sayisi:", len(METHODS))

    print("\nModel yukleniyor...")

    nlp = spacy.load(MODEL_PATH)

    # Sabit tohumla secilen 30 ornekte
    # orijinal V1 ve V2 uyumlulugunu kontrol et.

    sample = df.sample(
        n=30,
        random_state=42
    )["input"].tolist()

    check_pipeline(nlp, sample)

    print("Pipeline uyumlulugu: PASS")

    metric_rows = []

    exact = {}

    print("\n=== DENEYLER ===")

    for i, (name, active) in enumerate(
        VARIANTS.items(),
        1
    ):

        print(
            f"{i}/{len(VARIANTS)} | {name}",
            flush=True
        )

        rows, matches = evaluate_variant(

            name,

            active,

            texts,

            golds,

            nlp
        )

        metric_rows.extend(rows)

        exact[name] = matches

        print("Tamamlandi.", flush=True)

    metrics = pd.DataFrame(metric_rows)

    contributions = contribution_table(
        metrics,
        exact
    )

    exact_rows = []

    for variant, methods in exact.items():

        for method, matches in methods.items():

            exact_rows.append({

                "variant": variant,

                "method": method,

                "correct_rows": sum(matches),

                "total_rows": len(matches),

                "exact_match_pct":
                    100 * sum(matches) / len(matches)
            })

    exact_df = pd.DataFrame(exact_rows)

    micro_table = metrics[

        metrics["field"] == "MICRO"

    ].pivot(

        index="variant",

        columns="method",

        values="f1_pct"

    ).reindex(list(VARIANTS))

    # Deney bittikten sonra model ve
    # veri dosyalarinin butunlugunu dogrula.

    verify_manifest()

    if file_hash(DATA_PATH) != dataset_hash:

        raise SystemExit(
            "Dogrulama verisi deney sirasinda degisti."
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    outputs = {

        "ablation_metrics.csv": metrics,

        "ablation_exact_match.csv": exact_df,

        "ablation_contributions.csv": contributions,

        "ablation_micro_f1.csv":
            micro_table.reset_index()
    }

    for filename, frame in outputs.items():

        frame.to_csv(

            RESULTS_DIR / filename,

            index=False,

            encoding="utf-8-sig"
        )

    report = {

        "dataset": "val.csv",

        "dataset_sha256": dataset_hash,

        "dataset_size": len(texts),

        "configurations": len(VARIANTS),

        "variants": {

            name: sorted(active)

            for name, active in VARIANTS.items()
        },

        "frozen_file_count":
            len(manifest["file_hashes"]),

        "frozen_files_unchanged": True,

        "evaluation_script_sha256":
            file_hash(Path(__file__)),

        "limitations": [

            "Validation set used, not independent test.",

            "Leave-one-out effects depend on other layers.",

            "No retraining performed.",

            "Plus enrichment layers are not evaluated."
        ]
    }

    (
        RESULTS_DIR / "ablation_report.json"
    ).write_text(

        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),

        encoding="utf-8"
    )

    print("\n=== MICRO F1 KARSILASTIRMASI ===")

    print(
        micro_table.round(4).to_string()
    )

    print("\n=== KATMAN KATKILARI ===")

    print(

        contributions.round(4).to_string(
            index=False
        )
    )

    print("\n=== EXACT MATCH ===")

    print(
        exact_df.round(4).to_string(
            index=False
        )
    )

    print("\n=== GENEL OZET ===")

    print("Ornek sayisi:", len(texts))

    print("Deney konfigurasyonu:", len(VARIANTS))

    print(
        "Toplam sistem tahmini:",
        len(texts) * len(VARIANTS) * len(METHODS)
    )

    print("Pipeline uyumlulugu: PASS")

    print("Dosya butunlugu: PASS")

    print(
        "Toplam sure:",
        round(time.perf_counter() - start, 2),
        "saniye"
    )

    print("Sonuc klasoru:", RESULTS_DIR)

    print("\nABLATION STUDY TAMAMLANDI.")


if __name__ == "__main__":

    main()
