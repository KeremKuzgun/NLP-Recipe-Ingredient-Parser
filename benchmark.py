import gc
import json
import math
import platform
import statistics
import sys
import time

from pathlib import Path
from importlib.metadata import version

import pandas as pd
import spacy

from evaluate import (
    get_regex_prediction,
    get_spacy_prediction
)

from inference_v2 import (
    analyze_v2,
    preprocess_v2,
    postprocess_v2
)

from analysis_service import (
    analyze_v1,
    analyze_ingredient_line
)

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

RESULTS_DIR = BASE / "results" / "benchmark"

SAMPLE_SIZE = 1000
WARMUP_SIZE = 30
REPEATS = 3
RANDOM_SEED = 42


# =====================================
# 2. TEKIL ALGORITMALAR
# =====================================

def regex_v1(text):

    return get_regex_prediction(text)


def regex_v2(text):

    pre = preprocess_v2(text)

    prediction = get_regex_prediction(
        pre["normalized_input"]
    )

    return postprocess_v2(
        prediction,
        pre["compound_metadata"]
    )


def spacy_v1(text, nlp):

    doc = nlp(text)

    return get_spacy_prediction(doc)[0]


def spacy_v2(text, nlp):

    pre = preprocess_v2(text)

    doc = nlp(
        pre["normalized_input"]
    )

    prediction = get_spacy_prediction(
        doc
    )[0]

    return postprocess_v2(
        prediction,
        pre["compound_metadata"]
    )


# =====================================
# 3. DENEY KONFIGURASYONLARI
# =====================================

def create_methods(nlp):

    return {

        "Regex_V1":
            regex_v1,

        "Regex_V2":
            regex_v2,

        "spaCy_V1":
            lambda text: spacy_v1(text, nlp),

        "spaCy_V2":
            lambda text: spacy_v2(text, nlp),

        "Combined_V1":
            lambda text: analyze_v1(text, nlp),

        "Combined_V2":
            lambda text: analyze_v2(text, nlp),

        "Combined_Plus":
            lambda text: analyze_ingredient_line(
                text, nlp, version="V2"
            )
    }


# =====================================
# 4. PIPELINE UYUMLULUGU
# =====================================

def verify_predictions(methods, texts):

    for text in texts:

        for ver in ("V1", "V2"):

            combined = methods[
                f"Combined_{ver}"
            ](text)

            regex = methods[
                f"Regex_{ver}"
            ](text)

            spacy_result = methods[
                f"spaCy_{ver}"
            ](text)

            if (
                combined["regex"] != regex
                or combined["spacy"] != spacy_result
            ):

                raise RuntimeError(
                    f"Tahmin uyumsuzlugu: {ver}"
                )

    print("Pipeline uyumlulugu: PASS")


# =====================================
# 5. GECIKME OLCUMU
# =====================================

def percentile(values, fraction):

    ordered = sorted(values)

    index = max(
        0,
        math.ceil(
            len(ordered) * fraction
        ) - 1
    )

    return ordered[index]


def measure(function, texts):

    gc.collect()

    durations = []

    rejected = 0

    review = 0

    total_start = time.perf_counter_ns()

    for text in texts:

        start = time.perf_counter_ns()

        result = function(text)

        end = time.perf_counter_ns()

        durations.append(
            (end - start) / 1_000_000
        )

        if "valid" in result:

            rejected += int(
                not result["valid"]
            )

            review += int(
                result.get(
                    "requires_review", False
                )
            )

    elapsed = (
        time.perf_counter_ns()
        - total_start
    ) / 1_000_000_000

    return durations, elapsed, rejected, review


def summarize(method, durations, elapsed):

    total = len(durations)

    return {

        "method": method,

        "total_predictions": total,

        "mean_ms":
            statistics.mean(durations),

        "median_ms":
            statistics.median(durations),

        "p95_ms":
            percentile(durations, 0.95),

        "p99_ms":
            percentile(durations, 0.99),

        "min_ms":
            min(durations),

        "max_ms":
            max(durations),

        "std_ms":
            statistics.pstdev(durations),

        "total_seconds": elapsed,

        "rows_per_second":
            total / elapsed
    }


# =====================================
# 6. ANA PROGRAM
# =====================================

def main():

    print("=== NLP PERFORMANS BENCHMARK ===")

    if RESULTS_DIR.exists():

        raise SystemExit(
            "Benchmark sonuc klasoru zaten mevcut. "
            "Uzerine yazilmadi."
        )

    manifest = verify_manifest()

    dataset_hash = file_hash(DATA_PATH)

    df = pd.read_csv(
        DATA_PATH,
        keep_default_na=False
    )

    sample = df.sample(
        n=SAMPLE_SIZE,
        random_state=RANDOM_SEED
    )

    texts = sample["input"].tolist()

    print("Veri kumesi: val.csv")
    print("Ornek sayisi:", len(texts))
    print("Tekrar sayisi:", REPEATS)

    # Model yukleme suresini ayri olc.

    print("\nModel yukleniyor...")

    load_start = time.perf_counter()

    nlp = spacy.load(MODEL_PATH)

    load_seconds = (
        time.perf_counter() - load_start
    )

    print(
        "Model yukleme suresi:",
        round(load_seconds, 4),
        "saniye"
    )

    methods = create_methods(nlp)

    verify_predictions(
        methods,
        texts[:WARMUP_SIZE]
    )

    # =================================
    # ISINMA
    # =================================

    print("\n=== ISINMA ===")

    for name, function in methods.items():

        for text in texts[:WARMUP_SIZE]:

            function(text)

        print("PASS |", name)

    # =================================
    # TEKRARLI OLCUMLER
    # =================================

    durations = {
        name: []
        for name in methods
    }

    elapsed = {
        name: 0.0
        for name in methods
    }

    run_rows = []

    latency_rows = []

    names = list(methods)

    print("\n=== BENCHMARK TESTLERI ===")

    for repeat in range(REPEATS):

        # Calistirma sirasini degistirerek
        # sira etkisini azalt.

        offset = repeat * 3 % len(names)

        order = (
            names[offset:] + names[:offset]
        )

        for name in order:

            times, seconds, rejected, review = measure(
                methods[name],
                texts
            )

            durations[name].extend(times)

            elapsed[name] += seconds

            row = summarize(
                name,
                times,
                seconds
            )

            row.update({

                "repeat": repeat + 1,

                "rejected": rejected,

                "requires_review": review
            })

            run_rows.append(row)

            for i, ms in enumerate(times, 1):

                latency_rows.append({

                    "method": name,

                    "repeat": repeat + 1,

                    "sample_id": i,

                    "latency_ms": ms
                })

            print(

                f"Tekrar {repeat + 1}/{REPEATS}"
                f" | {name}"
                f" | Ortalama: {row['mean_ms']:.4f} ms"
                f" | Hiz: {row['rows_per_second']:.2f} satir/sn",

                flush=True
            )

    # =================================
    # GENEL METRIKLER
    # =================================

    summary = pd.DataFrame([

        summarize(
            name,
            durations[name],
            elapsed[name]
        )

        for name in names
    ])

    runs = pd.DataFrame(run_rows)

    latencies = pd.DataFrame(latency_rows)

    summary["rejected"] = summary["method"].map(
        runs.groupby("method")["rejected"].sum()
    )

    summary["requires_review"] = summary["method"].map(
        runs.groupby("method")["requires_review"].sum()
    )

    # Dosya butunlugunu tekrar kontrol et.

    verify_manifest()

    if file_hash(DATA_PATH) != dataset_hash:

        raise SystemExit(
            "Veri dosyasi deney sirasinda degisti."
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    summary.to_csv(

        RESULTS_DIR / "benchmark_summary.csv",

        index=False,
        encoding="utf-8-sig"
    )

    runs.to_csv(

        RESULTS_DIR / "benchmark_repeats.csv",

        index=False,
        encoding="utf-8-sig"
    )

    latencies.to_csv(

        RESULTS_DIR / "benchmark_latencies.csv",

        index=False,
        encoding="utf-8-sig"
    )

    pd.DataFrame({

        "sample_id": range(1, len(texts) + 1),

        "validation_row_index": sample.index,

        "input": texts

    }).to_csv(

        RESULTS_DIR / "benchmark_samples.csv",

        index=False,
        encoding="utf-8-sig"
    )

    report = {

        "python": sys.version.split()[0],

        "platform": platform.platform(),

        "processor": platform.processor(),

        "packages": {

            name: version(name)

            for name in ("spacy", "pandas")
        },

        "dataset": "val.csv",

        "dataset_sha256": dataset_hash,

        "sample_size": SAMPLE_SIZE,

        "random_seed": RANDOM_SEED,

        "warmup_size": WARMUP_SIZE,

        "repeats": REPEATS,

        "model_load_seconds": load_seconds,

        "model_pipeline": nlp.pipe_names,

        "total_predictions":
            len(names) * SAMPLE_SIZE * REPEATS,

        "frozen_file_count":
            len(manifest["file_hashes"]),

        "frozen_files_unchanged": True,

        "limitations": [

            "Single machine benchmark.",

            "Sequential inference, no batching.",

            "Model loading excluded from row latency.",

            "Model loading time is not a cold-start benchmark.",

            "Combined systems perform additional work.",

            "Plus may reject inputs before model inference."
        ]
    }

    (
        RESULTS_DIR / "benchmark_report.json"
    ).write_text(

        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),

        encoding="utf-8"
    )

    # =================================
    # TERMINAL OZETI
    # =================================

    print("\n=== PERFORMANS KARSILASTIRMASI ===")

    print(

        summary[[

            "method",

            "mean_ms",

            "median_ms",

            "p95_ms",

            "p99_ms",

            "rows_per_second",

            "total_seconds"

        ]].round(4).to_string(index=False)
    )

    print("\n=== PLUS GIRDI KONTROLLERI ===")

    print(

        summary.loc[

            summary["method"] == "Combined_Plus",

            [
                "method",
                "total_predictions",
                "rejected",
                "requires_review"
            ]

        ].to_string(index=False)
    )

    print("\n=== GENEL OZET ===")

    print("Ornek sayisi:", SAMPLE_SIZE)

    print("Tekrar sayisi:", REPEATS)

    print("Konfigurasyon:", len(names))

    print(
        "Toplam olculen tahmin:",
        len(names) * SAMPLE_SIZE * REPEATS
    )

    print(
        "Model yukleme suresi:",
        round(load_seconds, 4),
        "saniye"
    )

    print("Dosya butunlugu: PASS")

    print("Sonuc klasoru:", RESULTS_DIR)

    print("\nBENCHMARK TAMAMLANDI.")


if __name__ == "__main__":

    main()
