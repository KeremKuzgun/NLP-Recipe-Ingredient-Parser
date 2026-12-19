
import argparse
import json
import time

from pathlib import Path
from collections import Counter

from analysis_service import analyze_ingredient_line


# =====================================
# 1. AYARLAR
# =====================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "model-best"

MAX_BATCH_ROWS = 1000

MAX_BATCH_CHARACTERS = 500_000

VALID_VERSIONS = ("V1", "V2")


# =====================================
# 2. TOPLU GIRDI DOGRULAMA
# =====================================

def prepare_batch(text):

    if not isinstance(text, str):

        raise TypeError(
            "Toplu girdi metin olmali."
        )

    if len(text) > MAX_BATCH_CHARACTERS:

        raise ValueError(
            "Toplu girdi karakter sinirini asti."
        )

    # Windows satir sonlarini destekle.
    # Diger kontrol karakterlerini gizleme.

    normalized = text.replace(
        "\r\n", "\n"
    )

    lines = normalized.split("\n")

    if len(lines) > MAX_BATCH_ROWS:

        raise ValueError(
            f"En fazla {MAX_BATCH_ROWS} "
            "satir analiz edilebilir."
        )

    return lines


# =====================================
# 3. SONUC DURUMUNU BELIRLE
# =====================================

def classify_result(result):

    if not result["valid"]:

        return "invalid"

    if result["requires_review"]:

        return "review"

    structure = result.get("structure")

    if structure and (
        structure["structure"]
        != "single_or_unresolved"
    ):

        return "complex"

    return "success"


# =====================================
# 4. TOPLU MALZEME ANALIZI
# =====================================

def analyze_batch(text, nlp, version="V2"):

    if version not in VALID_VERSIONS:

        raise ValueError(
            "Version V1 veya V2 olmali."
        )

    lines = prepare_batch(text)

    start = time.perf_counter()

    rows = []

    statuses = Counter()

    for line_number, line in enumerate(
        lines, 1
    ):

        # Bos satirlari sakla fakat
        # NLP modeline gonderme.

        if not line.strip(" "):

            rows.append({

                "line_number": line_number,

                "input": line,

                "status": "skipped",

                "analysis": None
            })

            statuses["skipped"] += 1

            continue

        # Mevcut merkezi servis kullanilir.
        # Normalizasyon tekrar yazilmaz.

        analysis = analyze_ingredient_line(

            line,

            nlp,

            version=version
        )

        status = classify_result(
            analysis
        )

        statuses[status] += 1

        rows.append({

            "line_number": line_number,

            "input": line,

            "status": status,

            "analysis": analysis
        })

    elapsed = (
        time.perf_counter() - start
    )

    accepted = (

        statuses["success"]

        + statuses["review"]

        + statuses["complex"]
    )

    submitted = (
        len(lines) - statuses["skipped"]
    )

    summary = {

        "total_lines": len(lines),

        "submitted": submitted,

        "accepted": accepted,

        "successful": statuses["success"],

        "requires_review": statuses["review"],

        "complex": statuses["complex"],

        "invalid": statuses["invalid"],

        "skipped": statuses["skipped"],

        "acceptance_pct": (

            accepted / submitted * 100

            if submitted else 0.0
        ),

        "duration_seconds": elapsed,

        "rows_per_second": (

            submitted / elapsed

            if elapsed > 0 else 0.0
        )
    }

    return {

        "version": version,

        "summary": summary,

        "rows": rows
    }


# =====================================
# 5. TERMINAL CIKTISI
# =====================================

def print_batch_result(result):

    print("\n=== TOPLU ANALIZ SONUCLARI ===")

    labels = {

        "success": "BASARILI",

        "review": "INCELEME GEREKLI",

        "complex": "KARMASIK YAPI",

        "invalid": "GECERSIZ",

        "skipped": "ATLANDI"
    }

    for row in result["rows"]:

        print("\nSatir:", row["line_number"])

        print("Girdi:", repr(row["input"]))

        print(
            "Durum:",
            labels[row["status"]]
        )

        analysis = row["analysis"]

        if analysis is None:
            continue

        if not analysis["valid"]:

            print(
                "Hatalar:",
                analysis["errors"]
            )

            continue

        prediction = analysis["prediction"]

        print("Regex:", prediction["regex"])

        print("spaCy:", prediction["spacy"])

        print(
            "Yapi:",
            analysis["structure"]["structure"]
        )

        if analysis["details"]:

            for method, detail in (
                analysis["details"].items()
            ):

                print(

                    method,

                    "| Malzeme:",

                    detail["ingredient_identity"],

                    "| Hazirlama:",

                    detail["preparation"]
                )

    print("\n=== TOPLU ANALIZ OZETI ===")

    for key, value in result["summary"].items():

        if isinstance(value, float):

            value = round(value, 4)

        print(key, ":", value)


# =====================================
# 6. OTOMATIK TESTLER
# =====================================

def run_tests(nlp):

    class CountingModel:

        def __init__(self, model):

            self.model = model
            self.calls = 0

        def __call__(self, text):

            self.calls += 1

            return self.model(text)

    model = CountingModel(nlp)

    checks = []

    def check(label, condition):

        checks.append(bool(condition))

        print(

            f"{'PASS' if condition else 'FAIL'}"
            f" | {label}"
        )

    print("=== TOPLU ANALIZ TESTLERI ===")

    # Gecerli, gecersiz, bos ve
    # tekrarlanan girdiler.

    text = "\n".join([

        "1 cup milk",

        "",

        "1/0 cup milk",

        "3 eggs",

        "1 cup milk",

        "1 cup milk or oat milk",

        "1 cup milk ([)]"
    ])

    result = analyze_batch(text, model)

    summary = result["summary"]

    rows = result["rows"]

    check(

        "Toplam satir sayisi",

        summary["total_lines"] == 7
    )

    check(

        "Gecerli girdi sayisi",

        summary["accepted"] == 4
    )

    check(

        "Gecersiz girdi sayisi",

        summary["invalid"] == 2
    )

    check(

        "Bos satir sayisi",

        summary["skipped"] == 1
    )

    check(

        "Model cagri sayisi",

        model.calls == 4
    )

    check(

        "Orijinal satir sirasi",

        [r["line_number"] for r in rows]

        == list(range(1, 8))
    )

    check(

        "Orijinal girdiler korundu",

        [r["input"] for r in rows]

        == text.split("\n")
    )

    check(

        "Tekrarlanan girdiler korundu",

        rows[0]["input"] == rows[4]["input"]

        and rows[0]["analysis"]["prediction"]

        == rows[4]["analysis"]["prediction"]
    )

    check(

        "Gecersiz satirdan sonra devam",

        rows[2]["status"] == "invalid"

        and rows[3]["analysis"]["valid"]
    )

    check(

        "Alternatif malzeme destegi",

        rows[5]["analysis"]["structure"]["structure"]

        == "alternatives"
    )

    check(

        "Alternatif durum sinifi",

        rows[5]["status"] == "complex"
    )

    check(

        "Durum sayaclari tutarli",

        sum(

            summary[key]

            for key in (

                "successful",

                "requires_review",

                "complex",

                "invalid",

                "skipped"
            )

        ) == summary["total_lines"]
    )

    # Tekil analiz ile ayni sonuc.

    direct = analyze_ingredient_line(
        "1 cup milk",
        nlp
    )

    check(

        "Tekil ve toplu analiz uyumu",

        rows[0]["analysis"] == direct
    )

    # Windows satir sonlari.

    windows = analyze_batch(

        "1 cup milk\r\n3 eggs",

        model
    )

    check(

        "Windows CRLF destegi",

        windows["summary"]["accepted"] == 2
    )

    # V1 surumu.

    v1 = analyze_batch(

        "1 / 2 cup milk",

        model,

        version="V1"
    )

    check(

        "V1 orijinal girdi korundu",

        v1["rows"][0]["analysis"]["parser_input"]

        == "1 / 2 cup milk"
    )

    # Bos toplu girdi.

    before = model.calls

    empty = analyze_batch("", model)

    check(

        "Bos girdide model calismiyor",

        empty["summary"]["submitted"] == 0

        and model.calls == before
    )

    check(

        "Bos girdide sifira bolme yok",

        empty["summary"]["acceptance_pct"] == 0
    )

    # Tek satir uzunluk siniri.

    long_line = analyze_batch(

        "1 cup milk " + "a" * 600,

        model
    )

    check(

        "Uzun satir reddedildi",

        long_line["summary"]["invalid"] == 1

        and model.calls == before
    )

    # Kontrol karakteri korunmali
    # ve guvenlik katmaninda reddedilmeli.

    control = analyze_batch(

        "1 cup milk\t",

        model
    )

    check(

        "Kontrol karakteri reddedildi",

        control["summary"]["invalid"] == 1

        and model.calls == before
    )

    # Tam 1000 satirlik sinir.

    check(

        "1000 satir siniri kabul",

        len(
            prepare_batch(
                "\n".join(["salt"] * 1000)
            )
        ) == 1000
    )

    # Hatali toplu girdiler.

    invalid_batches = [

        (
            "Satir siniri",
            "\n".join(["salt"] * 1001),
            "V2",
            ValueError
        ),

        (
            "Karakter siniri",
            "x" * 500_001,
            "V2",
            ValueError
        ),

        (
            "Gecersiz veri tipi",
            None,
            "V2",
            TypeError
        ),

        (
            "Gecersiz surum",
            "1 cup milk",
            "V3",
            ValueError
        )
    ]

    for label, text, version, error_type in (
        invalid_batches
    ):

        before = model.calls

        rejected = False

        try:

            analyze_batch(

                text,

                model,

                version
            )

        except error_type:

            rejected = True

        check(

            label,

            rejected and model.calls == before
        )

    # CSV/JSON entegrasyonuna hazirlik.

    check(

        "JSON serilestirme",

        isinstance(

            json.dumps(

                result,

                ensure_ascii=False,

                allow_nan=False
            ),

            str
        )
    )

    print("\n=== GENEL TEST SONUCLARI ===")

    print("Toplam:", len(checks))

    print("Basarili:", sum(checks))

    print(
        "Basarisiz:",
        len(checks) - sum(checks)
    )

    if not all(checks):

        raise SystemExit(1)

    print("\nTUM TESTLER BASARILI.")


# =====================================
# 7. ORNEK TOPLU TARIF
# =====================================

DEMO_RECIPE = """2 cups flour
3 large eggs
250 ml milk
50 g melted butter
1/2 teaspoon salt
1 teaspoon baking powder
3 tablespoons sugar
1/0 cup sugar
1 cup milk or oat milk
2 cups peeled and chopped potatoes
"""


# =====================================
# 8. ANA PROGRAM
# =====================================

def main():

    import spacy

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--demo",
        action="store_true"
    )

    parser.add_argument(
        "--unit-only",
        action="store_true"
    )

    args = parser.parse_args()

    nlp = (

        spacy.blank("en")

        if args.unit_only

        else spacy.load(MODEL_PATH)
    )

    if args.demo:

        result = analyze_batch(
            DEMO_RECIPE,
            nlp
        )

        print_batch_result(result)

    else:

        run_tests(nlp)


if __name__ == "__main__":

    main()
