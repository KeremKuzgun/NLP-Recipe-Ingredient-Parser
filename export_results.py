import csv
import io
import json
import math
import unicodedata

from pathlib import Path

from analysis_service import analyze_ingredient_line

from batch_analysis import (
    analyze_batch,
    classify_result
)


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "model-best"

SAMPLE_DIR = BASE_DIR / "tests" / "export_samples"

SCHEMA_VERSION = "1.0"

METHODS = ("regex", "spacy")


# =====================================
# 1. JSON YARDIMCI FONKSIYONU
# =====================================

def json_text(value):

    return json.dumps(

        value,

        ensure_ascii=True,

        allow_nan=False
    )


# =====================================
# 2. CSV INJECTION KORUMASI
# =====================================

def safe_csv_cell(value):

    if value is None:
        return ""

    if isinstance(value, (int, float)):

        if isinstance(value, float):

            if not math.isfinite(value):
                return ""

        return value

    text = str(value)

    # Unicode ve gorunmez karakterlerle
    # gizlenmis formul baslangiclarini kontrol et.

    probe = unicodedata.normalize(
        "NFKC", text
    )

    probe = "".join(

        char

        for char in probe

        if unicodedata.category(char)
        not in {"Cf", "Cc", "Cs"}
    ).lstrip()

    dangerous = (

        probe.startswith(
            ("=", "+", "-", "@")
        )

        or text.startswith(
            ("\t", "\r", "\n")
        )
    )

    # Kontrol karakterlerini gorunur yap.

    cleaned = "".join(

        f"\\u{ord(char):04x}"

        if unicodedata.category(char)
        in {"Cc", "Cf", "Cs"}

        else char

        for char in text
    )

    if dangerous:

        cleaned = "'" + cleaned

    return cleaned


# =====================================
# 3. TEKLI VE TOPLU SONUC UYUMU
# =====================================

def get_export_rows(result):

    if "rows" in result:

        return result["rows"]

    # Tekli analiz sonucunu ayni
    # satir yapisina donustur.

    return [{

        "line_number": 1,

        "input": result["original_input"],

        "status": classify_result(result),

        "analysis": result
    }]


# =====================================
# 4. MIKTAR VE ARALIK CIKARMA
# =====================================

def split_amount(amount):

    if isinstance(amount, (list, tuple)):

        if len(amount) == 2:

            return amount[0], amount[1]

    return None, None


# =====================================
# 5. CSV SATIRINI HAZIRLA
# =====================================

def flatten_row(row):

    analysis = row.get("analysis") or {}

    prediction = (
        analysis.get("prediction") or {}
    )

    structure = (
        analysis.get("structure") or {}
    )

    details = (
        analysis.get("details") or {}
    )

    record = {

        "line_number": row["line_number"],

        "original_input": row["input"],

        "status": row["status"],

        "version": analysis.get("version"),

        "valid": analysis.get("valid"),

        "requires_review":
            analysis.get("requires_review"),

        "normalized_input":
            prediction.get("normalized_input"),

        "structure":
            structure.get("structure"),

        "segments":
            json_text(
                structure.get("segments", [])
            ),

        "shared_measurement":
            structure.get("shared_measurement"),

        "extra_usage":
            structure.get("extra_usage"),

        "package_size":
            prediction.get("package_size"),

        "compound_metadata":
            json_text(
                prediction.get("compound_metadata")
            ),

        "detail_status":
            analysis.get("detail_status"),

        "errors":
            json_text(
                analysis.get("errors", [])
            ),

        "warnings":
            json_text(
                analysis.get("warnings", [])
            )
    }

    # Regex ve spaCy tahminlerini ayri sakla.

    for method in METHODS:

        pred = prediction.get(method) or {}

        detail = details.get(method) or {}

        amount = pred.get("MIKTAR")

        qty, range_end = split_amount(amount)

        record.update({

            f"{method}_quantity": qty,

            f"{method}_range_end": range_end,

            f"{method}_amount_raw":
                json_text(amount),

            f"{method}_unit":
                pred.get("BIRIM"),

            f"{method}_ingredient":
                pred.get("MALZEME"),

            f"{method}_ingredient_identity":
                detail.get("ingredient_identity"),

            f"{method}_restored_qualifier":
                detail.get("restored_qualifier"),

            f"{method}_qualifier_status":
                detail.get("qualifier_status"),

            f"{method}_preparation":
                json_text(
                    detail.get("preparation")
                ),

            f"{method}_preparation_status":
                detail.get("preparation_status"),

            f"{method}_ingredient_phrase":
                detail.get("ingredient_phrase")
        })

    return record


# =====================================
# 6. CSV DISA AKTARMA
# =====================================

def export_csv(result):

    rows = get_export_rows(result)

    records = [
        flatten_row(row)
        for row in rows
    ]

    # Bos sonuc icin de sabit sutun yapisi.

    template = flatten_row({

        "line_number": None,

        "input": "",

        "status": "",

        "analysis": None
    })

    buffer = io.StringIO(newline="")

    writer = csv.DictWriter(

        buffer,

        fieldnames=list(template),

        quoting=csv.QUOTE_ALL,

        lineterminator="\r\n"
    )

    writer.writeheader()

    for record in records:

        writer.writerow({

            key: safe_csv_cell(value)

            for key, value in record.items()
        })

    # Excel Unicode uyumlulugu icin UTF-8 BOM.

    return buffer.getvalue().encode(
        "utf-8-sig"
    )


# =====================================
# 7. JSON DISA AKTARMA
# =====================================

def export_json(result):

    payload = {

        "schema_version": SCHEMA_VERSION,

        "analysis_type": (

            "batch"

            if "rows" in result

            else "single"
        ),

        "data": result
    }

    # Orijinal veri yapisini koru.
    # NaN ve Infinity gibi standart disi
    # JSON degerlerini kabul etme.

    return json.dumps(

        payload,

        ensure_ascii=True,

        allow_nan=False,

        indent=2

    ).encode("utf-8")


# =====================================
# 8. CSV TEST YARDIMCISI
# =====================================

def read_exported_csv(content):

    return list(

        csv.DictReader(

            io.StringIO(

                content.decode("utf-8-sig"),

                newline=""
            )
        )
    )


# =====================================
# 9. OTOMATIK TESTLER
# =====================================

def run_tests(nlp):

    checks = []

    def check(label, condition):

        checks.append(bool(condition))

        print(

            f"{'PASS' if condition else 'FAIL'}"
            f" | {label}"
        )

    print("=== DISA AKTARMA TESTLERI ===")

    single = analyze_ingredient_line(

        "1/2 cup melted butter",

        nlp
    )

    single_csv = export_csv(single)

    single_json = export_json(single)

    rows = read_exported_csv(single_csv)

    data = json.loads(single_json)

    check(

        "Tekli CSV satir sayisi",

        len(rows) == 1
    )

    check(

        "Tekli JSON turu",

        data["analysis_type"] == "single"
    )

    check(

        "Orijinal girdi korundu",

        rows[0]["original_input"]

        == "1/2 cup melted butter"
    )

    check(

        "Kesirli miktar korundu",

        float(rows[0]["regex_quantity"])

        == 0.5
    )

    check(

        "Olcu birimi korundu",

        rows[0]["regex_unit"] == "cup"
    )

    check(

        "Hazirlanma bilgisi korundu",

        json.loads(
            rows[0]["regex_preparation"]
        ) == ["melted"]
    )

    check(

        "UTF-8 BOM destegi",

        single_csv.startswith(
            b"\xef\xbb\xbf"
        )
    )

    check(

        "JSON sema surumu",

        data["schema_version"] == "1.0"
    )

    check(

        "JSON miktar dizisi",

        data["data"]["prediction"]["regex"]["MIKTAR"]

        == [0.5, None]
    )

    # =================================
    # TOPLU ANALIZ TESTLERI
    # =================================

    text = "\n".join([

        "2-4 cups flour",

        "",

        "1/0 cup milk",

        "1 cup milk or oat milk",

        "=2+3",

        "3 eggs",

        "1 cup jalapeño"
    ])

    batch = analyze_batch(text, nlp)

    batch_csv = export_csv(batch)

    batch_json = export_json(batch)

    rows = read_exported_csv(batch_csv)

    data = json.loads(batch_json)

    check(

        "Toplu CSV satir sayisi",

        len(rows) == 7
    )

    check(

        "Toplu JSON turu",

        data["analysis_type"] == "batch"
    )

    check(

        "Satir sirasi korundu",

        [int(row["line_number"]) for row in rows]

        == list(range(1, 8))
    )

    check(

        "Miktar araligi korundu",

        float(rows[0]["regex_quantity"]) == 2

        and float(rows[0]["regex_range_end"]) == 4
    )

    check(

        "Bos satir korundu",

        rows[1]["status"] == "skipped"
    )

    check(

        "Gecersiz satir korundu",

        rows[2]["status"] == "invalid"

        and bool(
            json.loads(rows[2]["errors"])
        )
    )

    check(

        "Alternatif yapi korundu",

        rows[3]["structure"] == "alternatives"

        and len(
            json.loads(rows[3]["segments"])
        ) == 2
    )

    check(

        "Birimsiz miktar korundu",

        rows[5]["regex_unit"] == ""

        and float(rows[5]["regex_quantity"]) == 3
    )

    check(

        "Unicode malzeme korundu",

        rows[6]["original_input"]

        == "1 cup jalapeño"
    )

    check(

        "JSON toplu analiz ozeti",

        data["data"]["summary"]

        == batch["summary"]
    )

    check(

        "CSV formul girdisi etkisizlestirildi",

        rows[4]["original_input"] == "'=2+3"
    )

    check(

        "JSON orijinal formul metni korundu",

        data["data"]["rows"][4]["input"]

        == "=2+3"
    )

    # =================================
    # CSV INJECTION TESTLERI
    # =================================

    dangerous_inputs = [

        "=1+1",

        "+1+1",

        "-1+1",

        "@SUM(1,2)",

        "   =1+1",

        "\t=1+1",

        "\r=1+1",

        "\n=1+1",

        "\u200b=1+1",

        "\ufeff=1+1",

        "＝1+1",

        "＋1+1"
    ]

    for index, text in enumerate(
        dangerous_inputs, 1
    ):

        check(

            f"CSV injection {index}",

            safe_csv_cell(text).startswith("'")
        )

    check(

        "Normal metin degismedi",

        safe_csv_cell("2 cups flour")

        == "2 cups flour"
    )

    check(

        "Sayisal alan metne donusturulmedi",

        safe_csv_cell(0.625) == 0.625
    )

    check(

        "Bos alan korundu",

        safe_csv_cell(None) == ""
    )

    check(

        "Kontrol karakteri guvenli gosterim",

        safe_csv_cell("milk\x00")

        == "milk\\u0000"
    )

    # Analiz sonuclari degistirilmemeli.

    before = export_json(batch)

    export_csv(batch)

    after = export_json(batch)

    check(

        "CSV islemi analiz verisini degistirmedi",

        before == after
    )

    # =================================
    # TEST SONUCLARI
    # =================================

    print("\n=== GENEL TEST SONUCLARI ===")

    print("Toplam:", len(checks))

    print("Basarili:", sum(checks))

    print(

        "Basarisiz:",

        len(checks) - sum(checks)
    )

    if not all(checks):

        raise SystemExit(1)

    # Sadece test klasorune ornek ciktilar yaz.

    SAMPLE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    files = {

        "single_analysis.csv": single_csv,

        "single_analysis.json": single_json,

        "batch_analysis.csv": batch_csv,

        "batch_analysis.json": batch_json
    }

    for name, content in files.items():

        (SAMPLE_DIR / name).write_bytes(
            content
        )

    print("\nOrnek cikti klasoru:", SAMPLE_DIR)

    print("Olusturulan dosya:", len(files))

    print("\nTUM TESTLER BASARILI.")


# =====================================
# 10. ANA PROGRAM
# =====================================

if __name__ == "__main__":

    import spacy

    nlp = spacy.load(MODEL_PATH)

    run_tests(nlp)
