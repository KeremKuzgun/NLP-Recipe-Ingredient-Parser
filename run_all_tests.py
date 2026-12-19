import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import time

from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
TESTS_DIR = BASE_DIR / "tests"
LOGS_DIR = TESTS_DIR / "logs"

TIMEOUT = 180


# =====================================
# 1. TEST GRUPLARI
# =====================================

TEST_SUITES = [

    (
        "Miktar normalizasyonu",
        ["quantity_normalization.py"]
    ),

    (
        "Birim normalizasyonu",
        [
            "-c",
            "from unit_normalization import "
            "run_normalization_tests; "
            "run_normalization_tests()"
        ]
    ),

    (
        "Paket normalizasyonu",
        [
            "-c",
            "from package_normalization import "
            "run_normalization_tests; "
            "run_normalization_tests()"
        ]
    ),

    (
        "Cok parcali birim normalizasyonu",
        [
            "-c",
            "from compound_unit_normalization import "
            "run_normalization_tests; "
            "run_normalization_tests()"
        ]
    ),

    (
        "Malzeme normalizasyonu",
        [
            "-c",
            "from ingredient_normalization import "
            "run_normalization_tests; "
            "run_normalization_tests()"
        ]
    ),

    (
        "Girdi dogrulama",
        ["input_validation.py"]
    ),

    (
        "Malzeme nitelikleri",
        ["ingredient_details.py"]
    ),

    (
        "Hazirlanma bilgileri",
        ["preparation_extraction.py"]
    ),

    (
        "Karmasik malzeme yapilari",
        ["complex_ingredient.py"]
    ),

    (
        "Guvenli girdi ve sinir kontrolleri",
        ["safe_input.py"]
    ),

    (
        "Guvenli metrik hesaplama",
        ["evaluate.py", "--self-test"]
    ),

    (
        "Merkezi analiz servisi",
        ["analysis_service.py"]
    )
]


# =====================================
# 2. AKADEMIK SONUC DOSYALARI
# =====================================

REQUIRED_RESULTS = [

    "comparison_metrics.csv",

    "exact_match.csv",

    "v2_full_metrics.csv",

    "v2_full_exact_match.csv"
]


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def snapshot_results():

    return {

        path.relative_to(
            RESULTS_DIR
        ).as_posix(): file_hash(path)

        for path in sorted(
            RESULTS_DIR.rglob("*.csv")
        )
    }


# =====================================
# 3. PYTHON SOZDIZIMI DENETIMI
# =====================================

def check_syntax():

    files = sorted(
        BASE_DIR.glob("*.py")
    )

    errors = []

    for path in files:

        try:

            ast.parse(
                path.read_text(
                    encoding="utf-8-sig"
                ),

                filename=str(path)
            )

        except (
            SyntaxError,
            UnicodeError,
            OSError
        ) as error:

            errors.append({
                "file": path.name,
                "error": str(error)
            })

    return {
        "total": len(files),
        "passed": len(files) - len(errors),
        "errors": errors
    }


# =====================================
# 4. TEST CIKTISINI DENETLE
# =====================================

def output_has_failure(output):

    # Bazi eski testler hata buldugunda
    # exit code 1 dondurmuyor.
    # Bu nedenle terminal ciktisini da kontrol et.

    fail_marker = re.search(
        r"\bFAIL\b",
        output
    )

    failed_count = re.search(
        r"^\s*Basarisiz(?:\s+model testi)?"
        r"\s*:\s*[1-9]\d*",
        output,
        re.MULTILINE
    )

    return bool(
        fail_marker or failed_count
    )


# =====================================
# 5. TEK TEST GRUBUNU CALISTIR
# =====================================

def run_suite(index, name, arguments):

    start = time.perf_counter()

    log_path = (
        LOGS_DIR / f"test_{index:02d}.txt"
    )

    env = os.environ.copy()

    env["PYTHONIOENCODING"] = "utf-8"

    env["PYTHONUTF8"] = "1"

    try:

        process = subprocess.run(

            [
                sys.executable,
                *arguments
            ],

            cwd=BASE_DIR,

            env=env,

            capture_output=True,

            text=True,

            encoding="utf-8",

            errors="replace",

            timeout=TIMEOUT
        )

        output = (
            process.stdout
            + "\n"
            + process.stderr
        )

        passed = (

            process.returncode == 0

            and not output_has_failure(output)
        )

        return_code = process.returncode

    except (
        subprocess.TimeoutExpired,
        OSError
    ) as error:

        output = str(error)

        passed = False

        return_code = None

    elapsed = round(
        time.perf_counter() - start,
        3
    )

    log_path.write_text(
        output,
        encoding="utf-8"
    )

    return {
        "name": name,
        "passed": passed,
        "return_code": return_code,
        "duration_seconds": elapsed,
        "log": log_path.relative_to(
            BASE_DIR
        ).as_posix()
    }


# =====================================
# 6. SONUC DOSYALARINI KARSILASTIR
# =====================================

def compare_snapshots(before, after):

    changed = [

        name

        for name in before.keys() & after.keys()

        if before[name] != after[name]
    ]

    return {

        "changed": sorted(changed),

        "created": sorted(
            after.keys() - before.keys()
        ),

        "deleted": sorted(
            before.keys() - after.keys()
        )
    }


# =====================================
# 7. ANA TEST PROGRAMI
# =====================================

def main():

    start = time.perf_counter()

    TESTS_DIR.mkdir(
        exist_ok=True
    )

    LOGS_DIR.mkdir(
        exist_ok=True
    )

    print("=== NLP GENEL REGRESYON TESTLERI ===")

    print("Python:", sys.version.split()[0])

    # Akademik sonuc dosyalari mevcut mu?

    missing = [

        name

        for name in REQUIRED_RESULTS

        if not (RESULTS_DIR / name).is_file()
    ]

    if missing:

        print("\nEksik akademik sonuc dosyalari:")

        for name in missing:

            print("-", name)

        raise SystemExit(1)

    before = snapshot_results()

    print(
        "Korunan CSV dosyasi:",
        len(before)
    )

    # Python dosyalarinin sozdizimi.

    syntax = check_syntax()

    print(
        "\nPython sozdizimi:",
        f"{syntax['passed']}/{syntax['total']}"
    )

    for error in syntax["errors"]:

        print(error)

    # Butun test gruplari.

    results = []

    print("\n=== TEST GRUPLARI ===")

    for i, (name, args) in enumerate(
        TEST_SUITES,
        1
    ):

        result = run_suite(
            i,
            name,
            args
        )

        results.append(result)

        status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        print(
            f"{i:02d}/{len(TEST_SUITES)}"
            f" | {status}"
            f" | {name}"
            f" | {result['duration_seconds']} sn",
            flush=True
        )

        if not result["passed"]:

            print(
                "Hata gunlugu:",
                result["log"]
            )

    # Sonuc dosyalari degisti mi?

    after = snapshot_results()

    integrity = compare_snapshots(
        before,
        after
    )

    integrity_ok = not any(
        integrity.values()
    )

    print("\n=== AKADEMIK SONUC BUTUNLUGU ===")

    print("Onceki CSV sayisi:", len(before))

    print("Sonraki CSV sayisi:", len(after))

    print(
        "Degisen:",
        len(integrity["changed"])
    )

    print(
        "Olusturulan:",
        len(integrity["created"])
    )

    print(
        "Silinen:",
        len(integrity["deleted"])
    )

    for category, files in integrity.items():

        for name in files:

            print(category, ":", name)

    print(
        "Butunluk kontrolu:",
        "PASS" if integrity_ok else "FAIL"
    )

    # Genel sonuc.

    passed = sum(
        result["passed"]
        for result in results
    )

    success = (

        passed == len(TEST_SUITES)

        and not syntax["errors"]

        and integrity_ok
    )

    elapsed = round(
        time.perf_counter() - start,
        3
    )

    report = {

        "timestamp": datetime.now().isoformat(),

        "python_version": sys.version.split()[0],

        "syntax": syntax,

        "test_groups": results,

        "total_groups": len(TEST_SUITES),

        "passed_groups": passed,

        "failed_groups": (
            len(TEST_SUITES) - passed
        ),

        "result_integrity": integrity,

        "result_hashes_before": before,

        "result_hashes_after": after,

        "integrity_ok": integrity_ok,

        "duration_seconds": elapsed,

        "success": success
    }

    report_path = (
        TESTS_DIR / "regression_report.json"
    )

    report_path.write_text(

        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),

        encoding="utf-8"
    )

    print("\n=== GENEL REGRESYON OZETI ===")

    print(
        "Python dosyalari:",
        f"{syntax['passed']}/{syntax['total']}"
    )

    print("Toplam test grubu:", len(TEST_SUITES))

    print("Basarili test grubu:", passed)

    print(
        "Basarisiz test grubu:",
        len(TEST_SUITES) - passed
    )

    print(
        "Akademik sonuclar korundu:",
        "EVET" if integrity_ok else "HAYIR"
    )

    print("Toplam sure:", elapsed, "saniye")

    print(
        "Rapor:",
        report_path.relative_to(BASE_DIR)
    )

    if not success:

        print("\nREGRESYON TESTLERI BASARISIZ.")

        raise SystemExit(1)

    print("\nTUM REGRESYON TESTLERI BASARILI.")


if __name__ == "__main__":

    main()
