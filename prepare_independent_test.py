import csv
import json
import hashlib

from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parent

TEST_DIR = BASE_DIR / "data" / "independent"

MODEL_DIR = BASE_DIR / "models" / "model-best"

CSV_PATH = TEST_DIR / "independent_test.csv"

MANIFEST_PATH = TEST_DIR / "frozen_manifest.json"


CATEGORIES = {
    "standard": 15,
    "fraction_range": 15,
    "missing_quantity_unit": 10,
    "ingredient_preparation": 10,
    "package_metric": 10
}


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def main():

    print("=== BAGIMSIZ TEST HAZIRLIGI ===")

    if not MODEL_DIR.is_dir():

        raise SystemExit(
            "Egitilmis model bulunamadi."
        )

    TEST_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if CSV_PATH.exists() or MANIFEST_PATH.exists():

        raise SystemExit(
            "Bagimsiz test dosyalari zaten mevcut. "
            "Uzerine yazilmadi."
        )

    # Mevcut algoritmalari kaydet.

    files = sorted(
        BASE_DIR.glob("*.py")
    )

    # Egitilmis model dosyalarini kaydet.

    files.extend(

        path

        for path in sorted(
            MODEL_DIR.rglob("*")
        )

        if path.is_file()
    )

    # Orijinal veri bolumlerini kaydet.

    for filename in (
        "train.csv",
        "val.csv",
        "test.csv"
    ):

        path = BASE_DIR / "data" / filename

        if not path.is_file():

            raise SystemExit(
                f"Eksik veri dosyasi: {filename}"
            )

        files.append(path)

    hashes = {

        path.relative_to(
            BASE_DIR
        ).as_posix(): file_hash(path)

        for path in files
    }

    manifest = {
        "created_at": datetime.now().isoformat(),
        "planned_test_size": sum(CATEGORIES.values()),
        "categories": CATEGORIES,
        "file_hashes": hashes
    }

    MANIFEST_PATH.write_text(

        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2
        ),

        encoding="utf-8"
    )

    # Bagimsiz test sablonu.

    columns = [
        "id",
        "category",
        "input",
        "qty",
        "range_end",
        "unit",
        "name",
        "ingredient_identity",
        "preparation",
        "source"
    ]

    rows = []

    for category, count in CATEGORIES.items():

        for _ in range(count):

            rows.append({
                "id": len(rows) + 1,
                "category": category
            })

    with CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n=== TEST KATEGORILERI ===")

    for category, count in CATEGORIES.items():

        print(f"{category}: {count}")

    print("\nToplam test satiri:", len(rows))

    print("Kaydedilen dosya hashleri:", len(hashes))

    print("Test sablonu:", CSV_PATH)

    print("Manifest:", MANIFEST_PATH)

    print("\nHAZIRLIK TAMAMLANDI.")


if __name__ == "__main__":

    main()