
import csv
import json

from collections import Counter

from build_independent_test import (
    TEST_DIR,
    DRAFT,
    verify_manifest,
    input_key,
    load_existing_inputs
)


CLEAN_PATH = TEST_DIR / "independent_clean.csv"


# =====================================
# 1. YENI MALZEME ORNEKLERI
# =====================================

REPLACEMENTS = {

    12: [
        (
            "7 tablespoons white miso paste",
            "7", "", "tablespoon",
            "white miso paste", []
        ),
        (
            "5 tablespoons date syrup",
            "5", "", "tablespoon",
            "date syrup", []
        )
    ],

    14: [
        (
            "6 cups roasted mushroom stock",
            "6", "", "cup",
            "roasted mushroom stock", []
        ),
        (
            "7 cups kombu broth",
            "7", "", "cup",
            "kombu broth", []
        )
    ],

    15: [
        (
            "7 stalks rhubarb",
            "7", "", "stalk",
            "rhubarb", []
        ),
        (
            "9 sprigs of lemon verbena",
            "9", "", "sprig",
            "lemon verbena", []
        )
    ],

    16: [
        (
            "5/8 cup toasted pumpkin seeds",
            "0.625", "", "cup",
            "pumpkin seeds", ["toasted"]
        ),
        (
            "7/8 cup toasted sunflower seeds",
            "0.875", "", "cup",
            "sunflower seeds", ["toasted"]
        )
    ],

    40: [
        (
            "Fresh purple basil leaves",
            "", "", "",
            "fresh purple basil leaves", []
        ),
        (
            "Fresh lemon verbena leaves",
            "", "", "",
            "fresh lemon verbena leaves", []
        )
    ],

    41: [
        (
            "3 cups coarsely grated manchego cheese",
            "3", "", "cup",
            "manchego cheese",
            ["coarsely grated"]
        ),
        (
            "2 cups finely grated pecorino cheese",
            "2", "", "cup",
            "pecorino cheese",
            ["finely grated"]
        )
    ],

    49: [
        (
            "3 cups cannellini beans, drained and rinsed",
            "3", "", "cup",
            "cannellini beans",
            ["drained and rinsed"]
        ),
        (
            "2 cups butter beans, drained and rinsed",
            "2", "", "cup",
            "butter beans",
            ["drained and rinsed"]
        )
    ]
}


# =====================================
# 2. CSV DOSYASINI OKU
# =====================================

def read_draft():

    with DRAFT.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        return reader.fieldnames, list(reader)


# =====================================
# 3. CAKISAN ORNEKLERI DEGISTIR
# =====================================

def replace_overlaps(rows, existing):

    used_keys = Counter(
        input_key(row["input"])
        for row in rows
    )

    changes = []

    for row in rows:

        row_id = int(row["id"])

        old_text = row["input"]

        old_key = input_key(old_text)

        if old_key not in existing:
            continue

        candidates = REPLACEMENTS.get(
            row_id, []
        )

        used_keys[old_key] -= 1

        selected = None

        for candidate in candidates:

            new_key = input_key(
                candidate[0]
            )

            if (
                new_key not in existing
                and used_keys[new_key] == 0
            ):

                selected = candidate

                break

        if selected is None:

            raise SystemExit(
                f"ID {row_id} icin cakismayan "
                "yeni ornek bulunamadi."
            )

        (
            text,
            qty,
            range_end,
            unit,
            identity,
            preparation
        ) = selected

        row.update({

            "input": text,

            "qty": qty,

            "range_end": range_end,

            "unit": unit,

            "name": identity,

            "ingredient_identity": identity,

            "preparation": json.dumps(
                preparation,
                ensure_ascii=False
            ),

            "source":
                "assistant_generated_pending_review"
        })

        used_keys[input_key(text)] += 1

        changes.append({

            "id": row_id,

            "old": old_text,

            "new": text
        })

    return changes


# =====================================
# 4. SON VERI KONTROLLERI
# =====================================

def validate_dataset(rows, existing, manifest):

    keys = Counter(
        input_key(row["input"])
        for row in rows
    )

    ids = Counter(
        int(row["id"])
        for row in rows
    )

    categories = Counter(
        row["category"]
        for row in rows
    )

    overlaps = [

        row["input"]

        for row in rows

        if input_key(row["input"]) in existing
    ]

    duplicates = sum(

        count - 1

        for count in keys.values()

        if count > 1
    )

    empty_fields = [

        row["id"]

        for row in rows

        if not row["input"].strip()

        or not row["name"].strip()

        or not row["ingredient_identity"].strip()
    ]

    checks = {

        "Ornek sayisi":
            len(rows) == manifest["planned_test_size"],

        "Kategori dagilimi":
            dict(categories) == manifest["categories"],

        "ID benzersizligi":
            all(count == 1 for count in ids.values()),

        "Dahili tekrar":
            duplicates == 0,

        "Eski veriyle cakisma":
            len(overlaps) == 0,

        "Zorunlu alanlar":
            not empty_fields
    }

    print("\n=== VERI KONTROLLERI ===")

    for label, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'}"
            f" | {label}"
        )

    print("Dahili tekrar:", duplicates)

    print(
        "Eski veriyle cakisan:",
        len(overlaps)
    )

    if overlaps:

        print("Cakisan ornekler:", overlaps)

    if not all(checks.values()):

        raise SystemExit(
            "Veri kontrolleri basarisiz. "
            "CSV dosyasi olusturulmadi."
        )


# =====================================
# 5. ANA PROGRAM
# =====================================

def main():

    print("=== BAGIMSIZ TEST TEMIZLEME ===")

    if CLEAN_PATH.exists():

        raise SystemExit(
            "Temiz veri dosyasi zaten mevcut. "
            "Uzerine yazilmadi."
        )

    manifest = verify_manifest()

    columns, rows = read_draft()

    print("\n=== ESKI VERI KUMELERI ===")

    existing = load_existing_inputs()

    changes = replace_overlaps(
        rows,
        existing
    )

    print("\n=== DEGISTIRILEN ORNEKLER ===")

    for change in changes:

        print("\nID:", change["id"])

        print("Eski:", change["old"])

        print("Yeni:", change["new"])

    validate_dataset(
        rows,
        existing,
        manifest
    )

    with CLEAN_PATH.open(

        "x",

        encoding="utf-8-sig",

        newline=""

    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()

        writer.writerows(rows)

    print("\n=== GENEL OZET ===")

    print("Toplam ornek:", len(rows))

    print("Degistirilen:", len(changes))

    print(
        "Korunan:",
        len(rows) - len(changes)
    )

    print("Dahili tekrar: 0")

    print("Eski veriyle cakisan: 0")

    print("Kategori dagilimi: KORUNDU")

    print("Insan incelemesi: BEKLIYOR")

    print("Model degerlendirmesi: YAPILMADI")

    print("Dosya:", CLEAN_PATH)

    print("\nVERI TEMIZLEME TAMAMLANDI.")


if __name__ == "__main__":

    main()
