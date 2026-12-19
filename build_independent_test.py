import csv
import json
import hashlib
import re

from pathlib import Path
from collections import Counter

from input_validation import normalize_input
from quantity_normalization import normalize_quantity


BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "data" / "independent"

TEMPLATE = TEST_DIR / "independent_test.csv"
DRAFT = TEST_DIR / "independent_draft.csv"
MANIFEST = TEST_DIR / "frozen_manifest.json"


# Format:
# input | qty | range_end | unit | identity | preparation

DATA = {

    "standard": """
7 tablespoons avocado oil|7||tablespoon|avocado oil|
180 grams ricotta cheese|180||gram|ricotta cheese|
3 teaspoons coriander seeds|3||teaspoon|coriander seeds|
2 cups pearl barley|2||cup|pearl barley|
6 cloves of black garlic|6||clove|black garlic|
4 tablespoons maple syrup|4||tablespoon|maple syrup|
9 ounces turkey breast|9||ounce|turkey breast|
2 pounds red lentils|2||pound|red lentils|
3 sprigs of lemon thyme|3||sprig|lemon thyme|
5 slices rye bread|5||slice|rye bread|
7 teaspoons rice vinegar|7||teaspoon|rice vinegar|
2 tablespoons tahini|2||tablespoon|tahini|
120 grams feta cheese|120||gram|feta cheese|
4 cups vegetable stock|4||cup|vegetable stock|
3 stalks celery|3||stalk|celery|
""",

    "fraction_range": """
1/4 cup toasted pine nuts|0.25||cup|pine nuts|toasted
2 1/4 cups coconut flour|2.25||cup|coconut flour|
3/8 cup pomegranate juice|0.375||cup|pomegranate juice|
1½ cups pearl couscous|1.5||cup|pearl couscous|
¾ teaspoon mustard powder|0.75||teaspoon|mustard powder|
⅝ cup buckwheat flour|0.625||cup|buckwheat flour|
2 / 3 cup cashew milk|0.6666666667||cup|cashew milk|
5-7 radishes|5|7||radishes|
3–5 tablespoons walnut oil|3|5|tablespoon|walnut oil|
1/4 to 1/2 cup agave syrup|0.25|0.5|cup|agave syrup|
Two to three sprigs of tarragon|2|3|sprig|tarragon|
One and a half cups wild rice|1.5||cup|wild rice|
Half a teaspoon of cumin seeds|0.5||teaspoon|cumin seeds|
2.75 ounces goat cheese|2.75||ounce|goat cheese|
⅖ cup hazelnut flour|0.4||cup|hazelnut flour|
""",

    "missing_quantity_unit": """
6 ripe apricots|6|||ripe apricots|
9 quail eggs|9|||quail eggs|
4 peeled shallots|4|||shallots|peeled
3 persimmons|3|||persimmons|
8 fresh figs|8|||fresh figs|
Ground cardamom||||ground cardamom|
Sea salt to taste||||sea salt|
Arugula for garnish||||arugula|
Coconut flakes as needed||||coconut flakes|
Fresh tarragon leaves||||fresh tarragon leaves|
""",

    "ingredient_preparation": """
1 cup coarsely grated cheddar cheese|1||cup|cheddar cheese|coarsely grated
350 g smoked trout|350||gram|smoked trout|
2 tablespoons softened almond butter|2||tablespoon|almond butter|softened
4 cups washed and sliced leeks|4||cup|leeks|washed and sliced
1 cup edamame, shelled|1||cup|edamame|shelled
3 teaspoons dried thyme|3||teaspoon|dried thyme|
2 cups frozen blackberries|2||cup|frozen blackberries|
150 grams finely shredded cabbage|150||gram|cabbage|finely shredded
2 cups chickpeas, drained and rinsed|2||cup|chickpeas|drained and rinsed
3 tablespoons freshly squeezed lime juice|3||tablespoon|lime juice|freshly squeezed
""",

    "package_metric": """
2 (13-ounce) cans artichoke hearts|2||can|artichoke hearts|
1 (330 ml) bottle sparkling water|1||bottle|sparkling water|
3 (200 g) packages rice noodles|3||package|rice noodles|
175g mascarpone cheese|175||gram|mascarpone cheese|
650 mL almond milk|650||milliliter|almond milk|
1.25 kg butternut squash|1.25||kilogram|butternut squash|
1.5 litres mushroom broth|1.5||liter|mushroom broth|
1 2-inch piece of turmeric root|1||2-inch piece|turmeric root|
2 (100 g) bags baby kale|2||bag|baby kale|
80 grammes pistachios|80||gram|pistachios|
"""
}


# =====================================
# 1. DONDURULMUS DOSYALARI KONTROL ET
# =====================================

def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(65536),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def verify_manifest():

    manifest = json.loads(
        MANIFEST.read_text(encoding="utf-8")
    )

    problems = []

    for relative_path, expected in (
        manifest["file_hashes"].items()
    ):

        path = BASE_DIR / relative_path

        if not path.is_file():

            problems.append(
                f"Eksik: {relative_path}"
            )

        elif file_hash(path) != expected:

            problems.append(
                f"Degismis: {relative_path}"
            )

    if problems:

        for problem in problems:

            print(problem)

        raise SystemExit(
            "Dondurulmus dosya kontrolu basarisiz."
        )

    print(
        "Dosya butunlugu: PASS",
        f"({len(manifest['file_hashes'])} dosya)"
    )

    return manifest


# =====================================
# 2. KARSILASTIRMA ANAHTARI
# =====================================

def input_key(text):

    text = normalize_input(text)

    text = normalize_quantity(text)

    return re.sub(
        r"\s+", " ", text
    ).strip().casefold()


# =====================================
# 3. ESKI VERILERI OKU
# =====================================

def load_existing_inputs():

    existing = {}

    for filename in (

        "train.csv",

        "val.csv",

        "test.csv"

    ):

        path = BASE_DIR / "data" / filename

        count = 0

        with path.open(
            encoding="utf-8-sig",
            newline=""
        ) as file:

            for row in csv.DictReader(file):

                key = input_key(
                    row["input"]
                )

                existing.setdefault(
                    key, set()
                ).add(filename)

                count += 1

        print(filename, ":", count)

    return existing


# =====================================
# 4. TEST TASLAGINI HAZIRLA
# =====================================

def build_rows():

    rows = []

    for category, block in DATA.items():

        for line in block.strip().splitlines():

            if not line.strip():
                continue

            (
                text,
                qty,
                range_end,
                unit,
                identity,
                preparation
            ) = line.strip().split("|")

            prep = [

                item.strip()

                for item in preparation.split(";")

                if item.strip()
            ]

            rows.append({

                "id": len(rows) + 1,

                "category": category,

                "input": text,

                "qty": qty,

                "range_end": range_end,

                "unit": unit,

                "name": identity,

                "ingredient_identity": identity,

                "preparation": json.dumps(
                    prep,
                    ensure_ascii=False
                ),

                "source":
                    "assistant_generated_pending_review"
            })

    return rows


# =====================================
# 5. ANA PROGRAM
# =====================================

def main():

    print("=== BAGIMSIZ TEST TASLAGI ===")

    if DRAFT.exists():

        raise SystemExit(
            "Taslak zaten mevcut. Uzerine yazilmadi."
        )

    manifest = verify_manifest()

    with TEMPLATE.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        columns = reader.fieldnames

        template_rows = list(reader)

    if any(
        row["input"].strip()
        for row in template_rows
    ):

        raise SystemExit(
            "Test sablonu bos degil."
        )

    rows = build_rows()

    categories = Counter(
        row["category"] for row in rows
    )

    if (
        dict(categories) != manifest["categories"]
        or len(rows) != len(template_rows)
    ):

        raise SystemExit(
            "Kategori dagilimi uyumsuz."
        )

    print("\n=== ESKI VERI KUMELERI ===")

    existing = load_existing_inputs()

    keys = Counter(

        input_key(row["input"])

        for row in rows
    )

    internal_duplicates = 0

    overlaps = []

    for row in rows:

        key = input_key(row["input"])

        if keys[key] > 1:

            internal_duplicates += 1

        if key in existing:

            overlaps.append({

                "id": row["id"],

                "input": row["input"],

                "datasets": sorted(
                    existing[key]
                )
            })

    with DRAFT.open(

        "w",

        encoding="utf-8-sig",

        newline=""

    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()

        writer.writerows(rows)

    print("\n=== KATEGORI DAGILIMI ===")

    for category, count in categories.items():

        print(category, ":", count)

    print("\n=== TEST HAZIRLIK OZETI ===")

    print("Toplam ornek:", len(rows))

    print(
        "Dahili tekrar:",
        internal_duplicates
    )

    print(
        "Eski veriyle cakisan:",
        len(overlaps)
    )

    for item in overlaps:

        print(item)

    print("Taslak:", DRAFT)

    print("Insan incelemesi: BEKLIYOR")

    print("Model degerlendirmesi: YAPILMADI")

    print("\nTASLAK HAZIRLANDI.")


if __name__ == "__main__":

    main()