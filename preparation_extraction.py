
import re
from pathlib import Path


# =====================================
# 1. HAZIRLANMA BICIMLERI
# =====================================

ACTION = (
    r"(?:chopped|diced|minced|sliced|grated|"
    r"shredded|crushed|peeled|melted|softened|"
    r"cooked|boiled|cooled|thawed|drained|"
    r"rinsed|squeezed|beaten|washed|sifted|"
    r"warm|warmed)"
)

MODIFIER = (
    r"(?:(?:very|finely|roughly|thinly|"
    r"thickly|coarsely|freshly)\s+)*"
)

ITEM = rf"{MODIFIER}{ACTION}"

SEQUENCE = rf"{ITEM}(?:\s+and\s+{ITEM})*"

FLAGS = re.IGNORECASE

PREP_WORDS = re.compile(
    rf"(?<![\w-]){SEQUENCE}(?![\w-])",
    FLAGS
)

PREFIX = re.compile(
    rf"(?<![\w-])(?P<prep>{SEQUENCE})\s+$",
    FLAGS
)

INSIDE = re.compile(
    rf"^(?P<prep>{SEQUENCE})\s+",
    FLAGS
)

CONTINUATION = re.compile(
    rf"^and\s+(?P<prep>{SEQUENCE})\s+",
    FLAGS
)

SUFFIX = re.compile(
    rf"^\s*,\s*(?P<prep>{SEQUENCE})"
    rf"(?=\s*(?:,|$))",
    FLAGS
)

AMBIGUOUS = re.compile(
    r"\b(?:or|and|plus|each\s+of)\b",
    FLAGS
)


# =====================================
# 2. YARDIMCI FONKSIYON
# =====================================

def clean(text):

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip().lower()


# =====================================
# 3. HAZIRLANMA BILGISINI CIKAR
# =====================================

def extract_preparation(text, ingredient):

    result = {
        "ingredient_identity": ingredient,
        "preparation": [],
        "ingredient_phrase": None,
        "status": "unchanged"
    }

    if (
        not isinstance(text, str)
        or not isinstance(ingredient, str)
        or not ingredient.strip()
    ):

        result["status"] = "missing_input"

        return result

    # Hazirlama ifadelerini gecici olarak
    # kaldir ve gercek belirsizlikleri kontrol et.

    masked_text = PREP_WORDS.sub(" ", text)

    if AMBIGUOUS.search(masked_text):

        result["status"] = "ambiguous_input"

        return result

    # Malzemenin orijinal metindeki konumu.

    pattern = r"\s+".join(
        re.escape(word)
        for word in ingredient.split()
    )

    matches = list(
        re.finditer(
            rf"(?<![\w-]){pattern}(?![\w-])",
            text,
            FLAGS
        )
    )

    if len(matches) != 1:

        result["status"] = (
            "ambiguous_or_missing_span"
        )

        return result

    match = matches[0]

    start, end = match.span()

    core_start = start

    # =================================
    # Model tahmininin icindeki
    # hazirlama ifadelerini kontrol et.
    # =================================

    inside = INSIDE.match(
        match.group()
    )

    continuation = CONTINUATION.match(
        match.group()
    )

    candidate = inside or continuation

    if candidate:

        proposed_start = (
            start + candidate.end()
        )

        remainder = text[
            proposed_start:end
        ].strip()

        whole_preparation = PREFIX.search(
            text[:proposed_start]
        )

        # "and chopped" gibi ifadeleri
        # yalnizca onceki hazirlama fiiliyle
        # gercekten baglantiliysa ayir.

        if (
            any(
                char.isalpha()
                for char in remainder
            )
            and whole_preparation
            and (
                not continuation
                or whole_preparation.start(
                    "prep"
                ) < start
            )
        ):

            core_start = proposed_start

            result["ingredient_identity"] = (
                clean(remainder)
            )

    # =================================
    # Birlesik hazirlama ifadesini
    # orijinal metinden geri kazan.
    # =================================

    left = PREFIX.search(
        text[:core_start]
    )

    if left:

        if (
            core_start > start
            and left.start("prep") >= start
        ):

            earlier = PREFIX.search(
                text[:start]
            )

            if earlier:

                result["preparation"].append(
                    clean(
                        earlier.group("prep")
                    )
                )

                start = earlier.start("prep")

        result["preparation"].append(
            clean(left.group("prep"))
        )

        start = min(
            start,
            left.start("prep")
        )

    # =================================
    # Malzemeden sonraki hazirlama
    # ifadelerini kontrol et.
    # =================================

    while True:

        right = SUFFIX.match(
            text[end:]
        )

        if not right:
            break

        result["preparation"].append(
            clean(right.group("prep"))
        )

        end += right.end()

    result["ingredient_phrase"] = (
        text[start:end]
    )

    if result["preparation"]:

        result["status"] = (
            "preparation_extracted"
        )

    return result


# =====================================
# 4. ORIJINAL OTOMATIK TESTLER
# =====================================

CASES = [

    (
        "3 tablespoons melted butter",
        "butter",
        "butter",
        ["melted"]
    ),

    (
        "3 tablespoons melted unsalted butter",
        "unsalted butter",
        "unsalted butter",
        ["melted"]
    ),

    (
        "2 cups cooked brown rice",
        "brown rice",
        "brown rice",
        ["cooked"]
    ),

    (
        "1 cup very finely chopped onions",
        "onions",
        "onions",
        ["very finely chopped"]
    ),

    (
        "2 tablespoons freshly squeezed lemon juice",
        "lemon juice",
        "lemon juice",
        ["freshly squeezed"]
    ),

    (
        "2 tablespoons freshly squeezed lemon juice",
        "freshly squeezed lemon juice",
        "lemon juice",
        ["freshly squeezed"]
    ),

    (
        "1 can black beans, drained",
        "black beans",
        "black beans",
        ["drained"]
    ),

    (
        "1 can black beans, drained and rinsed",
        "black beans",
        "black beans",
        ["drained and rinsed"]
    ),

    (
        "2 cups peeled and chopped potatoes",
        "potatoes",
        "potatoes",
        ["peeled and chopped"]
    ),

    (
        "1 cup chopped carrots, cooked",
        "carrots",
        "carrots",
        ["chopped", "cooked"]
    ),

    (
        "1 cup chopped carrots, peeled, rinsed",
        "carrots",
        "carrots",
        ["chopped", "peeled", "rinsed"]
    ),

    (
        "1/2 cup warm milk",
        "milk",
        "milk",
        ["warm"]
    ),

    (
        "500 grams ground beef",
        "ground beef",
        "ground beef",
        []
    ),

    (
        "1 cup powdered sugar",
        "powdered sugar",
        "powdered sugar",
        []
    ),

    (
        "200 grams smoked salmon",
        "smoked salmon",
        "smoked salmon",
        []
    ),

    (
        "1 teaspoon dried oregano",
        "dried oregano",
        "dried oregano",
        []
    ),

    (
        "1 cup finely chopped sun-dried tomatoes",
        "sun-dried tomatoes",
        "sun-dried tomatoes",
        ["finely chopped"]
    ),

    (
        "1 cup melted butter or oil",
        "butter",
        "butter",
        []
    ),

    (
        "1 cup chopped onions and carrots",
        "onions",
        "onions",
        []
    ),

    (
        "1 cup chopped onions, onions for garnish",
        "onions",
        "onions",
        []
    ),

    (
        "1 cup flour",
        "butter",
        "butter",
        []
    ),

    (
        "1 cup flour",
        None,
        None,
        []
    ),

    (
        "1 cup sugar, chopped walnuts",
        "sugar",
        "sugar",
        []
    ),

    (
        "1 cup sugar, plus more for serving",
        "sugar",
        "sugar",
        []
    )
]


# =====================================
# 5. YENI REGRESYON TESTLERI
# =====================================

REGRESSION_CASES = [

    # Gercek testte tespit edilen hata.

    (
        "2 cups peeled and chopped potatoes",
        "and chopped potatoes",
        "potatoes",
        ["peeled and chopped"]
    ),

    # Baglacin model tahmininde bulunmadigi durum.

    (
        "2 cups peeled and chopped potatoes",
        "chopped potatoes",
        "potatoes",
        ["peeled and chopped"]
    ),

    # Farkli malzemelerde ayni yapi.

    (
        "2 cups washed and sliced mushrooms",
        "and sliced mushrooms",
        "mushrooms",
        ["washed and sliced"]
    ),

    (
        "2 cups peeled and finely diced carrots",
        "and finely diced carrots",
        "carrots",
        ["peeled and finely diced"]
    ),

    # Ikiden fazla hazirlama islemi.

    (
        "2 cups peeled and chopped and rinsed potatoes",
        "and chopped and rinsed potatoes",
        "potatoes",
        ["peeled and chopped and rinsed"]
    ),

    # Hem basta hem sonda hazirlama bilgisi.

    (
        "2 cups peeled and chopped potatoes, drained",
        "and chopped potatoes",
        "potatoes",
        ["peeled and chopped", "drained"]
    ),

    # Gercekten birden fazla malzeme varsa
    # otomatik duzeltme yapilmamali.

    (
        "2 cups onions and chopped carrots",
        "and chopped carrots",
        "and chopped carrots",
        []
    ),

    (
        "2 cups peeled and chopped onions and carrots",
        "and chopped onions",
        "and chopped onions",
        []
    )
]


# =====================================
# 6. ALGORITMA TESTLERI
# =====================================

def run_unit_tests():

    groups = {
        "Orijinal testler": CASES,
        "Yeni regresyon testleri": REGRESSION_CASES
    }

    total = 0
    passed = 0

    print("=== HAZIRLANMA BILGISI TESTLERI ===")

    for group_name, cases in groups.items():

        print("\n" + "=" * 60)
        print(group_name)
        print("=" * 60)

        group_passed = 0

        for text, anchor, identity, prep in cases:

            total += 1

            result = extract_preparation(
                text,
                anchor
            )

            identity_ok = (
                result["ingredient_identity"]
                == identity
            )

            prep_ok = (
                result["preparation"] == prep
            )

            success = identity_ok and prep_ok

            passed += int(success)

            group_passed += int(success)

            print(
                f"{'PASS' if success else 'FAIL'}"
                f" | {text} | {anchor!r}"
            )

            if not success:

                print(
                    "Beklenen:",
                    identity,
                    prep
                )

                print("Sonuc:", result)

        print(
            f"\nGrup sonucu: "
            f"{group_passed}/{len(cases)}"
        )

    print("\n=== ALGORITMA TEST OZETI ===")

    print("Toplam:", total)
    print("Basarili:", passed)
    print("Basarisiz:", total - passed)

    if passed != total:

        raise SystemExit(1)


# =====================================
# 7. GERCEK MODEL TESTLERI
# =====================================

def run_model_tests():

    import spacy

    from inference_v2 import analyze_v2

    from ingredient_details import (
        restore_ingredient_details
    )

    base_dir = Path(__file__).resolve().parent

    nlp = spacy.load(
        base_dir / "models" / "model-best"
    )

    model_cases = [

        (
            CASES[i][0],
            CASES[i][2],
            CASES[i][3]
        )

        for i in (
            0, 1, 2, 3, 4, 6, 7,
            8, 11, 12, 13, 14, 15, 16
        )
    ]

    model_cases.extend([

        (
            "2 tablespoons finely grated parmesan cheese",
            "parmesan cheese",
            ["finely grated"]
        ),

        (
            "1 (15-ounce) can black beans, drained",
            "black beans",
            ["drained"]
        ),

        (
            "1 cup softened cream cheese",
            "cream cheese",
            ["softened"]
        ),

        (
            "1 cup melted butter or oil",
            None,
            []
        )
    ])

    scores = {

        method: {
            "prep": 0,
            "identity": 0,
            "identity_total": 0,
            "joint": 0
        }

        for method in ("regex", "spacy")
    }

    failures = []

    print("\n=== GERCEK MODEL TESTLERI ===")

    for text, identity, prep in model_cases:

        prediction = analyze_v2(
            text,
            nlp
        )

        print("\n" + "=" * 60)

        print("Girdi:", text)

        print(
            "Hedef kimlik:",
            identity if identity is not None
            else "Degerlendirme disi"
        )

        print("Hedef hazirlik:", prep)

        for method in scores:

            original = prediction[
                method
            ]["MALZEME"]

            details = restore_ingredient_details(
                text,
                original
            )

            detailed = details[
                "detailed_ingredient"
            ]

            result = extract_preparation(
                text,
                detailed
            )

            prep_ok = (
                result["preparation"] == prep
            )

            identity_ok = (
                identity is None
                or result["ingredient_identity"]
                == identity
            )

            scores[method]["prep"] += int(
                prep_ok
            )

            if identity is not None:

                scores[method][
                    "identity_total"
                ] += 1

                scores[method]["identity"] += int(
                    identity_ok
                )

                scores[method]["joint"] += int(
                    prep_ok and identity_ok
                )

            success = prep_ok and identity_ok

            if not success:

                failures.append({
                    "method": method,
                    "input": text,
                    "expected_identity": identity,
                    "expected_preparation": prep,
                    "actual_identity": result[
                        "ingredient_identity"
                    ],
                    "actual_preparation": result[
                        "preparation"
                    ]
                })

            print(f"\n{method.upper()}:")

            print("Model tahmini:", original)

            print("Ayrintili malzeme:", detailed)

            print(
                "Malzeme kimligi:",
                result["ingredient_identity"]
            )

            print(
                "Hazirlanma bicimi:",
                result["preparation"]
            )

            print(
                "Tam ifade:",
                result["ingredient_phrase"]
            )

            print("Durum:", result["status"])

            print(
                "Test:",
                "PASS" if success else "FAIL"
            )

    print("\n=== GERCEK MODEL TEST OZETI ===")

    for method, score in scores.items():

        print(f"\n{method.upper()}:")

        print(
            "Hazirlanma bilgisi:",
            f"{score['prep']}/{len(model_cases)}"
        )

        print(
            "Malzeme kimligi:",
            f"{score['identity']}/"
            f"{score['identity_total']}"
        )

        print(
            "Iki alan birlikte:",
            f"{score['joint']}/"
            f"{score['identity_total']}"
        )

    print(
        "\nBasarisiz model testi:",
        len(failures)
    )

    if failures:

        print("\n=== HATALI TAHMINLER ===")

        for failure in failures:

            print(failure)

    print(
        "\nNot: Bunlar hedeflenmis gelistirme "
        "testleridir; genel F1 degildir."
    )


# =====================================
# 8. ANA PROGRAM
# =====================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--unit-only",
        action="store_true"
    )

    args = parser.parse_args()

    run_unit_tests()

    if not args.unit_only:

        run_model_tests()

    print("\n=== TUM ANALIZLER TAMAMLANDI ===")
