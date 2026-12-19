import re
from pathlib import Path


# =====================================
# 1. MALZEME NITELIK KURALLARI
# =====================================

IDENTITY_QUALIFIERS = {
    "sugar": (
        "powdered",
        "brown",
        "light brown",
        "dark brown",
        "white",
        "granulated",
        "cane",
        "raw",
        "caster"
    ),

    "butter": (
        "unsalted",
        "salted",
        "peanut",
        "almond",
        "clarified",
        "cultured"
    ),

    "beef": ("ground", "lean ground"),
    "pork": ("ground",),
    "chicken": ("ground",),
    "turkey": ("ground",),
    "lamb": ("ground",),

    "oregano": ("dried", "fresh"),
    "basil": ("dried", "fresh"),
    "thyme": ("dried", "fresh"),
    "parsley": ("dried", "fresh"),
    "rosemary": ("dried", "fresh"),
    "mint": ("dried", "fresh"),

    "salmon": ("smoked",),
    "trout": ("smoked",),
    "ham": ("smoked",),

    "vegetables": ("mixed", "frozen"),
    "berries": ("mixed", "frozen"),

    "flour": (
        "baking",
        "bread",
        "cake",
        "all-purpose",
        "whole wheat",
        "gluten-free",
        "self-rising",
        "almond",
        "coconut",
        "rice"
    ),

    "milk": (
        "whole",
        "skim",
        "powdered",
        "almond",
        "soy",
        "oat",
        "coconut",
        "condensed",
        "evaporated"
    ),

    "cream": (
        "heavy",
        "sour",
        "whipping"
    ),

    "tomatoes": (
        "sun-dried",
        "cherry",
        "plum"
    ),

    "rice": (
        "brown",
        "white",
        "wild",
        "basmati",
        "jasmine"
    ),

    "oil": (
        "olive",
        "extra virgin olive",
        "extra-virgin olive",
        "sunflower",
        "sesame",
        "coconut",
        "vegetable",
        "canola"
    ),

    "pepper": (
        "black",
        "white",
        "cayenne"
    )
}


# Belirsiz ifadelerde otomatik
# nitelik ekleme yapilmaz.

AMBIGUOUS_PATTERN = re.compile(
    r"\b(?:or|and|plus|each\s+of)\b",
    re.IGNORECASE
)


def phrase_pattern(phrase):

    return r"\s+".join(
        re.escape(word)
        for word in phrase.split()
    )


# =====================================
# 2. MALZEME NITELIGINI KURTAR
# =====================================

def restore_ingredient_details(text, ingredient):

    result = {
        "model_ingredient": ingredient,
        "detailed_ingredient": ingredient,
        "restored_qualifier": None,
        "changed": False,
        "status": "unchanged"
    }

    if (
        not isinstance(text, str)
        or not isinstance(ingredient, str)
        or not ingredient.strip()
    ):

        result["status"] = "missing_input"

        return result

    name = re.sub(
        r"\s+",
        " ",
        ingredient.strip().lower()
    )

    # Alternatifli ve coklu ifadelerde
    # yanlis kelime ekleme riskini azalt.

    if AMBIGUOUS_PATTERN.search(text):

        result["status"] = "ambiguous_input"

        return result

    qualifiers = IDENTITY_QUALIFIERS.get(name)

    if not qualifiers:

        result["status"] = "no_matching_rule"

        return result

    # Modelin buldugu malzemenin
    # orijinal metindeki konumunu tespit et.

    name_pattern = re.compile(
        rf"(?<![\w-])"
        rf"{phrase_pattern(name)}"
        rf"(?![\w-])",
        re.IGNORECASE
    )

    matches = list(
        name_pattern.finditer(text)
    )

    if len(matches) != 1:

        result["status"] = "ambiguous_or_missing_span"

        return result

    match = matches[0]

    preceding_text = text[:match.start()]

    # Uzun nitelikleri once kontrol et.
    # dark brown > brown gibi.

    sorted_qualifiers = sorted(
        qualifiers,
        key=len,
        reverse=True
    )

    for qualifier in sorted_qualifiers:

        qualifier_pattern = re.compile(
            rf"(?<![\w-])"
            rf"{phrase_pattern(qualifier)}"
            rf"\s+$",
            re.IGNORECASE
        )

        if not qualifier_pattern.search(
            preceding_text
        ):

            continue

        detailed_name = f"{qualifier} {name}"

        result["detailed_ingredient"] = (
            detailed_name
        )

        result["restored_qualifier"] = qualifier
        result["changed"] = True
        result["status"] = "qualifier_restored"

        return result

    return result


# =====================================
# 3. OTOMATIK ALGORITMA TESTLERI
# =====================================

def run_unit_tests():

    cases = [

        # Eksik niteliklerin geri kazanilmasi

        (
            "1 cup powdered sugar",
            "sugar",
            "powdered sugar"
        ),
        (
            "500 grams ground beef",
            "beef",
            "ground beef"
        ),
        (
            "1 teaspoon dried oregano",
            "oregano",
            "dried oregano"
        ),
        (
            "1 cup mixed vegetables",
            "vegetables",
            "mixed vegetables"
        ),
        (
            "2 cups baking flour",
            "flour",
            "baking flour"
        ),
        (
            "3 tablespoons unsalted butter",
            "butter",
            "unsalted butter"
        ),
        (
            "3 tablespoons peanut butter",
            "butter",
            "peanut butter"
        ),
        (
            "200 grams smoked salmon",
            "salmon",
            "smoked salmon"
        ),

        # Hazirlanma bicimini malzemeye ekleme

        (
            "3 tablespoons melted butter",
            "butter",
            "butter"
        ),
        (
            "500 grams cooked beef",
            "beef",
            "beef"
        ),

        # Dogru tahminleri koru

        (
            "1 cup powdered sugar",
            "powdered sugar",
            "powdered sugar"
        ),
        (
            "1 cup brown sugar",
            "sugar",
            "brown sugar"
        ),
        (
            "1 cup dark brown sugar",
            "sugar",
            "dark brown sugar"
        ),

        # Belirsiz ifadeler

        (
            "1 cup powdered sugar or brown sugar",
            "sugar",
            "sugar"
        ),
        (
            "1 cup powdered sugar and flour",
            "sugar",
            "sugar"
        ),
        (
            "1 cup powdered sugar, sugar for topping",
            "sugar",
            "sugar"
        ),

        # Olmayan bilgiyi uretme

        (
            "1 cup flour",
            "sugar",
            "sugar"
        ),
        (
            "1 cup flour",
            None,
            None
        ),

        # Kimlik ve hazirlanma bilgisi ayrimi

        (
            "3 tablespoons melted unsalted butter",
            "butter",
            "unsalted butter"
        )
    ]

    passed = 0

    print("=== MALZEME NITELIGI TESTLERI ===")

    for text, ingredient, expected in cases:

        result = restore_ingredient_details(
            text,
            ingredient
        )

        actual = result["detailed_ingredient"]

        success = actual == expected

        passed += int(success)

        print("\nGirdi:", text)
        print("Model tahmini:", ingredient)
        print("Beklenen:", expected)
        print("Sonuc:", actual)
        print("Durum:", result["status"])
        print("Test:", "PASS" if success else "FAIL")

    print("\n=== ALGORITMA TEST SONUCLARI ===")

    print("Toplam:", len(cases))
    print("Basarili:", passed)
    print("Basarisiz:", len(cases) - passed)

    if passed != len(cases):

        raise SystemExit(
            "Algoritma testleri basarisiz."
        )


# =====================================
# 4. GERCEK MODEL TESTLERI
# =====================================

def run_model_tests():

    import spacy

    from inference_v2 import analyze_v2

    base_dir = Path(__file__).resolve().parent

    nlp = spacy.load(
        base_dir / "models" / "model-best"
    )

    cases = [

        ("1 cup powdered sugar", "powdered sugar"),
        ("1 cup brown sugar", "brown sugar"),
        ("500 grams ground beef", "ground beef"),
        ("500 grams cooked beef", "beef"),
        ("1 teaspoon dried oregano", "dried oregano"),
        ("1 cup mixed vegetables", "mixed vegetables"),
        ("2 cups baking flour", "baking flour"),
        ("200 grams smoked salmon", "smoked salmon"),
        ("3 tablespoons unsalted butter", "unsalted butter"),
        ("3 tablespoons melted butter", "butter"),
        ("3 tablespoons peanut butter", "peanut butter"),
        (
            "3 tablespoons melted unsalted butter",
            "unsalted butter"
        ),

        # Yeni genelleme ornekleri

        ("300 grams ground turkey", "ground turkey"),
        ("1 cup almond flour", "almond flour"),
        ("200 ml oat milk", "oat milk"),
        ("2 cups frozen berries", "frozen berries"),
        ("1 teaspoon dried basil", "dried basil"),
        ("2 tablespoons sesame oil", "sesame oil")
    ]

    scores = {
        "regex": {
            "before": 0,
            "after": 0,
            "improved": 0,
            "regressed": 0
        },
        "spacy": {
            "before": 0,
            "after": 0,
            "improved": 0,
            "regressed": 0
        }
    }

    print("\n=== GERCEK MODEL TESTLERI ===")

    for text, expected in cases:

        prediction = analyze_v2(text, nlp)

        print("\n" + "=" * 60)
        print("Girdi:", text)
        print("Beklenen:", expected)

        for method in ["regex", "spacy"]:

            original = prediction[method]["MALZEME"]

            details = restore_ingredient_details(
                text,
                original
            )

            improved = details["detailed_ingredient"]

            before_ok = original == expected
            after_ok = improved == expected

            scores[method]["before"] += int(before_ok)
            scores[method]["after"] += int(after_ok)

            if not before_ok and after_ok:

                scores[method]["improved"] += 1

            elif before_ok and not after_ok:

                scores[method]["regressed"] += 1

            print(f"\n{method.upper()}:")

            print("Model tahmini:", original)
            print("Ayrintili malzeme:", improved)

            print(
                "Geri eklenen nitelik:",
                details["restored_qualifier"]
            )

            print("Test:", "PASS" if after_ok else "FAIL")

    print("\n=== GERCEK MODEL TEST SONUCLARI ===")

    print("Toplam ornek:", len(cases))

    for method, score in scores.items():

        print(f"\n{method.upper()}:")

        print("Once:", score["before"])
        print("Sonra:", score["after"])

        print(
            "Duzeltilen:",
            score["improved"]
        )

        print(
            "Bozulan:",
            score["regressed"]
        )


# =====================================
# 5. ANA PROGRAM
# =====================================

if __name__ == "__main__":

    run_unit_tests()

    run_model_tests()

    print("\n=== TUM ANALIZLER TAMAMLANDI ===")
