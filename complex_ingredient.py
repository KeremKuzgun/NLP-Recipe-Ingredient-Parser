
import math
import re

from input_validation import (
    normalize_input,
    AMOUNT_PATTERN,
    MAX_INPUT_LENGTH,
    parse_number,
    validate_input
)

from preparation_extraction import PREP_WORDS

from quantity_normalization import (
    normalize_quantity,
    WORD_PATTERN
)

from unit_normalization import UNIT_ALIASES
from regex_parser import UNIT_MAP


# =====================================
# 1. ORTAK TANIMLAR
# =====================================

CONNECTOR_PATTERN = re.compile(
    r"(?<![\w-])(?:and|or|plus)(?![\w-])|,",
    re.IGNORECASE
)

SHARED_PATTERN = re.compile(
    r"^each\s+of\s+(.+)$",
    re.IGNORECASE
)

EXTRA_USAGE_PATTERN = re.compile(
    r"^more\b",
    re.IGNORECASE
)

UNCERTAIN_PATTERN = re.compile(
    r"^(?:more|less|to taste|as needed|"
    r"if needed|enough|of)\b",
    re.IGNORECASE
)

NUMBER_START = re.compile(
    r"^[+-]?\s*(?:\d|\.\d)"
)

KNOWN_UNITS = set(UNIT_MAP) | set(UNIT_ALIASES)

MEASURE_UNIT = re.compile(
    r"^(?:"
    + "|".join(
        map(
            re.escape,
            sorted(
                KNOWN_UNITS,
                key=lambda u: (-len(u), u)
            )
        )
    )
    + r")\b\.?",
    re.IGNORECASE
)


# =====================================
# 2. YARDIMCI FONKSIYONLAR
# =====================================

def clean(text):

    return re.sub(
        r"\s+", " ", text
    ).strip()


def clean_fragment(text):

    return clean(
        text.strip(" ,;")
    )


def has_ingredient(text):

    text = clean(text)

    return bool(
        text
        and text[0].isalpha()
        and not UNCERTAIN_PATTERN.match(text)
        and not MEASURE_UNIT.fullmatch(text)
        and not WORD_PATTERN.fullmatch(text)
        and not PREP_WORDS.fullmatch(text)
        and validate_input(text)["valid"]
    )


# =====================================
# 3. BIRIMLI VE BIRIMSIZ MIKTAR
# =====================================

def extract_measurement(text):

    text = normalize_quantity(
        clean_fragment(text)
    )

    amount = AMOUNT_PATTERN.match(text)

    if not amount:
        return None

    try:

        values = [
            parse_number(amount.group("qty"))
        ]

        if amount.group("end") is not None:

            values.append(
                parse_number(amount.group("end"))
            )

        if not all(
            math.isfinite(v) and v >= 0
            for v in values
        ):
            return None

    except (
        ValueError,
        ZeroDivisionError,
        OverflowError,
        TypeError
    ):
        return None

    tail = text[amount.end():]

    remaining = tail.strip()

    unit = MEASURE_UNIT.match(remaining)

    # Birimsiz miktar ile malzeme arasinda
    # bosluk bulunmali.
    #
    # 3 eggs -> kabul
    # 1e3 eggs -> reddet
    # 2% milk -> otomatik miktar cikarma

    if (
        unit is None
        and tail
        and not tail[0].isspace()
    ):
        return None

    if remaining.startswith(
        ("-", "+", "/", ".")
    ):
        return None

    unit_text = unit.group() if unit else None

    ingredient = (
        remaining[unit.end():].strip()
        if unit
        else remaining
    )

    ingredient = re.sub(
        r"^of(?:\s+|$)",
        "",
        ingredient,
        flags=re.IGNORECASE
    ).strip()

    measurement = clean(
        text[:amount.end()]
        + (" " + unit_text if unit_text else "")
    )

    return {
        "measurement": measurement,
        "quantity": amount.group("qty"),
        "range_end": amount.group("end"),
        "unit": unit_text,
        "ingredient_text": ingredient
    }


def valid_fragment(text, measurement):

    if measurement is not None:

        return (
            has_ingredient(
                measurement["ingredient_text"]
            )
            and validate_input(text)["valid"]
        )

    return (
        not NUMBER_START.match(
            normalize_quantity(text)
        )
        and has_ingredient(text)
    )


# =====================================
# 4. UST SEVIYE BAGLACLARI BUL
# =====================================

def find_connectors(text):

    # Hazirlanma ifadelerindeki baglaclari
    # gecici olarak maskele.

    masked = PREP_WORDS.sub(
        lambda m: " " * len(m.group()),
        text
    )

    depth = 0
    depths = []

    for char in text:

        depths.append(depth)

        if char in "([":
            depth += 1

        elif char in ")]":
            depth -= 1

            if depth < 0:
                return None

    if depth != 0:
        return None

    connectors = []

    for match in CONNECTOR_PATTERN.finditer(masked):

        start, end = match.span()

        if depths[start] > 0:
            continue

        connector = match.group().lower()

        # Virgulu sadece arkasinda miktar
        # ifadesi varsa ayirici kabul et.

        if connector == ",":

            tail = normalize_quantity(
                text[end:].strip()
            )

            if not NUMBER_START.match(tail):
                continue

        connectors.append({
            "connector": connector,
            "start": start,
            "end": end
        })

    return connectors


# =====================================
# 5. KARMAŞIK MALZEME ANALIZI
# =====================================

def analyze_complex_ingredient(text):

    result = {
        "original_input": text,
        "analysis_text": None,
        "structure": "single_or_unresolved",
        "segments": [],
        "shared_measurement": None,
        "extra_usage": None,
        "requires_review": False,
        "warnings": []
    }

    def review(structure, warning):

        result["structure"] = structure

        result["requires_review"] = True

        result["warnings"].append(warning)

        return result

    # Temel girdi sinirlari.

    if (
        not isinstance(text, str)
        or not text.strip()
        or len(text) > MAX_INPUT_LENGTH
        or "\n" in text
        or "\r" in text
    ):

        return review(
            "invalid_input",
            "Geçersiz malzeme satırı."
        )

    normalized = normalize_input(text)

    result["analysis_text"] = normalized

    connectors = find_connectors(normalized)

    if connectors is None:

        return review(
            "ambiguous",
            "Parantez yapısı çözümlenemedi."
        )

    if not connectors:

        result["segments"] = [normalized]

        return result

    if len(connectors) > 1:

        result["segments"] = [normalized]

        return review(
            "complex",
            "Birden fazla bağlantı ifadesi var."
        )

    item = connectors[0]

    connector = item["connector"]

    left = clean_fragment(
        normalized[:item["start"]]
    )

    right = clean_fragment(
        normalized[item["end"]:]
    )

    result["segments"] = [left, right]

    if not left or not right:

        return review(
            "ambiguous",
            "Bağlacın bir tarafı eksik."
        )

    first = extract_measurement(left)

    second = extract_measurement(right)

    left_ok = valid_fragment(left, first)

    right_ok = valid_fragment(right, second)

    # =================================
    # 6. EK KULLANIM BILGISI
    # =================================

    if (
        connector == "plus"
        and EXTRA_USAGE_PATTERN.match(right)
    ):

        if not left_ok:

            return review(
                "ambiguous",
                "Ana malzeme eksik veya geçersiz."
            )

        result.update(
            structure="extra_usage",
            extra_usage=right,
            segments=[left]
        )

        result["warnings"].append(
            "Ek kullanımın sayısal miktarı bilinmiyor."
        )

        return result

    # =================================
    # 7. ALTERNATIF MALZEMELER
    # =================================

    if connector == "or":

        if first and left_ok and right_ok:

            result["structure"] = "alternatives"

            if second is None:

                result["warnings"].append(
                    "İkinci alternatife miktar atanmadı."
                )

            return result

        return review(
            "ambiguous",
            "Alternatifin miktarı veya malzemesi "
            "eksik ya da belirsiz."
        )

    # =================================
    # 8. ORTAK MIKTAR
    # =================================

    if (
        connector == "and"
        and first
        and left_ok
        and second is None
    ):

        shared = SHARED_PATTERN.match(
            first["ingredient_text"]
        )

        if (
            shared
            and has_ingredient(shared.group(1))
            and right_ok
            and not re.search(r"\d", right)
        ):

            result.update(
                structure="shared_amount",
                shared_measurement=first["measurement"],
                segments=[
                    clean(shared.group(1)),
                    right
                ]
            )

            return result

    # =================================
    # 9. BIRDEN FAZLA MIKTAR
    # =================================

    if first and second:

        if not left_ok or not right_ok:

            return review(
                "multiple_measurements",
                "Malzeme-ölçü ilişkisi eksik "
                "veya belirsiz."
            )

        first_name = first[
            "ingredient_text"
        ].casefold()

        second_name = second[
            "ingredient_text"
        ].casefold()

        if first_name == second_name:

            result["structure"] = (
                "multiple_measurements"
            )

            result["warnings"].append(
                "Ölçüler ayrı saklandı; "
                "toplama yapılmadı."
            )

        else:

            result["structure"] = (
                "separate_measurements"
            )

        return result

    # =================================
    # 10. BELIRSIZ DURUMLAR
    # =================================

    return review(
        "ambiguous",
        "Birleşik ifade güvenilir biçimde "
        "ayrıştırılamadı."
    )


# =====================================
# 11. ORIJINAL 30 YAPI TESTI
# =====================================

TEST_CASES = [

    ("1 cup milk or oat milk", "alternatives"),

    (
        "2 cups chicken broth or vegetable broth",
        "alternatives"
    ),

    (
        "3 tablespoons butter or 3 tablespoons oil",
        "alternatives"
    ),

    (
        "1 cup flour plus 2 tablespoons flour",
        "multiple_measurements"
    ),

    (
        "1 cup plus 2 tablespoons flour",
        "multiple_measurements"
    ),

    (
        "2 cups milk and 1 tablespoon milk",
        "multiple_measurements"
    ),

    (
        "2 tablespoons olive oil and 1 teaspoon vinegar",
        "separate_measurements"
    ),

    (
        "1 cup milk, 2 tablespoons cream",
        "separate_measurements"
    ),

    (
        "2 cups flour plus 1 cup sugar",
        "separate_measurements"
    ),

    (
        "1/2 cup each of milk and water",
        "shared_amount"
    ),

    (
        "2 tablespoons each of oil and vinegar",
        "shared_amount"
    ),

    (
        "1 cup sugar, plus more for dusting",
        "extra_usage"
    ),

    (
        "2 tablespoons oil plus more for frying",
        "extra_usage"
    ),

    (
        "2 cups peeled and chopped potatoes",
        "single_or_unresolved"
    ),

    (
        "1 can beans, drained and rinsed",
        "single_or_unresolved"
    ),

    (
        "2 cups half-and-half",
        "single_or_unresolved"
    ),

    (
        "1 cup all-purpose flour",
        "single_or_unresolved"
    ),

    (
        "3 tablespoons melted butter",
        "single_or_unresolved"
    ),

    (
        "2 cups cooked brown rice",
        "single_or_unresolved"
    ),

    (
        "2 (14-ounce) cans tomatoes",
        "single_or_unresolved"
    ),

    (
        "2 tablespoons olive oil (or more to taste)",
        "single_or_unresolved"
    ),

    ("Salt and pepper to taste", "ambiguous"),

    ("1 cup macaroni and cheese", "ambiguous"),

    ("2 cups milk or more", "ambiguous"),

    ("1 cup or 2 cups milk", "ambiguous"),

    # Bu testin beklenen sonucu guncellendi.

    (
        "2 cups milk and 3 eggs",
        "separate_measurements"
    ),

    (
        "1 cup milk or cream and 2 tablespoons sugar",
        "complex"
    ),

    ("1 cup sugar (optional", "ambiguous"),

    ("", "invalid_input"),

    (None, "invalid_input")
]


# =====================================
# 12. YENI 20 REGRESYON TESTI
# =====================================

REGRESSION_CASES = [

    ("1 cup milk or 2 cups", "ambiguous"),

    (
        "3 eggs and 2 bananas",
        "separate_measurements"
    ),

    (
        "1 cup milk, 3 eggs",
        "separate_measurements"
    ),

    ("1 cup milk or cup", "ambiguous"),

    ("1 cup milk or 2 cups of", "ambiguous"),

    ("1 cup milk or 2", "ambiguous"),

    ("1 cup milk or 1/0 cup cream", "ambiguous"),

    ("1 cup milk or 1e3 eggs", "ambiguous"),

    ("1 cup milk or -2 eggs", "ambiguous"),

    ("1 cup milk or 3 eggs", "alternatives"),

    ("1 cup milk or 2g", "ambiguous"),

    ("1 cup milk, 1/0 cup cream", "ambiguous"),

    ("1 cup plus more for dusting", "ambiguous"),

    ("2 eggs and 3", "multiple_measurements"),

    ("1 cup milk or 2% milk", "ambiguous"),

    ("1 cup milk or 2 cups, chilled", "ambiguous"),

    ("1 cup milk or Two cups", "ambiguous"),

    ("1 cup milk or 2 L", "ambiguous"),

    (
        "Two eggs and three bananas",
        "separate_measurements"
    ),

    ("1 cup milk or 2 L water", "alternatives")
]


# =====================================
# 13. AYRINTILI CIKTI TESTLERI
# =====================================

DETAIL_CASES = [

    (
        "1 cup milk or oat milk",
        "segments",
        ["1 cup milk", "oat milk"]
    ),

    (
        "2 tablespoons olive oil and 1 teaspoon vinegar",
        "segments",
        [
            "2 tablespoons olive oil",
            "1 teaspoon vinegar"
        ]
    ),

    (
        "1/2 cup each of milk and water",
        "shared_measurement",
        "1/2 cup"
    ),

    (
        "1/2 cup each of milk and water",
        "segments",
        ["milk", "water"]
    ),

    (
        "1 cup sugar, plus more for dusting",
        "extra_usage",
        "more for dusting"
    ),

    (
        "1 cup plus 2 tablespoons flour",
        "requires_review",
        True
    ),

    (
        "Salt and pepper to taste",
        "requires_review",
        True
    ),

    (
        "2 cups peeled and chopped potatoes",
        "segments",
        ["2 cups peeled and chopped potatoes"]
    ),

    # Yeni ayrintili testler.

    (
        "1 cup milk or 2 cups",
        "requires_review",
        True
    ),

    (
        "2 cups milk and 3 eggs",
        "segments",
        ["2 cups milk", "3 eggs"]
    ),

    (
        "3 eggs and 2 bananas",
        "requires_review",
        False
    ),

    (
        "2 eggs and 3",
        "requires_review",
        True
    ),

    (
        "1 cup milk or 1/0 cup cream",
        "requires_review",
        True
    ),

    (
        "1 cup milk or 2 L",
        "requires_review",
        True
    )
]


MEASUREMENT_CASES = [

    (
        "3 eggs",
        {
            "measurement": "3",
            "quantity": "3",
            "range_end": None,
            "unit": None,
            "ingredient_text": "eggs"
        }
    ),

    (
        "2 cups",
        {
            "measurement": "2 cups",
            "quantity": "2",
            "range_end": None,
            "unit": "cups",
            "ingredient_text": ""
        }
    )
]


# =====================================
# 14. TEST PROGRAMI
# =====================================

def run_tests():

    checks = []

    print("=== ORIJINAL YAPI TESTLERI ===")

    for text, expected in TEST_CASES:

        actual = analyze_complex_ingredient(
            text
        )["structure"]

        checks.append(
            (repr(text), expected, actual)
        )

    print("=== REGRESYON TESTLERI ===")

    for text, expected in REGRESSION_CASES:

        actual = analyze_complex_ingredient(
            text
        )["structure"]

        checks.append(
            (repr(text), expected, actual)
        )

    for text, field, expected in DETAIL_CASES:

        actual = analyze_complex_ingredient(
            text
        )[field]

        checks.append(
            (f"{text} | {field}", expected, actual)
        )

    for text, expected in MEASUREMENT_CASES:

        actual = extract_measurement(text)

        checks.append(
            (f"Olcu analizi: {text}", expected, actual)
        )

    passed = 0

    for label, expected, actual in checks:

        success = expected == actual

        passed += int(success)

        print(
            f"{'PASS' if success else 'FAIL'}"
            f" | {label}"
        )

        if not success:

            print("Beklenen:", expected)

            print("Sonuc:", actual)

    print("\n=== GENEL TEST SONUCLARI ===")

    print("Orijinal yapi testi:", len(TEST_CASES))

    print("Yeni regresyon testi:", len(REGRESSION_CASES))

    print(
        "Ayrintili cikti testi:",
        len(DETAIL_CASES)
    )

    print(
        "Olcu cikarma testi:",
        len(MEASUREMENT_CASES)
    )

    print("Toplam:", len(checks))

    print("Basarili:", passed)

    print("Basarisiz:", len(checks) - passed)

    if passed != len(checks):

        raise SystemExit(1)

    print("\nTUM TESTLER BASARILI.")


if __name__ == "__main__":

    run_tests()
