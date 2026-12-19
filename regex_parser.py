import re
from fractions import Fraction


# Olcu birimleri ve standart karsiliklari
UNIT_GROUPS = {
    "cup": ["cup", "cups"],
    "tablespoon": ["tablespoon", "tablespoons", "tbsp", "tbs"],
    "teaspoon": ["teaspoon", "teaspoons", "tsp"],
    "pound": ["pound", "pounds", "lb", "lbs"],
    "ounce": ["ounce", "ounces", "oz"],
    "gram": ["gram", "grams", "g"],
    "kilogram": ["kilogram", "kilograms", "kg"],
    "milliliter": ["milliliter", "milliliters", "ml"],
    "liter": ["liter", "liters"],
    "clove": ["clove", "cloves"],
    "pinch": ["pinch", "pinches"],
    "sprig": ["sprig", "sprigs"],
    "bunch": ["bunch", "bunches"],
    "slice": ["slice", "slices"],
    "head": ["head", "heads"],
    "quart": ["quart", "quarts"],
    "stalk": ["stalk", "stalks"],
    "pint": ["pint", "pints"],
    "piece": ["piece", "pieces"],
    "stick": ["stick", "sticks"],
    "fillet": ["fillet", "fillets"],
    "dash": ["dash", "dashes"],
    "can": ["can", "cans"],
    "package": ["package", "packages"],
    "handful": ["handful", "handfuls"],
    "bottle": ["bottle", "bottles"],
    "drop": ["drop", "drops"],
    "inch": ["inch", "inches"],
    "packet": ["packet", "packets"],
    "box": ["box", "boxes"],
    "bag": ["bag", "bags"]
}

UNIT_MAP = {
    alias: standard
    for standard, aliases in UNIT_GROUPS.items()
    for alias in aliases
}

UNIT_PATTERN = "|".join(
    re.escape(unit)
    for unit in sorted(UNIT_MAP, key=len, reverse=True)
)

# Unicode kesirler
UNICODE_FRACTIONS = {
    "½": "1/2",
    "¼": "1/4",
    "¾": "3/4",
    "⅓": "1/3",
    "⅔": "2/3",
    "⅛": "1/8",
    "⅜": "3/8",
    "⅝": "5/8",
    "⅞": "7/8"
}

# Malzeme adindan ayrilabilecek temel sifatlar
DESCRIPTORS = [
    "medium-sized",
    "medium-size",
    "finely chopped",
    "roughly chopped",
    "thinly sliced",
    "freshly grated",
    "freshly ground",
    "chopped",
    "sliced",
    "diced",
    "minced",
    "peeled",
    "grated",
    "crushed",
    "cooked",
    "pureed",
    "large",
    "medium",
    "small",
    "fresh"
]

DESCRIPTOR_PATTERN = "|".join(
    re.escape(word)
    for word in sorted(DESCRIPTORS, key=len, reverse=True)
)

# Tam sayi, ondalik, kesir ve karisik kesir
NUMBER_PATTERN = (
    r"(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?|\.\d+)"
)

QUANTITY_PATTERN = re.compile(
    rf"^(?P<qty>{NUMBER_PATTERN})"
    rf"(?:\s*(?:-|–|—|\bto\b)\s*"
    rf"(?P<range_end>{NUMBER_PATTERN}))?"
    rf"(?![\d/.])",
    re.IGNORECASE
)


def normalize_fractions(text):
    for symbol, value in UNICODE_FRACTIONS.items():
        text = text.replace(symbol, " " + value)

    return re.sub(r"\s+", " ", text).strip()


def parse_number(value):
    if not value:
        return None

    try:
        parts = value.split()

        return float(sum(Fraction(part) for part in parts))

    except (ValueError, ZeroDivisionError):
        return None


def extract_ingredient(text):
    # Parantez icindeki aciklamalari kaldir
    text = re.sub(r"\([^)]*\)", "", text)

    # Virgul ve noktali virgul sonrasi aciklamalar
    text = re.split(r"[,;]", text, maxsplit=1)[0]

    # Alternatif malzemeler
    text = re.split(
        r"\s+or\s+",
        text,
        maxsplit=1,
        flags=re.IGNORECASE
    )[0]

    # Sondaki hazirlama aciklamalari
    text = re.sub(
        r"\s+(?:to taste|as needed|for garnish|"
        r"for serving|optional)\s*$",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Bastaki temel sifatlari kaldir
    while True:
        cleaned = re.sub(
            rf"^(?:{DESCRIPTOR_PATTERN})\s+",
            "",
            text.strip(),
            count=1,
            flags=re.IGNORECASE
        )

        if cleaned == text.strip():
            break

        text = cleaned

    return text.strip(" ,.;-")


def parse_ingredient(text):
    result = {
        "qty": None,
        "range_end": None,
        "unit": "",
        "name": ""
    }

    if not isinstance(text, str) or not text.strip():
        return result

    text = normalize_fractions(text.lower())

    # 1. Miktari bul
    quantity_match = QUANTITY_PATTERN.match(text)

    if quantity_match:
        qty = parse_number(quantity_match.group("qty"))

        if qty is not None:
            result["qty"] = qty

            result["range_end"] = parse_number(
                quantity_match.group("range_end")
            )

            text = text[quantity_match.end():].strip()

    # 2. Olcu birimini bul
    unit_match = re.match(
        rf"^({UNIT_PATTERN})\b\.?",
        text,
        flags=re.IGNORECASE
    )

    if unit_match:
        raw_unit = unit_match.group(1).lower()

        result["unit"] = UNIT_MAP[raw_unit]

        text = text[unit_match.end():].strip()

        text = re.sub(r"^of\s+", "", text)

    # 3. Malzeme adini bul
    result["name"] = extract_ingredient(text)

    return result


# Ornek girdiler ile test
if __name__ == "__main__":

    examples = [
        "2 cups milk",
        "1 tablespoon olive oil",
        "3 large eggs",
        "1/2 teaspoon salt",
        "1 1/4 cups flour",
        "250 grams butter",
        "2-3 tablespoons olive oil",
        "1.5 cups sugar",
        "Salt to taste",
        "2 stalks celery, chopped coarse",
        "1 medium-size onion, peeled and chopped",
        "1 1/2 tablespoons vegetable oil",
        "1 cup chopped tomatoes",
        "½ cup milk",
        "Fresh parsley for garnish"
    ]

    print("=== REGEX INGREDIENT PARSER ===")

    for example in examples:
        result = parse_ingredient(example)

        print("\nInput:", example)
        print("Miktar:", result["qty"])
        print("Aralik sonu:", result["range_end"])
        print("Birim:", result["unit"])
        print("Malzeme:", result["name"])

    print("\n=== TEST TAMAMLANDI ===")
