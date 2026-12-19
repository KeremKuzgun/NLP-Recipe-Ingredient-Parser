import re


UNICODE_FRACTIONS = {
    "½": "1/2",
    "¼": "1/4",
    "¾": "3/4",
    "⅓": "1/3",
    "⅔": "2/3",
    "⅛": "1/8",
    "⅜": "3/8",
    "⅝": "5/8",
    "⅞": "7/8",
    "⅙": "1/6",
    "⅚": "5/6"
}


# 0-20 arasindaki sayilar

NUMBER_WORDS = [
    "zero", "one", "two", "three",
    "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven",
    "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty"
]

WORD_AMOUNTS = {
    word: str(number)
    for number, word in enumerate(NUMBER_WORDS)
}


# Ozel miktar ifadeleri

WORD_AMOUNTS.update({
    "a": "1",
    "an": "1",
    "a dozen": "12",
    "one dozen": "12",
    "dozen": "12",
    "half a dozen": "6",
    "half": "1/2",
    "a half": "1/2",
    "one half": "1/2",
    "quarter": "1/4",
    "a quarter": "1/4",
    "one quarter": "1/4",
    "one fourth": "1/4",
    "three quarters": "3/4",
    "three fourths": "3/4",
    "one third": "1/3",
    "a third": "1/3",
    "two thirds": "2/3",
    "one eighth": "1/8",
    "three eighths": "3/8"
})


# Karisik kesirli miktarlar
# Ornek: two and a half -> 2 1/2

for number, word in enumerate(
    NUMBER_WORDS[1:], start=1
):

    for phrase, fraction in [
        ("a half", "1/2"),
        ("one half", "1/2"),
        ("a quarter", "1/4"),
        ("one quarter", "1/4"),
        ("three quarters", "3/4")
    ]:

        WORD_AMOUNTS[
            f"{word} and {phrase}"
        ] = f"{number} {fraction}"


# Uzun ifadeler once kontrol edilir.

WORD_PATTERN = re.compile(
    r"^(?:"
    + "|".join(
        r"[ -]+".join(
            map(re.escape, phrase.split())
        )
        for phrase in sorted(
            WORD_AMOUNTS,
            key=len,
            reverse=True
        )
    )
    + r")(?!\w)",
    re.IGNORECASE
)


RANGE_SEPARATOR = re.compile(
    r"^(?:\s+to\s+|\s*[-–—]\s*)",
    re.IGNORECASE
)


def normalize_quantity(text):

    if not isinstance(text, str):
        return text

    # 1. Unicode kesirleri standartlastir

    chars = re.escape(
        "".join(UNICODE_FRACTIONS)
    )

    text = re.sub(
        rf"(?<=\d)(?=[{chars}])",
        " ",
        text
    )

    text = "".join(
        UNICODE_FRACTIONS.get(char, char)
        for char in text
    )

    text = text.replace("⁄", "/")

    text = re.sub(
        r"\s+", " ", text
    ).strip()

    # 2. Yanlis donusturulmaması gereken ifadeler

    if re.match(
        r"^(?:half[ -]+and[ -]+half|"
        r"a\s+(?:la|few|little|bit|couple))\b",
        text,
        re.IGNORECASE
    ):

        return text

    # 3. Bastaki yazili miktari bul

    first = WORD_PATTERN.match(text)

    if not first:
        return text

    def value(match):

        key = re.sub(
            r"[ -]+",
            " ",
            match.group().lower()
        )

        return WORD_AMOUNTS[key]

    amount = value(first)

    remaining = text[first.end():]

    # 4. Yazili miktar araliklari
    # Ornek: two to four -> 2-4

    separator = RANGE_SEPARATOR.match(
        remaining
    )

    if separator:

        second = WORD_PATTERN.match(
            remaining[separator.end():]
        )

        if second:

            amount += "-" + value(second)

            remaining = remaining[
                separator.end() + second.end():
            ]

    # Malzeme isminin bir parcasini
    # yanlislikla miktara donusturme.

    if not remaining or not remaining[0].isspace():
        return text

    remaining = remaining.strip()

    # 5. Half a cup / half an onion

    if "/" in amount:

        remaining = re.sub(
            r"^(?:of\s+)?(?:a|an)\s+",
            "",
            remaining,
            flags=re.IGNORECASE
        )

    if not remaining:
        return text

    return f"{amount} {remaining}"


# =====================================
# OTOMATIK TESTLER
# =====================================

if __name__ == "__main__":

    test_cases = [

        (
            "A pinch of sea salt",
            "1 pinch of sea salt"
        ),
        (
            "An egg",
            "1 egg"
        ),
        (
            "Half a cup of warm milk",
            "1/2 cup of warm milk"
        ),
        (
            "Half an onion",
            "1/2 onion"
        ),
        (
            "Two tablespoons of melted butter",
            "2 tablespoons of melted butter"
        ),
        (
            "One and a half cups flour",
            "1 1/2 cups flour"
        ),
        (
            "Three quarters of a cup milk",
            "3/4 cup milk"
        ),
        (
            "A dozen eggs",
            "12 eggs"
        ),
        (
            "Half a dozen eggs",
            "6 eggs"
        ),
        (
            "Two to four cloves of garlic",
            "2-4 cloves of garlic"
        ),
        (
            "One-half teaspoon salt",
            "1/2 teaspoon salt"
        ),
        (
            "⅔ cup walnuts",
            "2/3 cup walnuts"
        ),
        (
            "1½ cups flour",
            "1 1/2 cups flour"
        ),
        (
            "½–¾ cup cream",
            "1/2–3/4 cup cream"
        ),
        (
            "1⁄2 cup milk",
            "1/2 cup milk"
        ),

        # Mevcut gecerli ifadeleri koruma testleri

        (
            "1 1/4 cups flour",
            "1 1/4 cups flour"
        ),
        (
            "2 cups half-and-half",
            "2 cups half-and-half"
        ),
        (
            "Half-and-half",
            "Half-and-half"
        ),
        (
            "A few basil leaves",
            "A few basil leaves"
        ),
        (
            "Two-percent milk",
            "Two-percent milk"
        ),
        (
            "Salt to taste",
            "Salt to taste"
        ),
        (
            "2 cups milk",
            "2 cups milk"
        )
    ]

    passed = 0

    print("=== MIKTAR NORMALIZASYONU TESTLERI ===")

    for original, expected in test_cases:

        actual = normalize_quantity(original)

        success = actual == expected

        if success:
            passed += 1

        print("\nOrijinal:", original)
        print("Beklenen:", expected)
        print("Sonuc:", actual)
        print("Test:", "PASS" if success else "FAIL")

    print("\n=== TEST SONUCLARI ===")

    print("Toplam test:", len(test_cases))
    print("Basarili:", passed)
    print("Basarisiz:", len(test_cases) - passed)

    print(
        "Basari orani:",
        round(passed / len(test_cases) * 100, 2),
        "%"
    )
