
import re
import unicodedata

from input_validation import (
    MAX_INPUT_LENGTH,
    validate_input,
    normalize_input
)

from quantity_normalization import normalize_quantity


# =====================================
# 1. GUVENLIK SINIRLARI
# =====================================

MAX_BRACKET_DEPTH = 8
MAX_DIGIT_RUN = 32

BRACKETS = {
    ")": "(",
    "]": "["
}

DECIMAL = r"(?:\d+(?:\.\d+)?|\.\d+)"

SCIENTIFIC_AMOUNT = re.compile(
    rf"^(?:{DECIMAL}\s*(?:-|to)\s*)?"
    rf"{DECIMAL}[eE][+-]?\d+",
    re.IGNORECASE
)


# =====================================
# 2. SINIR VE KARAKTER KONTROLLERI
# =====================================

def boundary_errors(text):

    if not isinstance(text, str) or not text:

        return [
            "Lütfen bir malzeme satırı girin."
        ]

    if len(text) > MAX_INPUT_LENGTH:

        return [
            "En fazla 500 karakter girebilirsiniz."
        ]

    # Gorunmez kontrol karakterleri,
    # satir sonlari ve yonlendirme karakterleri.

    if any(
        unicodedata.category(char) in {
            "Cc", "Cf", "Cs", "Zl", "Zp"
        }
        for char in text
    ):

        return [
            "Satır sonu veya görünmez kontrol "
            "karakteri kullanılamaz."
        ]

    # Asiri buyuk sayilari, sayisal islem
    # yapilmadan once engelle.

    if re.search(
        r"\d{" + str(MAX_DIGIT_RUN + 1) + r",}",
        text
    ):

        return [
            "Bir sayı en fazla 32 ardışık "
            "basamak içerebilir."
        ]

    # Stack kullanarak parantezlerin
    # dogru sirayla kapanmasini kontrol et.

    stack = []

    for char in text:

        if char in "([":

            stack.append(char)

            if len(stack) > MAX_BRACKET_DEPTH:

                return [
                    "Parantez iç içe geçme "
                    "sınırı aşıldı."
                ]

        elif char in BRACKETS:

            if (
                not stack
                or stack[-1] != BRACKETS[char]
            ):

                return [
                    "Parantezler yanlış sırayla "
                    "kapanıyor."
                ]

            stack.pop()

        elif char in "{}":

            return [
                "Süslü parantez desteklenmiyor."
            ]

    if stack:

        return [
            "Kapatılmamış parantez var."
        ]

    return []


# =====================================
# 3. ORTAK GIRDI HAZIRLAMA
# =====================================

def prepare_analysis_input(text):

    result = {
        "original_input": text,
        "analysis_input": None,
        "valid": False,
        "errors": boundary_errors(text),
        "warnings": [],
        "changed": False
    }

    if result["errors"]:

        return result

    # Orijinal girdiyi dogrula.

    original_check = validate_input(text)

    result["errors"] = list(
        original_check["errors"]
    )

    result["warnings"] = list(
        original_check["warnings"]
    )

    if not original_check["valid"]:

        return result

    # Ortak miktar normalizasyonu.

    canonical = normalize_quantity(
        normalize_input(text)
    )

    result["analysis_input"] = canonical

    result["changed"] = canonical != text

    # Normalizasyon sonrasinda guvenlik
    # sinirlarini tekrar kontrol et.

    result["errors"] = boundary_errors(
        canonical
    )

    if result["errors"]:

        return result

    if SCIENTIFIC_AMOUNT.match(canonical):

        result["errors"].append(
            "Bilimsel sayı gösterimi "
            "desteklenmiyor."
        )

        return result

    # Normalize edilmis metni dogrula.

    checked = validate_input(canonical)

    result["errors"] = list(
        checked["errors"]
    )

    result["warnings"] = list(
        dict.fromkeys(
            result["warnings"]
            + checked["warnings"]
        )
    )

    result["valid"] = (
        checked["valid"]
        and not result["errors"]
    )

    return result


# =====================================
# 4. GUVENLI V2 ANALIZI
# =====================================

def analyze_checked_v2(text, nlp):

    prepared = prepare_analysis_input(text)

    if not prepared["valid"]:

        return {
            **prepared,
            "prediction": None
        }

    from inference_v2 import analyze_v2

    try:

        prediction = analyze_v2(
            prepared["analysis_input"],
            nlp
        )

    except OverflowError:

        return {
            **prepared,
            "valid": False,
            "errors": [
                "Miktar sayısal işlem sınırını aştı."
            ],
            "prediction": None
        }

    return {
        **prepared,
        "prediction": prediction
    }


# =====================================
# 5. ONCEKI GECERLI GIRDI TESTLERI
# =====================================

VALID_CASES = [

    (
        "1 / 2 cup milk",
        (0.5, None), "cup", "milk"
    ),

    (
        "\u2155 cup sugar",
        (0.2, None), "cup", "sugar"
    ),

    (
        "2\u22124 cups flour",
        (2, 4), "cup", "flour"
    ),

    (
        "1\u22152 cup milk",
        (0.5, None), "cup", "milk"
    ),

    (
        "1\u20442 cup milk",
        (0.5, None), "cup", "milk"
    ),

    (
        "1\u00bd cups flour",
        (1.5, None), "cup", "flour"
    ),

    (
        "\u00bd\u2013\u00be cup cream",
        (0.5, 0.75), "cup", "cream"
    ),

    (
        "Two to four cloves of garlic",
        (2, 4), "clove", "garlic"
    ),

    (
        "Half a cup of warm milk",
        (0.5, None), "cup", "milk"
    ),

    (
        "250g flour",
        (250, None), "gram", "flour"
    ),

    (
        "3 large eggs",
        (3, None), None, "eggs"
    ),

    (
        "Salt to taste",
        None, None, "salt"
    ),

    (
        "2 cups half-and-half",
        (2, None), "cup", "half-and-half"
    )
]


# =====================================
# 6. ONCEKI GECERSIZ GIRDI TESTLERI
# =====================================

INVALID_CASES = [

    "1e3 cups milk",

    "2.5E-2 cups milk",

    "1e+3 cups milk",

    "1-2e3 cups milk",

    "1 / 0 cup milk",

    "\u22122 cups sugar",

    "2\u2212\u22124 cups flour",

    "2.5.6 cups milk",

    "Half a cup",

    "2 cups milk\n3 eggs",

    "9" * 310 + " cups milk",

    None
]


# =====================================
# 7. YENI SINIR VE GUVENLIK TESTLERI
# =====================================

BOUNDARY_CASES = [

    # Hatali parantezler.

    ("1 cup milk ([)]", False),

    ("1 cup milk (optional", False),

    ("1 cup milk )", False),

    ("1 cup milk [optional)", False),

    # Gecerli parantezler.

    ("1 cup milk (optional [cold])", True),

    ("1 (15-ounce) can black beans", True),

    ("1 cup milk (cold) [optional]", True),

    # Ic ice parantez siniri.

    (
        "1 cup milk "
        + "(" * 8
        + "cold"
        + ")" * 8,
        True
    ),

    (
        "1 cup milk "
        + "(" * 9
        + "cold"
        + ")" * 9,
        False
    ),

    ("1 cup milk {cold}", False),

    # Gorunmez ve kontrol karakterleri.

    ("1 cup milk\x00", False),

    ("1 cup mi\u200blk", False),

    ("1 cup milk\u202e", False),

    ("1 cup milk\u2028", False),

    ("1 cup milk\n", False),

    ("1 cup\tmilk", False),

    # Unicode normal bosluk ve harfler.

    ("1 cup\u00a0milk", True),

    # Sayisal sinirlar.

    ("9" * 32 + " cups milk", True),

    ("9" * 33 + " cups milk", False),

    # Karakter uzunlugu sinirlari.

    ("1 cup milk " + "a" * 490, False),

    ("1 cup milk " + "a" * 489, True),

    ("1 cup jalape\u00f1o", True)
]


# =====================================
# 8. OTOMATIK TEST PROGRAMI
# =====================================

def run_tests():

    from inference_v2 import (
        preprocess_v2,
        postprocess_v2
    )

    from evaluate import get_regex_prediction

    checks = []

    # Onceki gecerli girdileri koru.

    for text, amount, unit, ingredient in VALID_CASES:

        prepared = prepare_analysis_input(text)

        actual = None

        if prepared["valid"]:

            pre = preprocess_v2(
                prepared["analysis_input"]
            )

            actual = postprocess_v2(
                get_regex_prediction(
                    pre["normalized_input"]
                ),
                pre["compound_metadata"]
            )

        expected = {
            "MIKTAR": amount,
            "BIRIM": unit,
            "MALZEME": ingredient
        }

        checks.append((
            "Eski gecerli: " + text,
            actual == expected
        ))

    # Onceki gecersiz girdileri kontrol et.

    for text in INVALID_CASES:

        prepared = prepare_analysis_input(text)

        checks.append((
            "Eski gecersiz: " + repr(text)[:70],
            not prepared["valid"]
            and bool(prepared["errors"])
        ))

    # Yeni sinir ve parantez testleri.

    for text, expected in BOUNDARY_CASES:

        result = prepare_analysis_input(text)

        checks.append((
            "Sinir: " + repr(text)[:70],
            result["valid"] == expected
        ))

    # Gecersiz girdiler, model yuklenmeden
    # ve calistirilmadan reddedilmeli.

    for text in [

        "1 cup milk ([)]",

        "9" * 310 + " cups milk"

    ]:

        result = analyze_checked_v2(
            text,
            None
        )

        checks.append((
            "Model oncesi engelleme: "
            + repr(text)[:50],

            not result["valid"]
            and result["prediction"] is None
        ))

    for label, ok in checks:

        print(
            ("PASS" if ok else "FAIL")
            + " | "
            + label
        )

    passed = sum(
        ok for _, ok in checks
    )

    print("\n=== GENEL TEST SONUCLARI ===")

    print(
        "Eski testler:",
        len(VALID_CASES) + len(INVALID_CASES)
    )

    print(
        "Yeni sinir testleri:",
        len(BOUNDARY_CASES)
    )

    print("Model oncesi engelleme:", 2)

    print("Toplam:", len(checks))

    print("Basarili:", passed)

    print("Basarisiz:", len(checks) - passed)

    if passed != len(checks):

        raise SystemExit(1)


# =====================================
# 9. ANA PROGRAM
# =====================================

if __name__ == "__main__":

    run_tests()
