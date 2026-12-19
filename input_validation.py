
import re
from fractions import Fraction

from regex_parser import UNIT_PATTERN


MAX_INPUT_LENGTH = 500
LARGE_QUANTITY_LIMIT = 10000


# =====================================
# 1. UNICODE VE SAYI TANIMLARI
# =====================================

UNICODE_FRACTIONS = {
    "\u00bd": "1/2",
    "\u00bc": "1/4",
    "\u00be": "3/4",
    "\u2153": "1/3",
    "\u2154": "2/3",
    "\u2155": "1/5",
    "\u2156": "2/5",
    "\u2157": "3/5",
    "\u2158": "4/5",
    "\u2159": "1/6",
    "\u215a": "5/6",
    "\u215b": "1/8",
    "\u215c": "3/8",
    "\u215d": "5/8",
    "\u215e": "7/8"
}

NUMBER = (
    r"(?:\d+\s+\d+/\d+"
    r"|\d+/\d+"
    r"|\d+(?:\.\d+)?"
    r"|\.\d+)"
)

AMOUNT_PATTERN = re.compile(
    rf"^(?P<qty>{NUMBER})"
    rf"(?:\s*(?:-|\bto\b)\s*"
    rf"(?P<end>{NUMBER}))?"
    rf"(?![\d./])",
    re.IGNORECASE
)

UNIT_REGEX = re.compile(
    rf"^(?:{UNIT_PATTERN})\b\.?",
    re.IGNORECASE
)


# =====================================
# 2. TARIF TALIMATI KONTROLU
# =====================================

# Malzeme satirinin basinda bulunan,
# belirgin emir fiilleri.

CLEAR_INSTRUCTION_PATTERN = re.compile(
    r"^(?:"
    r"add|bake|preheat|whisk|knead|"
    r"pour|combine|simmer|transfer|"
    r"refrigerate|bring"
    r")\b",
    re.IGNORECASE
)

# Hem malzeme hem talimat olabilecek kelimeler.
# Bunlar yalnizca belirli baglamlarda reddedilir.

CONTEXT_INSTRUCTION_PATTERN = re.compile(
    r"^(?:"
    r"mix|stir|chop|slice|cook|heat|"
    r"beat|cut|wash|peel|drain|toast|"
    r"grill|fry|roast|melt|crush|"
    r"mince|squeeze|season"
    r")\s+"
    r"(?:the\b|a\b|an\b|your\b|"
    r"this\b|these\b|them\b|it\b|"
    r"until\b|for\s+\d|\d)",
    re.IGNORECASE
)

ACTION_CONTEXT_PATTERN = re.compile(
    r"^(?:mix|stir|cook|heat|beat|"
    r"whisk|knead|fry)\s+"
    r"(?!of\b).+"
    r"\b(?:until|into|with|"
    r"for\s+\d+\s*(?:minutes?|hours?))\b",
    re.IGNORECASE
)


def is_recipe_instruction(text):

    if CLEAR_INSTRUCTION_PATTERN.match(text):
        return True

    if CONTEXT_INSTRUCTION_PATTERN.match(text):
        return True

    if ACTION_CONTEXT_PATTERN.match(text):
        return True

    return False


# =====================================
# 3. COKLU MIKTAR VE MALZEME KONTROLU
# =====================================

SECOND_MEASUREMENT_PATTERN = re.compile(
    rf"(?:^|\bplus\s+|\band\s+|,\s*)"
    rf"{NUMBER}\s*"
    rf"(?:{UNIT_PATTERN})\b",
    re.IGNORECASE
)

ALTERNATIVE_PATTERN = re.compile(
    r"\bor\b",
    re.IGNORECASE
)

SHARED_AMOUNT_PATTERN = re.compile(
    r"\beach\s+of\b",
    re.IGNORECASE
)

EXTRA_AMOUNT_PATTERN = re.compile(
    r"\bplus\s+more\b",
    re.IGNORECASE
)


# =====================================
# 4. DIL VE SOHBET KONTROLU
# =====================================

GREETING_PATTERN = re.compile(
    r"^(?:"
    r"hello|hi|hey|good morning|"
    r"how are you|merhaba|selam"
    r")\b",
    re.IGNORECASE
)

TURKISH_PATTERN = re.compile(
    r"\b(?:"
    r"yemek kaşığı|çay kaşığı|"
    r"tatlı kaşığı|su bardağı|"
    r"zeytinyağı|tavuk göğsü|"
    r"tereyağı|kıyma|yumurta|"
    r"domates|patates|soğan|"
    r"karabiber|kabartma tozu"
    r")\b",
    re.IGNORECASE
)


# =====================================
# 5. NORMALIZASYON
# =====================================

def normalize_input(text):

    for symbol, value in UNICODE_FRACTIONS.items():
        text = text.replace(
            symbol,
            " " + value
        )

    # Unicode kesir cizgileri
    text = text.replace("\u2044", "/")
    text = text.replace("\u2215", "/")

    # Farkli tire ve eksi karakterleri
    for symbol in (
        "\u2212",
        "\u2013",
        "\u2014",
        "\u2011"
    ):
        text = text.replace(symbol, "-")

    # 1 / 2 -> 1/2
    text = re.sub(
        r"(?<=\d)\s*/\s*(?=\d)",
        "/",
        text
    )

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


def parse_number(value):

    if value is None:
        return None

    return float(
        sum(
            Fraction(part)
            for part in value.split()
        )
    )


# =====================================
# 6. ANA GIRDİ DOGRULAMA FONKSIYONU
# =====================================

def validate_input(text):

    errors = []
    warnings = []

    def result():

        return {
            "valid": not errors,
            "errors": errors,
            "warnings": warnings
        }

    # 1. Bos girdi

    if not isinstance(text, str) or not text.strip():

        errors.append(
            "Lütfen bir malzeme satırı girin."
        )

        return result()

    text = text.strip()

    # 2. Maksimum uzunluk

    if len(text) > MAX_INPUT_LENGTH:

        errors.append(
            "Malzeme satırı çok uzun. "
            "En fazla 500 karakter girebilirsiniz."
        )

        return result()

    # 3. Tek satir kontrolu

    if "\n" in text or "\r" in text:

        errors.append(
            "Lütfen her seferinde yalnızca "
            "bir malzeme satırı girin."
        )

        return result()

    normalized = normalize_input(text)

    # 4. Sadece sayi, emoji veya sembol

    if not any(
        char.isalpha()
        for char in normalized
    ):

        errors.append(
            "Girdi geçerli bir malzeme adı içermiyor."
        )

        return result()

    # 5. Negatif miktar

    if re.match(
        r"^-\s*(?:\d|\.\d)",
        normalized
    ):

        errors.append(
            "Malzeme miktarı negatif olamaz."
        )

        return result()

    # 6. Paydasi sifir olan kesir

    if re.search(
        r"\d+\s*/\s*0+\b",
        normalized
    ):

        errors.append(
            "Geçersiz kesir: Payda sıfır olamaz."
        )

        return result()

    # 7. Sohbet cumleleri

    if GREETING_PATTERN.match(normalized):

        errors.append(
            "Lütfen bir sohbet cümlesi yerine "
            "İngilizce malzeme satırı girin."
        )

        return result()

    # 8. Tarif talimatlari

    if is_recipe_instruction(normalized):

        errors.append(
            "Bu girdi bir tarif talimatı gibi "
            "görünüyor. Lütfen yalnızca "
            "malzeme satırı girin."
        )

        return result()

    # 9. Dil uyumsuzlugu

    if TURKISH_PATTERN.search(normalized):

        warnings.append(
            "Sistem İngilizce malzeme satırları "
            "için geliştirilmiştir. "
            "Farklı dillerde sonuçlar "
            "güvenilir olmayabilir."
        )

    # 10. Miktar kontrolu

    match = AMOUNT_PATTERN.match(normalized)

    if match is None and re.match(
        r"^(?:\d|\.\d)",
        normalized
    ):

        errors.append(
            "Miktar biçimi geçersiz."
        )

        return result()

    remaining = normalized

    if match:

        try:

            qty = parse_number(
                match.group("qty")
            )

            range_end = parse_number(
                match.group("end")
            )

        except (
            ValueError,
            ZeroDivisionError,
            OverflowError
        ):

            errors.append(
                "Miktar sayısal olarak "
                "çözümlenemedi."
            )

            return result()

        # 11. Sifir miktar

        if qty == 0:

            warnings.append(
                "Malzeme miktarı sıfır "
                "olarak belirtilmiş."
            )

        # 12. Asiri buyuk miktar

        if (
            qty > LARGE_QUANTITY_LIMIT
            or (
                range_end is not None
                and range_end > LARGE_QUANTITY_LIMIT
            )
        ):

            warnings.append(
                "Olağan dışı büyüklükte miktar. "
                "Lütfen değeri kontrol edin."
            )

        # 13. Ters miktar araligi

        if (
            range_end is not None
            and range_end < qty
        ):

            warnings.append(
                "Miktar aralığının bitiş değeri "
                "başlangıç değerinden küçük."
            )

        remaining = normalized[
            match.end():
        ].strip()

        # Negatif veya gecersiz ikinci aralik degeri

        if (
            range_end is None
            and re.match(
                r"^(?:-\s*-|\bto\s+-)"
                r"\s*(?:\d|\.\d)",
                remaining,
                re.IGNORECASE
            )
        ):

            errors.append(
                "Miktar aralığı negatif "
                "bir değer içeremez."
            )

            return result()

    # 14. Olcu birimini ayir

    unit_match = UNIT_REGEX.match(remaining)

    if unit_match:

        remaining = remaining[
            unit_match.end():
        ].strip()

        remaining = re.sub(
            r"^of(?:\s+|$)",
            "",
            remaining,
            flags=re.IGNORECASE
        ).strip()

    # 15. Malzeme adinin eksik olmasi

    if not remaining or not any(
        char.isalpha()
        for char in remaining
    ):

        errors.append(
            "Malzeme adı eksik."
        )

        return result()

    # 16. Birden fazla miktar ve birim

    if (
        match
        and unit_match
        and SECOND_MEASUREMENT_PATTERN.search(
            remaining
        )
    ):

        warnings.append(
            "Birden fazla miktar ve ölçü birimi "
            "tespit edildi. Sistem tek ana miktar "
            "ve birim çıkaracak şekilde "
            "tasarlanmıştır. Ek miktarlar "
            "sonuçta eksik kalabilir."
        )

    # 17. Alternatif malzemeler

    if ALTERNATIVE_PATTERN.search(remaining):

        warnings.append(
            "Alternatif malzeme ifadesi "
            "tespit edildi. Sistem alternatiflerin "
            "tamamını ayrı ayrı çıkaramayabilir."
        )

    # 18. Ortak miktarli malzemeler

    if SHARED_AMOUNT_PATTERN.search(remaining):

        warnings.append(
            "Birden fazla malzeme için ortak "
            "miktar ifadesi tespit edildi. "
            "Sonuçlar eksik olabilir."
        )

    # 19. Ek kullanim miktari

    if EXTRA_AMOUNT_PATTERN.search(remaining):

        warnings.append(
            "Ek kullanım miktarı belirtilmiş. "
            "Yalnızca ana miktar "
            "yapılandırılabilir."
        )

    return result()


# =====================================
# 7. OTOMATIK DOGRULAMA TESTLERI
# =====================================

if __name__ == "__main__":

    test_groups = {

        "Orijinal 26 test": [

            ("", "RED"),
            ("   ", "RED"),
            ("123456", "RED"),
            ("1/0 cup milk", "RED"),
            ("-2 cups sugar", "RED"),
            ("0 cups flour", "UYARI"),
            ("@#$%!?", "RED"),
            ("\U0001f95b\U0001f95a\U0001f345", "RED"),
            ("Hello, how are you today?", "RED"),
            ("2 yemek kaşığı zeytinyağı", "UYARI"),
            ("2 cups", "RED"),
            ("1 cup 2 tablespoons flour", "UYARI"),
            ("2.5.6 cups milk", "RED"),
            ("999999999999 cups flour", "UYARI"),
            ("2 cups milk", "KABUL"),
            ("3 large eggs", "KABUL"),
            ("Salt to taste", "KABUL"),
            ("1/2 teaspoon salt", "KABUL"),
            ("1\u00bd cups all-purpose flour", "KABUL"),
            ("\u2154 cup walnuts", "KABUL"),
            ("2-4 cloves of garlic", "KABUL"),
            ("A pinch of sea salt", "KABUL"),
            ("Half a cup of warm milk", "KABUL"),
            ("2 (14-ounce) cans tomatoes", "KABUL"),
            ("2 cups jalapeño peppers", "KABUL"),
            ("1/2\u20133/4 cup heavy cream", "KABUL")
        ],

        "Tarif talimatlari": [

            ("Bake for 20 minutes", "RED"),
            ("Add 2 cups of flour and stir", "RED"),
            ("Mix the eggs with milk", "RED"),
            ("Mix the flour with the eggs", "RED"),
            ("Preheat the oven to 350 degrees", "RED"),
            ("Stir until smooth", "RED"),
            ("Chop the onions finely", "RED"),
            ("Whisk the eggs in a bowl", "RED"),
            ("Pour the milk into a saucepan", "RED"),
            ("Mix eggs with milk", "RED"),
            ("Cook for 15 minutes", "RED"),
            ("Melt the butter", "RED")
        ],

        "Gecerli malzemelerin korunmasi": [

            ("1 cup mixed vegetables", "KABUL"),
            ("2 cups baking flour", "KABUL"),
            ("3 tablespoons melted butter", "KABUL"),
            ("3 tablespoons unsalted butter", "KABUL"),
            ("1 teaspoon baking powder", "KABUL"),
            ("1 cup cake mix", "KABUL"),
            ("2 slices of bread", "KABUL"),
            ("Mixed vegetables", "KABUL"),
            ("Baking powder", "KABUL"),
            ("Cream cheese", "KABUL"),
            ("1 cup stir-fry vegetables", "KABUL"),
            ("Salt and pepper to taste", "KABUL"),
            ("2 cups half-and-half", "KABUL"),
            ("1 2-inch piece of ginger", "KABUL"),
            ("2 tablespoons (30 ml) olive oil", "KABUL")
        ],

        "Coklu miktar ve alternatifler": [

            (
                "1 cup plus 2 tablespoons flour",
                "UYARI"
            ),
            (
                "1 cup flour plus 2 tablespoons flour",
                "UYARI"
            ),
            (
                "2 tablespoons olive oil and "
                "1 teaspoon vinegar",
                "UYARI"
            ),
            (
                "1/2 cup each of milk and water",
                "UYARI"
            ),
            (
                "2 cups chicken broth or vegetable broth",
                "UYARI"
            ),
            (
                "1 cup milk or oat milk",
                "UYARI"
            ),
            (
                "1 cup sugar, plus more for dusting",
                "UYARI"
            ),
            (
                "1 cup milk, 2 tablespoons cream",
                "UYARI"
            )
        ],

        "Ek sinir ve Unicode testleri": [

            ("2 cups of", "RED"),
            ("1 tablespoon of", "RED"),
            ("1\u20440 cup milk", "RED"),
            ("\u22122 cups sugar", "RED"),
            ("2 to -4 cups flour", "RED"),
            ("2--4 cups flour", "RED"),
            ("4-2 cups milk", "UYARI"),
            ("200 gram tavuk göğsü", "UYARI"),
            ("1 / 2 cup milk", "KABUL"),
            ("\u215b teaspoon salt", "KABUL"),
            ("2 cups milk\n3 eggs", "RED"),
            ("a" * 501, "RED"),
            (None, "RED")
        ]
    }

    total = 0
    passed = 0
    failed_tests = []

    print("=== INPUT VALIDATION TESTLERI ===")

    for group_name, test_cases in test_groups.items():

        print("\n" + "=" * 60)
        print("TEST GRUBU:", group_name)
        print("=" * 60)

        group_passed = 0

        for text, expected in test_cases:

            total += 1

            validation = validate_input(text)

            if not validation["valid"]:
                status = "RED"

            elif validation["warnings"]:
                status = "UYARI"

            else:
                status = "KABUL"

            success = status == expected

            if success:

                passed += 1
                group_passed += 1

            else:

                failed_tests.append({
                    "group": group_name,
                    "input": text,
                    "expected": expected,
                    "actual": status
                })

            print("\nGirdi:", repr(text))
            print("Beklenen:", expected)
            print("Sonuc:", status)
            print(
                "Test:",
                "PASS" if success else "FAIL"
            )

            for error in validation["errors"]:
                print("Hata:", error)

            for warning in validation["warnings"]:
                print("Uyari:", warning)

        print(
            f"\nGrup sonucu: "
            f"{group_passed}/{len(test_cases)}"
        )

    print("\n" + "=" * 60)
    print("=== GENEL TEST SONUCLARI ===")
    print("=" * 60)

    print("Toplam test:", total)
    print("Basarili:", passed)
    print("Basarisiz:", total - passed)

    print(
        "Basari orani:",
        round(passed / total * 100, 2),
        "%"
    )

    if failed_tests:

        print("\n=== BASARISIZ TESTLER ===")

        for case in failed_tests:

            print(
                f"{case['group']} | "
                f"{case['input']!r} | "
                f"Beklenen: {case['expected']} | "
                f"Sonuc: {case['actual']}"
            )

        raise SystemExit(1)

    else:

        print("\nTUM TESTLER BASARILI.")
