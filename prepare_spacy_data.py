import re
import math
from pathlib import Path
from fractions import Fraction
from collections import Counter

import pandas as pd
import spacy
from spacy.tokens import DocBin


DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

RESULTS_DIR.mkdir(exist_ok=True)

nlp = spacy.blank("en")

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

FRACTION_CHARS = "".join(UNICODE_FRACTIONS)

NUMBER = (
    rf"(?:\d+\s+\d+[/⁄]\d+"
    rf"|\d+\s*[{FRACTION_CHARS}]"
    rf"|\d+[/⁄]\d+"
    rf"|[{FRACTION_CHARS}]"
    rf"|\d+(?:\.\d+)?"
    rf"|\.\d+)"
)

QUANTITY_PATTERN = re.compile(
    rf"^\s*(?P<qty>{NUMBER})"
    rf"(?:\s*(?:-|–|—|\bto\b)\s*"
    rf"(?P<end>{NUMBER}))?"
    rf"(?![\d./⁄])",
    re.IGNORECASE
)

# Olcu birimlerinin alternatif yazimlari
UNIT_ALIASES = [
    {"cup", "cups"},
    {"tablespoon", "tablespoons", "tbsp", "tbs"},
    {"teaspoon", "teaspoons", "tsp"},
    {"pound", "pounds", "lb", "lbs"},
    {"ounce", "ounces", "oz"},
    {"gram", "grams", "g"},
    {"kilogram", "kilograms", "kg"},
    {"milliliter", "milliliters", "ml"},
    {"liter", "liters", "l"},
    {"pinch", "pinches"},
    {"bunch", "bunches"},
    {"dash", "dashes"},
    {"loaf", "loaves"},
    {"leaf", "leaves"},
    {"inch", "inches"}
]


def parse_number(value):
    if not value:
        return None

    for symbol, replacement in UNICODE_FRACTIONS.items():
        value = value.replace(symbol, " " + replacement)

    value = value.replace("⁄", "/")

    try:
        return float(
            sum(Fraction(part) for part in value.split())
        )

    except (ValueError, ZeroDivisionError):
        return None


def numbers_match(first, second):
    if first is None or second is None:
        return False

    return math.isclose(
        float(first),
        float(second),
        rel_tol=0.0001,
        abs_tol=0.005
    )


def find_phrase(text, phrase):
    if not phrase.strip():
        return []

    words = phrase.strip().split()

    pattern = r"\s+".join(
        re.escape(word) for word in words
    )

    return [
        (match.start(), match.end())
        for match in re.finditer(
            rf"(?<!\w){pattern}(?!\w)",
            text,
            flags=re.IGNORECASE
        )
    ]


def get_unit_forms(unit):
    unit = unit.lower().strip()
    forms = {unit}

    for group in UNIT_ALIASES:
        if unit in group:
            forms.update(group)

    if unit.endswith("ies"):
        forms.add(unit[:-3] + "y")

    elif unit.endswith(
        ("ches", "shes", "xes", "sses")
    ):
        forms.add(unit[:-2])

    elif unit.endswith("s") and not unit.endswith("ss"):
        forms.add(unit[:-1])

    else:
        forms.add(unit + "s")

        if unit.endswith(("ch", "sh", "x", "ss")):
            forms.add(unit + "es")

        if unit.endswith("y"):
            forms.add(unit[:-1] + "ies")

    return forms


def align_labels(row):
    text = str(row["input"])
    gold_name = str(row["name"]).strip()
    gold_unit = str(row["unit"]).strip()

    gold_qty = float(row["qty"])
    gold_range = float(row["range_end"] or 0)

    entities = []
    search_start = 0

    # 1. Miktar etiketini orijinal metinle eslestir
    quantity_match = QUANTITY_PATTERN.match(text)

    if gold_qty != 0 or gold_range != 0:

        if quantity_match is None:
            return None, "quantity_not_found"

        found_qty = parse_number(
            quantity_match.group("qty")
        )

        found_range = parse_number(
            quantity_match.group("end")
        )

        if not numbers_match(found_qty, gold_qty):
            return None, "quantity_mismatch"

        if gold_range > 0:

            if not numbers_match(
                found_range, gold_range
            ):
                return None, "range_mismatch"

        elif found_range is not None:
            return None, "unexpected_range"

        start = quantity_match.start("qty")

        end = (
            quantity_match.end("end")
            if found_range is not None
            else quantity_match.end("qty")
        )

        entities.append((start, end, "MIKTAR"))

        search_start = end

    elif quantity_match is not None:
        return None, "ambiguous_zero_quantity"

    # 2. Malzeme adi icin aday konumlari bul
    name_matches = [
        (start, end)
        for start, end in find_phrase(text, gold_name)
        if start >= search_start
    ]

    if not name_matches:
        return None, "ingredient_not_found"

    # 3. Birim etiketini eslestir
    if gold_unit:

        unit_matches = set()

        for form in get_unit_forms(gold_unit):
            unit_matches.update(
                find_phrase(text, form)
            )

        valid_pairs = set()

        for unit_start, unit_end in unit_matches:

            if unit_start < search_start:
                continue

            for name_start, name_end in name_matches:

                if unit_end <= name_start:

                    valid_pairs.add((
                        unit_start,
                        unit_end,
                        name_start,
                        name_end
                    ))

        if len(valid_pairs) == 0:
            return None, "unit_not_found"

        if len(valid_pairs) > 1:
            return None, "ambiguous_unit_or_name"

        us, ue, ns, ne = next(iter(valid_pairs))

        entities.append((us, ue, "BIRIM"))
        entities.append((ns, ne, "MALZEME"))

    else:

        if len(name_matches) != 1:
            return None, "ambiguous_ingredient"

        start, end = name_matches[0]

        entities.append(
            (start, end, "MALZEME")
        )

    # 4. spaCy token sinirlarini dogrula
    doc = nlp.make_doc(text)

    spans = []

    for start, end, label in sorted(entities):

        span = doc.char_span(
            start,
            end,
            label=label,
            alignment_mode="strict"
        )

        if span is None:
            return None, "token_alignment_error"

        spans.append(span)

    # 5. Etiketlerin cakismadigini kontrol et
    try:
        doc.ents = spans

    except ValueError:
        return None, "overlapping_entities"

    return doc, None


def prepare_dataset(split):

    print(f"\n=== {split.upper()} VERISI ===")

    df = pd.read_csv(
        DATA_DIR / f"{split}.csv",
        keep_default_na=False
    )

    doc_bin = DocBin()

    accepted = 0
    rejected = []

    error_counts = Counter()
    label_counts = Counter()

    for i, (_, row) in enumerate(
        df.iterrows(), start=1
    ):

        doc, error = align_labels(row)

        if doc is None:

            error_counts[error] += 1

            rejected.append({
                "input": row["input"],
                "qty": row["qty"],
                "range_end": row["range_end"],
                "unit": row["unit"],
                "name": row["name"],
                "reason": error
            })

        else:

            doc_bin.add(doc)
            accepted += 1

            for entity in doc.ents:
                label_counts[entity.label_] += 1

            if accepted <= 5:

                print("\nOrnek:", doc.text)

                print([
                    (ent.text, ent.label_)
                    for ent in doc.ents
                ])

        if i % 5000 == 0:
            print(f"\nIslenen kayit: {i}/{len(df)}")

    output_path = DATA_DIR / f"{split}.spacy"

    doc_bin.to_disk(output_path)

    pd.DataFrame(
        rejected,
        columns=[
            "input", "qty", "range_end",
            "unit", "name", "reason"
        ]
    ).to_csv(
        RESULTS_DIR / f"{split}_alignment_errors.csv",
        index=False,
        encoding="utf-8"
    )

    print("\n=== SONUCLAR ===")

    print("Toplam kayit:", len(df))
    print("Kabul edilen:", accepted)
    print("Reddedilen:", len(rejected))

    print(
        "Eslesme orani:",
        round(accepted / len(df) * 100, 2),
        "%"
    )

    print("\nEtiket sayilari:")

    for label, count in label_counts.items():
        print(label, ":", count)

    print("\nReddedilme nedenleri:")

    for reason, count in error_counts.most_common():
        print(reason, ":", count)

    print("\nKaydedilen dosya:", output_path)


if __name__ == "__main__":

    prepare_dataset("train")
    prepare_dataset("val")

    print("\n=== SPACY VERI HAZIRLAMA TAMAMLANDI ===")
