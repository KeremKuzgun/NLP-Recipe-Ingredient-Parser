import argparse
import json
from pathlib import Path

from safe_input import prepare_analysis_input
from inference_v2 import analyze_v2

from evaluate import (
    get_regex_prediction,
    get_spacy_prediction
)

from ingredient_details import (
    restore_ingredient_details
)

from preparation_extraction import (
    extract_preparation
)

from complex_ingredient import (
    analyze_complex_ingredient
)


METHODS = ("regex", "spacy")

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "model-best"
)


# =====================================
# 1. ORIJINAL V1 ANALIZI
# =====================================

def analyze_v1(text, nlp):

    regex_result = get_regex_prediction(text)

    doc = nlp(text)

    spacy_result, raw_entities = (
        get_spacy_prediction(doc)
    )

    return {
        "original_input": text,
        "normalized_input": text,
        "changed": False,
        "package_size": None,
        "compound_metadata": None,
        "regex": regex_result,
        "spacy": spacy_result,
        "raw_entities": raw_entities,
        "entity_offset_source": "normalized_input",

        "entities": [
            {
                "text": e.text,
                "label": e.label_,
                "start": e.start_char,
                "end": e.end_char
            }

            for e in doc.ents
        ]
    }


# =====================================
# 2. MERKEZI ANALIZ SERVISI
# =====================================

def analyze_ingredient_line(
    text,
    nlp,
    version="V2"
):

    if version not in ("V1", "V2"):

        raise ValueError(
            "version V1 veya V2 olmalı."
        )

    # Ortak girdi guvenligi.

    prepared = prepare_analysis_input(text)

    result = {
        **prepared,
        "version": version,
        "parser_input": None,
        "prediction": None,
        "structure": None,
        "details": None,
        "detail_status": "not_analyzed",
        "requires_review": False
    }

    if not prepared["valid"]:

        return result

    # V1: Orijinal cozumleme davranisi.
    # V2: Ortak girdi normalizasyonu.

    parser_input = (
        text
        if version == "V1"
        else prepared["analysis_input"]
    )

    result["parser_input"] = parser_input

    # Malzeme satirinin yapisini belirle.

    structure = analyze_complex_ingredient(
        prepared["analysis_input"]
    )

    result["structure"] = structure

    result["requires_review"] = (
        structure["requires_review"]
    )

    # =================================
    # Regex ve spaCy tahminleri
    # =================================

    try:

        prediction = (
            analyze_v1(parser_input, nlp)

            if version == "V1"

            else analyze_v2(parser_input, nlp)
        )

    except OverflowError:

        result["valid"] = False

        result["errors"] = [
            "Miktar sayısal işlem sınırını aştı."
        ]

        return result

    result["prediction"] = prediction

    # Tekrarlanan uyarilari kaldir.

    result["warnings"] = list(
        dict.fromkeys(
            prepared["warnings"]
            + structure["warnings"]
        )
    )

    # =================================
    # KARMAŞIK MALZEME YAPILARI
    # =================================

    # Birden fazla malzeme varsa tek
    # malzeme tahminini tum satirin
    # sonucu olarak yorumlama.

    if (
        structure["structure"]
        != "single_or_unresolved"

        or structure["requires_review"]
    ):

        result["detail_status"] = (
            "skipped_complex"
        )

        return result

    # =================================
    # EK BILGI CIKARMA
    # =================================

    details = {}

    for method in METHODS:

        original = prediction[
            method
        ]["MALZEME"]

        # Malzeme niteliklerini geri kazan.

        restored = restore_ingredient_details(
            text,
            original
        )

        # Hazirlanma bicimini ayir.

        prep = extract_preparation(
            text,
            restored["detailed_ingredient"]
        )

        details[method] = {

            "model_ingredient": original,

            "ingredient_identity":
                prep["ingredient_identity"],

            "restored_qualifier":
                restored["restored_qualifier"],

            "qualifier_status":
                restored["status"],

            "preparation":
                prep["preparation"],

            "ingredient_phrase":
                prep["ingredient_phrase"],

            "preparation_status":
                prep["status"]
        }

        # Malzemenin konumu guvenilir
        # bicimde bulunamamissa isaretle.

        if prep["status"] in (

            "missing_input",

            "ambiguous_input",

            "ambiguous_or_missing_span"
        ):

            result["requires_review"] = True

    result["details"] = details

    result["detail_status"] = "processed"

    return result


# =====================================
# 3. OTOMATIK ENTEGRASYON TESTLERI
# =====================================

def run_tests(unit_only=False):

    import spacy

    nlp = (

        spacy.blank("en")

        if unit_only

        else spacy.load(MODEL_PATH)
    )

    # Modelin gereksiz yere birden
    # fazla calistirilmasini kontrol et.

    class CountingModel:

        def __init__(self, model):

            self.model = model

            self.calls = 0

        def __call__(self, text):

            self.calls += 1

            return self.model(text)

    model = CountingModel(nlp)

    checks = []

    def check(label, condition):

        checks.append(bool(condition))

        print(
            f"{'PASS' if condition else 'FAIL'}"
            f" | {label}"
        )

    print("=== ENTEGRASYON TESTLERI ===")

    # =================================
    # GECERSIZ GIRDI KONTROLLERI
    # =================================

    for text in (

        "1 cup milk ([)]",

        "1/0 cup milk",

        "1e3 cups milk"
    ):

        before = model.calls

        r = analyze_ingredient_line(
            text, model
        )

        check(
            text,

            not r["valid"]

            and r["prediction"] is None

            and model.calls == before
        )

    # =================================
    # NORMALIZASYON VE MODEL CAGRISI
    # =================================

    before = model.calls

    r = analyze_ingredient_line(
        "1 / 2 cup milk",
        model
    )

    check(

        "Ortak normalizasyon",

        r["valid"]

        and r["analysis_input"]
        == "1/2 cup milk"

        and r["prediction"]["regex"]["MIKTAR"]
        == (0.5, None)
    )

    check(

        "Tek model cagrisi",

        model.calls == before + 1
    )

    # =================================
    # MALZEME VE HAZIRLANMA BILGISI
    # =================================

    cases = [

        (
            "1 cup powdered sugar",
            "powdered sugar",
            []
        ),

        (
            "3 tablespoons melted unsalted butter",
            "unsalted butter",
            ["melted"]
        ),

        (
            "2 cups peeled and chopped potatoes",
            "potatoes",
            ["peeled and chopped"]
        ),

        (
            "1 (15-ounce) can black beans, drained",
            "black beans",
            ["drained"]
        )
    ]

    for text, identity, preparation in cases:

        r = analyze_ingredient_line(
            text, model
        )

        # Ek bilgi katmaninin temel
        # tahminleri degistirmedigini dogrula.

        direct = analyze_v2(
            r["parser_input"],
            nlp
        )

        check(

            "Tahmin korunuyor: " + text,

            all(
                r["prediction"][m] == direct[m]
                for m in METHODS
            )
        )

        methods = (

            ("regex",)

            if unit_only

            else METHODS
        )

        for method in methods:

            d = r["details"][method]

            check(

                method + " | " + text,

                d["ingredient_identity"]
                == identity

                and d["preparation"]
                == preparation
            )

    # =================================
    # KARMAŞIK MALZEME YAPILARI
    # =================================

    structure_cases = [

        (
            "1 cup milk or oat milk",
            "alternatives"
        ),

        (
            "2 cups milk and 3 eggs",
            "separate_measurements"
        ),

        (
            "1/2 cup each of milk and water",
            "shared_amount"
        ),

        (
            "1 cup sugar, plus more for dusting",
            "extra_usage"
        ),

        (
            "Salt and pepper to taste",
            "ambiguous"
        )
    ]

    for text, expected in structure_cases:

        r = analyze_ingredient_line(
            text, model
        )

        check(

            text,

            r["valid"]

            and r["structure"]["structure"]
            == expected

            and r["details"] is None

            and r["detail_status"]
            == "skipped_complex"
        )

    # =================================
    # V1 UYUMLULUGU
    # =================================

    r = analyze_ingredient_line(
        "1 / 2 cup milk",
        model,
        "V1"
    )

    check(

        "V1 orijinal girdi",

        r["parser_input"]
        == "1 / 2 cup milk"

        and r["prediction"]["normalized_input"]
        == r["original_input"]
    )

    # =================================
    # JSON DISA AKTARMA UYUMLULUGU
    # =================================

    check(

        "JSON serilestirme",

        isinstance(

            json.dumps(
                r,
                ensure_ascii=False,
                allow_nan=False
            ),

            str
        )
    )

    print("\n=== GENEL TEST SONUCLARI ===")

    print("Toplam:", len(checks))

    print("Basarili:", sum(checks))

    print(
        "Basarisiz:",
        len(checks) - sum(checks)
    )

    if not all(checks):

        raise SystemExit(1)

    print("\nTUM TESTLER BASARILI.")


# =====================================
# 4. ANA PROGRAM
# =====================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--unit-only",
        action="store_true"
    )

    args = parser.parse_args()

    run_tests(args.unit_only)
