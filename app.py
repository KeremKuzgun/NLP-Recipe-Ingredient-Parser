from pathlib import Path
from decimal import Decimal

import pandas as pd
import spacy
import streamlit as st
import matplotlib.pyplot as plt

from input_validation import validate_input
from inference_v2 import analyze_v2

from evaluate import (
    get_regex_prediction,
    get_spacy_prediction,
    values_equal
)


# =====================================
# 1. SAYFA AYARLARI
# =====================================

st.set_page_config(
    page_title="Ingredient Parser | NLP Project",
    page_icon="🥗",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODEL_PATH = BASE_DIR / "models" / "model-best"

FIELDS = ["MIKTAR", "BIRIM", "MALZEME"]

METHODS = [
    "Regex_V1",
    "Regex_V2",
    "spaCy_V1",
    "spaCy_V2"
]

FIELD_NAMES = {
    "MIKTAR": "Miktar",
    "BIRIM": "Ölçü birimi",
    "MALZEME": "Malzeme",
    "MICRO": "Micro",
    "MACRO": "Macro"
}


# =====================================
# 2. YARDIMCI FONKSIYONLAR
# =====================================

def format_number(value):

    number = Decimal(str(value))

    if number == number.to_integral_value():
        return format(number, ".0f")

    rounded = round(number, 6)

    if rounded == 0 and number != 0:
        return str(number)

    output = format(rounded, "f")

    output = output.rstrip("0").rstrip(".")

    if rounded != number:
        return "≈ " + output

    return output


def format_value(value):

    if value is None or value == "":
        return "—"

    if isinstance(value, tuple):

        qty, range_end = value

        if range_end is not None:
            return (
                f"{format_number(qty)} - "
                f"{format_number(range_end)}"
            )

        return format_number(qty)

    return str(value)


def compare_values(field, first, second):

    if first is None or second is None:
        return first is None and second is None

    if field == "MIKTAR":

        if not isinstance(first, tuple):
            return False

        if not isinstance(second, tuple):
            return False

    return values_equal(field, first, second)


def show_table(dataframe):

    st.dataframe(
        dataframe,
        hide_index=True,
        use_container_width=True
    )


def render_prediction(title, description, prediction):

    with st.container(border=True):

        st.subheader(title)
        st.caption(description)

        for field in FIELDS:

            st.caption(FIELD_NAMES[field])

            value = format_value(
                prediction.get(field)
            )

            if value == "—":

                st.write("Belirtilmemiş")

            elif value.startswith("INVALID:"):

                st.warning(
                    "Geçersiz miktar: "
                    + value.removeprefix("INVALID:").strip()
                )

            else:

                st.text(value)

        if not prediction.get("MALZEME"):

            st.warning(
                "Malzeme adı tespit edilemedi."
            )


def grouped_chart(
    data,
    title,
    ylabel,
    percentage=False
):

    fig, ax = plt.subplots(figsize=(11, 5))

    data.plot(
        kind="bar",
        stacked=False,
        ax=ax,
        width=0.75
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")

    ax.tick_params(
        axis="x",
        labelrotation=15
    )

    if percentage:
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 20, 40, 60, 80, 100])

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f" if percentage else "%d",
            fontsize=8,
            padding=3
        )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


def download_csv(dataframe, filename, label):

    st.download_button(
        label,
        data=dataframe.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        key=filename
    )


# =====================================
# 3. MODEL VE SONUC DOSYALARI
# =====================================

@st.cache_resource
def load_model():

    return spacy.load(MODEL_PATH)


@st.cache_data
def load_csv(filename):

    return pd.read_csv(
        RESULTS_DIR / filename,
        keep_default_na=False
    )


required_files = [
    "comparison_metrics.csv",
    "exact_match.csv",
    "joint_results.csv",
    "field_error_analysis.csv",
    "category_error_analysis.csv",
    "error_examples.csv",

    "v2_combined_summary.csv",
    "v2_combined_predictions.csv",
    "v2_combined_regressions.csv",

    "v2_full_metrics.csv",
    "v2_full_exact_match.csv",
    "v2_full_f1_comparison.csv",
    "v2_full_predictions.csv",
    "v2_full_row_changes.csv",
    "v2_full_field_changes.csv",
    "v2_full_regressions.csv",
    "v2_full_improvements.csv"
]

if not MODEL_PATH.exists():

    st.error("Eğitilmiş spaCy modeli bulunamadı.")
    st.stop()

for filename in required_files:

    if not (RESULTS_DIR / filename).exists():

        st.error(
            f"Sonuç dosyası bulunamadı: {filename}"
        )

        st.stop()


nlp = load_model()

metrics = load_csv("comparison_metrics.csv")
exact = load_csv("exact_match.csv")
joint = load_csv("joint_results.csv")

field_errors = load_csv(
    "field_error_analysis.csv"
)

categories = load_csv(
    "category_error_analysis.csv"
)

error_examples = load_csv(
    "error_examples.csv"
)

v2_summary = load_csv(
    "v2_combined_summary.csv"
)

v2_predictions = load_csv(
    "v2_combined_predictions.csv"
)

v2_regressions = load_csv(
    "v2_combined_regressions.csv"
)

full_metrics = load_csv(
    "v2_full_metrics.csv"
)

full_exact = load_csv(
    "v2_full_exact_match.csv"
)

full_f1 = load_csv(
    "v2_full_f1_comparison.csv"
)

full_predictions = load_csv(
    "v2_full_predictions.csv"
)

full_row_changes = load_csv(
    "v2_full_row_changes.csv"
)

full_field_changes = load_csv(
    "v2_full_field_changes.csv"
)

full_regressions = load_csv(
    "v2_full_regressions.csv"
)

full_improvements = load_csv(
    "v2_full_improvements.csv"
)


def get_metric(
    dataframe,
    method,
    field,
    metric="f1_pct"
):

    return float(
        dataframe.loc[
            (dataframe["method"] == method)
            & (dataframe["field"] == field),
            metric
        ].iloc[0]
    )


def get_exact(dataframe, method):

    return float(
        dataframe.loc[
            dataframe["method"] == method,
            "exact_match_pct"
        ].iloc[0]
    )


test_count = int(
    exact["total_rows"].iloc[0]
)

regex_f1 = get_metric(
    metrics, "Regex", "MICRO"
)

spacy_f1 = get_metric(
    metrics, "spaCy", "MICRO"
)


# V1 sonuclarini tekrar kontrol et.

baseline_valid = True

for method in ["Regex", "spaCy"]:

    for field in FIELDS + ["MICRO", "MACRO"]:

        for metric in [
            "precision_pct",
            "recall_pct",
            "f1_pct"
        ]:

            old = get_metric(
                metrics,
                method,
                field,
                metric
            )

            new = get_metric(
                full_metrics,
                f"{method}_V1",
                field,
                metric
            )

            if abs(old - new) > 0.011:
                baseline_valid = False

    old_row = exact[
        exact["method"] == method
    ].iloc[0]

    new_row = full_exact[
        full_exact["method"] == f"{method}_V1"
    ].iloc[0]

    if (
        int(old_row["correct_rows"])
        != int(new_row["correct_rows"])
        or int(old_row["total_rows"])
        != int(new_row["total_rows"])
    ):

        baseline_valid = False


if not baseline_valid:

    st.error(
        "V1 referans sonuçları uyuşmuyor. "
        "evaluate_v2.py dosyasını kontrol edin."
    )

    st.stop()


# =====================================
# 4. V1 ANALIZ FONKSIYONU
# =====================================

def analyze_original(text):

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
        "entity_offset_source": "original_input",
        "entities": [
            {
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char
            }
            for ent in doc.ents
        ]
    }


# =====================================
# 5. SESSION STATE
# =====================================

if "final_analysis_result" not in st.session_state:

    st.session_state.final_analysis_result = None


# =====================================
# 6. SIDEBAR
# =====================================

with st.sidebar:

    st.title("🥗 Ingredient Parser")

    st.caption("Doğal Dil İşleme Dönem Projesi")

    st.divider()

    st.subheader("Çözümleme sürümü")

    version = st.radio(
        "Kullanılacak sürüm",
        ["V1", "V2"],
        index=1,
        format_func=lambda value: (
            "V1 — Orijinal yöntemler"
            if value == "V1"
            else "V2 — Geliştirilmiş yöntemler"
        )
    )

    if version == "V1":

        st.info(
            "Orijinal Regex ve spaCy NER kullanılır."
        )

    else:

        st.info(
            "Ortak ön ve son işleme uygulanır."
        )

    st.divider()

    st.subheader("Proje bilgileri")

    st.write(
        "**Veri seti:** NYT Ingredient Phrase Tagger"
    )

    st.write("**Dil:** İngilizce")
    st.write("**Yöntem 1:** Regex")
    st.write("**Yöntem 2:** spaCy NER")
    st.write("**Mimari:** Tok2Vec + NER")
    st.write("**Girdi doğrulama:** Aktif")

    st.divider()

    st.metric(
        "Test veri kümesi",
        f"{test_count:,}".replace(",", ".")
    )

    st.metric(
        "Regex V2 Micro F1",
        f"%{get_metric(full_metrics, 'Regex_V2', 'MICRO'):.2f}"
    )

    st.metric(
        "spaCy V2 Micro F1",
        f"%{get_metric(full_metrics, 'spaCy_V2', 'MICRO'):.2f}"
    )

    st.metric(
        "Geliştirme senaryoları",
        len(v2_predictions)
    )

    st.markdown(
        "[Veri seti kaynağı]"
        "(https://github.com/nytimes/"
        "ingredient-phrase-tagger)"
    )


# =====================================
# 7. ANA SAYFA
# =====================================

st.title(
    "Tarif Malzeme Satırlarının Yapılandırılması"
)

st.markdown(
    "Kural tabanlı çözümleme ile "
    "dizi etiketleyicinin karşılaştırılması"
)

st.caption(
    "Rule-Based Ingredient Parsing vs. "
    "Named Entity Recognition"
)

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔍 Malzeme Analizi",
    "📊 Model Performansı",
    "🧪 Hata Analizi",
    "🚀 V2 İyileştirmeleri",
    "📈 Genel V1/V2 Karşılaştırması"
])


# =====================================
# 8. MALZEME ANALIZI
# =====================================

with tab1:

    st.header("Malzeme satırı çözümleyici")
    st.caption(f"Aktif sürüm: {version}")

    examples = [
        "2 cups whole wheat flour",
        "1/2 teaspoon black pepper",
        "3 large eggs",
        "Salt to taste",
        "A pinch of sea salt",
        "Half a cup of warm milk",
        "Two tablespoons of melted butter",
        "⅔ cup finely chopped walnuts",
        "1½ cups all-purpose flour",
        "0.75 kg boneless chicken breast",
        "250g flour",
        "500 ml milk",
        "2 (14-ounce) cans diced tomatoes",
        "1 2-inch piece of fresh ginger",
        "2 3-inch sticks of cinnamon",
        "3 cups very finely chopped onions",
        "1 cup slivered almonds",
        "1 teaspoon dried oregano",
        "500 grams ground beef",
        "1 cup 2 tablespoons flour"
    ]

    if "ingredient_input" not in st.session_state:

        st.session_state.ingredient_input = examples[0]

    def select_example():

        st.session_state.ingredient_input = (
            st.session_state.example_selection
        )

        st.session_state.final_analysis_result = None

    def clear_analysis():

        st.session_state.ingredient_input = ""
        st.session_state.final_analysis_result = None

    st.selectbox(
        "Hazır örnekler",
        examples,
        key="example_selection",
        on_change=select_example
    )

    text = st.text_input(
        "Malzeme satırı",
        key="ingredient_input",
        max_chars=500,
        placeholder="Örnek: 2 cups flour"
    )

    st.caption(
        "Tek satırlık İngilizce malzeme "
        "ifadeleri desteklenmektedir."
    )

    button_col, clear_col = st.columns([4, 1])

    with button_col:

        analyze = st.button(
            "Malzemeyi analiz et",
            type="primary",
            use_container_width=True
        )

    with clear_col:

        st.button(
            "Temizle",
            on_click=clear_analysis,
            use_container_width=True
        )

    if analyze:

        validation = validate_input(text)

        saved_result = {
            "input": text,
            "version": version,
            "validation": validation,
            "analysis": None,
            "runtime_error": None
        }

        if validation["valid"]:

            try:

                with st.spinner("Analiz ediliyor..."):

                    if version == "V1":

                        analysis = analyze_original(text)

                    else:

                        analysis = analyze_v2(text, nlp)

                    saved_result["analysis"] = analysis

            except Exception as error:

                saved_result["runtime_error"] = str(error)

        st.session_state.final_analysis_result = (
            saved_result
        )

    saved = st.session_state.final_analysis_result

    if saved is not None:

        if (
            saved["input"] != text
            or saved["version"] != version
        ):

            st.info(
                "Girdi veya sürüm değiştirildi. "
                "Yeniden analiz edin."
            )

        else:

            validation = saved["validation"]

            for error in validation["errors"]:
                st.error(error)

            for warning in validation["warnings"]:
                st.warning(warning)

            if not validation["valid"]:

                st.info(
                    "Geçersiz girdi nedeniyle "
                    "modeller çalıştırılmadı."
                )

            elif saved["runtime_error"] is not None:

                st.error(
                    "Analiz sırasında hata oluştu."
                )

                with st.expander("Teknik hata ayrıntısı"):

                    st.code(saved["runtime_error"])

            else:

                result = saved["analysis"]

                regex_result = result["regex"]
                spacy_result = result["spacy"]

                # Normalizasyon bilgileri

                if version == "V2":

                    st.subheader(
                        "Normalizasyon sonuçları"
                    )

                    c1, c2 = st.columns(2)

                    with c1:

                        st.caption("Orijinal girdi")

                        st.code(
                            result["original_input"],
                            language=None
                        )

                    with c2:

                        st.caption(
                            "Normalize edilmiş girdi"
                        )

                        st.code(
                            result["normalized_input"],
                            language=None
                        )

                    if result["changed"]:

                        st.success(
                            "Ön işleme sırasında "
                            "girdi dönüştürüldü."
                        )

                    else:

                        st.info(
                            "Ön işleme metni değiştirmedi. "
                            "Son işleme yine uygulanabilir."
                        )

                    if result["package_size"]:

                        st.write("**Paket boyutu:**")

                        st.code(
                            result["package_size"],
                            language=None
                        )

                    metadata = result["compound_metadata"]

                    if metadata:

                        st.write(
                            "**Birleşik ölçü birimi:**"
                        )

                        st.code(
                            metadata["compound_unit"],
                            language=None
                        )

                    with st.expander(
                        "Ön işleme aşamalarını incele"
                    ):

                        stages = [
                            ("Orijinal", "original_input"),
                            ("Miktar", "quantity_text"),
                            ("Metrik birim", "unit_text"),
                            ("Paket", "package_text"),
                            ("Birleşik birim", "normalized_input")
                        ]

                        show_table(
                            pd.DataFrame([
                                {
                                    "Aşama": label,
                                    "Metin": result[key]
                                }
                                for label, key in stages
                            ])
                        )

                # Model sonuclari

                st.subheader("Çözümleme sonuçları")

                c1, c2 = st.columns(2)

                with c1:

                    render_prediction(
                        f"Regex {version}",
                        "Kural tabanlı yöntem"
                        if version == "V1"
                        else "Regex + normalizasyon",
                        regex_result
                    )

                with c2:

                    render_prediction(
                        f"spaCy {version}",
                        "Öğrenmeye dayalı NER"
                        if version == "V1"
                        else "NER + ön/son işleme",
                        spacy_result
                    )

                st.subheader(
                    "Alan bazında karşılaştırma"
                )

                comparison = []

                for field in FIELDS:

                    same = compare_values(
                        field,
                        regex_result[field],
                        spacy_result[field]
                    )

                    comparison.append({
                        "Alan": FIELD_NAMES[field],
                        "Regex": format_value(
                            regex_result[field]
                        ),
                        "spaCy": format_value(
                            spacy_result[field]
                        ),
                        "Uyum": "Aynı" if same else "Farklı"
                    })

                show_table(pd.DataFrame(comparison))

                same_count = sum(
                    row["Uyum"] == "Aynı"
                    for row in comparison
                )

                if same_count == 3:

                    st.success(
                        "İki yöntem üç alanda "
                        "aynı sonucu üretti."
                    )

                else:

                    st.info(
                        f"İki yöntem {same_count}/3 "
                        "alanda aynı sonucu üretti."
                    )

                st.caption(
                    "Yöntemlerin aynı sonucu üretmesi "
                    "tahminin doğruluğunu garanti etmez."
                )

                st.caption(
                    "≈ işareti, gösterim amacıyla "
                    "yuvarlanan miktarları belirtir."
                )

                # Son isleme ayrintilari

                if version == "V2":

                    with st.expander(
                        "Son işleme öncesi ve sonrası"
                    ):

                        rows = []

                        for method in ["regex", "spacy"]:

                            before = result[
                                f"{method}_before_postprocessing"
                            ]

                            after = result[method]

                            for field in FIELDS:

                                rows.append({
                                    "Yöntem": method,
                                    "Alan": FIELD_NAMES[field],
                                    "Önce": format_value(
                                        before[field]
                                    ),
                                    "Sonra": format_value(
                                        after[field]
                                    )
                                })

                        show_table(pd.DataFrame(rows))

                # Ham NER etiketleri

                st.subheader(
                    "spaCy tarafından bulunan etiketler"
                )

                for field, entities in result[
                    "raw_entities"
                ].items():

                    if len(entities) > 1:

                        st.warning(
                            f"Birden fazla "
                            f"{FIELD_NAMES.get(field, field)} "
                            "etiketi bulundu. "
                            "İlk etiket kullanıldı."
                        )

                st.caption(
                    "Karakter konumları normalize metne aittir."
                    if version == "V2"
                    else "Karakter konumları orijinal metne aittir."
                )

                if result["entities"]:

                    show_table(
                        pd.DataFrame(
                            result["entities"]
                        ).rename(columns={
                            "text": "İfade",
                            "label": "Etiket",
                            "start": "Başlangıç",
                            "end": "Bitiş"
                        })
                    )

                else:

                    st.warning(
                        "Herhangi bir etiket bulunamadı."
                    )

                with st.expander(
                    "JSON çıktısını görüntüle"
                ):

                    st.json({
                        "version": version,
                        "validation": validation,
                        **result
                    })


# =====================================
# 9. ORIJINAL MODEL PERFORMANSI
# =====================================

with tab2:

    st.header("Orijinal model performansı — V1")

    st.info(
        f"Bu sonuçlar {test_count} kayıtlık "
        "orijinal test kümesine aittir."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Regex Micro F1",
        f"%{regex_f1:.2f}"
    )

    c2.metric(
        "spaCy Micro F1",
        f"%{spacy_f1:.2f}",
        delta=f"{spacy_f1 - regex_f1:.2f} puan"
    )

    c3.metric(
        "Regex Exact Match",
        f"%{get_exact(exact, 'Regex'):.2f}"
    )

    c4.metric(
        "spaCy Exact Match",
        f"%{get_exact(exact, 'spaCy'):.2f}"
    )

    st.divider()

    st.subheader("F1 skoru karşılaştırması")

    f1_chart = RESULTS_DIR / "f1_comparison.png"

    if f1_chart.exists():

        st.image(
            str(f1_chart),
            use_container_width=True
        )

    st.subheader("Precision, Recall ve F1")

    metric_columns = [
        "method",
        "field",
        "precision_pct",
        "recall_pct",
        "f1_pct"
    ]

    metric_labels = {
        "method": "Yöntem",
        "field": "Alan",
        "precision_pct": "Precision (%)",
        "recall_pct": "Recall (%)",
        "f1_pct": "F1 (%)"
    }

    show_table(
        metrics[metric_columns]
        .rename(columns=metric_labels)
        .round(2)
    )

    st.subheader("Exact Match sonuçları")

    exact_labels = {
        "method": "Yöntem",
        "correct_rows": "Doğru satır",
        "total_rows": "Toplam satır",
        "exact_match_pct": "Exact Match (%)"
    }

    show_table(
        exact.rename(
            columns=exact_labels
        ).round(2)
    )

    with st.expander("Metrik açıklamaları"):

        st.markdown("""
- **Precision:** Doğru pozitif tahminlerin pozitif tahminlere oranı.
- **Recall:** Doğru pozitif tahminlerin gerçek pozitiflere oranı.
- **F1:** Precision ve Recall harmonik ortalaması.
- **Micro F1:** Tüm alanların TP, FP ve FN toplamlarından hesaplanır.
- **Macro F1:** Alanların F1 skorlarının aritmetik ortalamasıdır.
- **Exact Match:** Üç alanın da doğru olduğu kayıtların oranıdır.
        """)


# =====================================
# 10. ORIJINAL HATA ANALIZI
# =====================================

with tab3:

    st.header("Orijinal hata analizi — V1")

    st.subheader("Modellerin ortak sonuçları")

    show_table(
        joint.rename(columns={
            "group": "Sonuç",
            "count": "Kayıt sayısı",
            "percentage": "Yüzde"
        }).round(2)
    )

    st.subheader("Alan bazında hata sayıları")

    error_chart = field_errors.set_index(
        "field"
    )[[
        "regex_errors",
        "spacy_errors"
    ]].rename(columns={
        "regex_errors": "Regex",
        "spacy_errors": "spaCy"
    })

    grouped_chart(
        error_chart,
        "Alan Bazında Hata Karşılaştırması",
        "Hata sayısı"
    )

    st.subheader("Kategori bazında başarı")

    category_chart = (
        RESULTS_DIR / "category_comparison.png"
    )

    if category_chart.exists():

        st.image(
            str(category_chart),
            use_container_width=True
        )

    show_table(
        categories.rename(columns={
            "category": "Kategori",
            "total": "Toplam",
            "regex_exact_match_pct": "Regex (%)",
            "spacy_exact_match_pct": "spaCy (%)",
            "difference_pct_points": "Fark (puan)"
        }).round(2)
    )

    st.caption(
        "Bir kayıt birden fazla kategoriye dahil olabilir."
    )

    st.divider()

    st.subheader("Gerçek test hataları")

    group = st.selectbox(
        "Hata türü",
        error_examples["group"].unique(),
        key="error_group"
    )

    selected = error_examples[
        error_examples["group"] == group
    ]

    for i, (_, row) in enumerate(
        selected.iterrows(),
        start=1
    ):

        with st.expander(
            f"{i}. {row['input']}"
        ):

            show_table(
                pd.DataFrame([
                    {
                        "Alan": FIELD_NAMES[field],
                        "Gerçek etiket":
                            row[f"gold_{field}"] or "—",
                        "Regex":
                            row[f"Regex_{field}"] or "—",
                        "spaCy":
                            row[f"spaCy_{field}"] or "—"
                    }
                    for field in FIELDS
                ])
            )


# =====================================
# 11. V2 GELISTIRME TESTLERI
# =====================================

with tab4:

    st.header("V2 geliştirme sonuçları")

    st.warning(
        "Bu sonuçlar hedeflenmiş geliştirme ve "
        "regresyon testlerine aittir. "
        "Genel model performansı değildir."
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Test grubu",
        v2_summary["suite"].nunique()
    )

    b.metric(
        "Test senaryosu",
        len(v2_predictions)
    )

    c.metric(
        "Benzersiz girdi",
        v2_predictions["input"].nunique()
    )

    d.metric(
        "Yeni alan hatası",
        len(v2_regressions)
    )

    st.divider()

    st.subheader("Uygulanan iyileştirmeler")

    st.markdown("""
1. Yazılı miktarlar ve Unicode kesirler
2. Metrik ölçü birimleri
3. Parantezli paket boyutları
4. Çok parçalı ölçü birimleri
5. Malzeme adı son işlemesi
    """)

    st.subheader("V1 ve V2 karşılaştırması")

    method_filter = st.selectbox(
        "Yöntem",
        ["Regex", "spaCy"],
        key="v2_method_filter"
    )

    method_results = v2_summary[
        v2_summary["method"] == method_filter
    ]

    chart_data = method_results.set_index(
        "suite"
    )[[
        "v1_pct",
        "v2_pct"
    ]].rename(columns={
        "v1_pct": "V1",
        "v2_pct": "V2"
    })

    grouped_chart(
        chart_data,
        f"{method_filter} Geliştirme Testleri",
        "Başarı (%)",
        percentage=True
    )

    st.caption(
        "Metrik birimler grubunda Unit Accuracy, "
        "diğer gruplarda Exact Match kullanılır."
    )

    st.subheader("Geliştirme testleri")

    show_table(
        v2_summary[[
            "suite",
            "method",
            "metric",
            "total",
            "v1_correct",
            "v2_correct",
            "v1_pct",
            "v2_pct",
            "regressed_rows"
        ]].rename(columns={
            "suite": "Test grubu",
            "method": "Yöntem",
            "metric": "Metrik",
            "total": "Toplam",
            "v1_correct": "V1 doğru",
            "v2_correct": "V2 doğru",
            "v1_pct": "V1 (%)",
            "v2_pct": "V2 (%)",
            "regressed_rows": "Gerileyen satır"
        })
    )

    st.subheader("Test örneklerini incele")

    suite_filter = st.selectbox(
        "Test grubu",
        v2_predictions["suite"].unique(),
        key="v2_suite_filter"
    )

    selected_suite = v2_predictions[
        v2_predictions["suite"] == suite_filter
    ]

    only_errors = st.checkbox(
        "Yalnızca V2 hatalarını göster",
        key="v2_dev_errors"
    )

    correct_column = f"{method_filter}_V2_correct"

    if only_errors:

        correct_mask = (
            selected_suite[correct_column]
            .astype(str)
            .str.lower()
            .eq("true")
        )

        selected_suite = selected_suite[
            ~correct_mask
        ]

    st.caption(
        f"Gösterilen kayıt: {len(selected_suite)}"
    )

    columns = [
        "input",
        "normalized_input",
        "package_size"
    ]

    suite_fields = (
        ["BIRIM"]
        if suite_filter == "Metrik birimler"
        else FIELDS
    )

    for field in suite_fields:

        columns.extend([
            f"expected_{field}",
            f"{method_filter}_V1_{field}",
            f"{method_filter}_V2_{field}"
        ])

    columns.append(correct_column)

    show_table(
        selected_suite[[
            column for column in columns
            if column in selected_suite.columns
        ]]
    )

    st.subheader("Regresyon analizi")

    if v2_regressions.empty:

        st.success(
            "87 geliştirme senaryosunda "
            "önceki doğru alanlara göre "
            "yeni hata bulunmadı."
        )

    else:

        show_table(v2_regressions)

    download_csv(
        v2_summary,
        "v2_combined_summary.csv",
        "Geliştirme sonuçlarını indir"
    )


# =====================================
# 12. GENEL V1/V2 PERFORMANSI
# =====================================

with tab5:

    st.header("Genel V1/V2 performans karşılaştırması")

    st.info(
        f"Dört yöntem aynı {test_count} kayıt "
        "ve aynı referans etiketleri üzerinde "
        "değerlendirilmiştir."
    )

    st.success(
        "V1 sonuçları orijinal deneyle uyumludur."
    )

    st.warning(
        "V2 geliştirilirken orijinal test hataları "
        "incelendiğinden bu değerlendirme tamamen "
        "görülmemiş bağımsız bir V2 testi değildir."
    )

    # Micro F1 kartlari

    st.subheader("Micro F1 skorları")

    columns = st.columns(4)

    for col, method in zip(columns, METHODS):

        value = get_metric(
            full_metrics,
            method,
            "MICRO"
        )

        delta = None

        if method.endswith("_V2"):

            baseline = get_metric(
                full_metrics,
                method.replace("_V2", "_V1"),
                "MICRO"
            )

            delta = f"{value - baseline:+.2f} puan"

        col.metric(
            method.replace("_", " "),
            f"%{value:.2f}",
            delta=delta
        )

    # Dort yontemin F1 grafigi

    st.subheader("Alan bazında F1 karşılaştırması")

    full_chart = full_metrics.pivot(
        index="field",
        columns="method",
        values="f1_pct"
    ).reindex(
        FIELDS + ["MICRO", "MACRO"]
    )

    full_chart = full_chart[METHODS]

    full_chart.columns = [
        method.replace("_", " ")
        for method in METHODS
    ]

    grouped_chart(
        full_chart,
        "V1 ve V2 F1 Skorları",
        "F1 (%)",
        percentage=True
    )

    # Exact Match

    st.subheader("Tam doğru ayrıştırma")

    columns = st.columns(4)

    for col, method in zip(columns, METHODS):

        value = get_exact(full_exact, method)

        row = full_exact[
            full_exact["method"] == method
        ].iloc[0]

        col.metric(
            method.replace("_", " "),
            f"%{value:.2f}"
        )

        col.caption(
            f"{int(row['correct_rows'])} / "
            f"{int(row['total_rows'])} doğru kayıt"
        )

    show_table(
        full_exact.rename(
            columns=exact_labels
        ).round(2)
    )

    # Tam metrik tablosu

    st.subheader("Precision, Recall ve F1 tablosu")

    show_table(
        full_metrics[metric_columns]
        .rename(columns=metric_labels)
        .round(2)
    )

    st.subheader("F1 iyileşme farkları")

    show_table(
        full_f1.rename(columns={
            "field": "Alan",
            "Regex_fark": "Regex fark (puan)",
            "spaCy_fark": "spaCy fark (puan)"
        }).round(3)
    )

    # Regresyon analizi

    st.divider()

    st.header("Gerçek veri üzerinde değişim")

    changed_inputs = (
        full_predictions["input_changed"]
        .astype(str)
        .str.lower()
        .eq("true")
        .sum()
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Değiştirilen girdi",
        int(changed_inputs)
    )

    b.metric(
        "Düzeltilen alan",
        len(full_improvements)
    )

    c.metric(
        "Yeni alan hatası",
        len(full_regressions)
    )

    d.metric(
        "Net alan kazanımı",
        len(full_improvements)
        - len(full_regressions)
    )

    st.caption(
        "Değiştirilen girdi sayısı ön işleme "
        "değişikliklerini gösterir. Son işleme "
        "ayrıca tahminleri değiştirebilir."
    )

    st.subheader("Satır bazında değişim")

    show_table(
        full_row_changes.rename(columns={
            "method": "Yöntem",
            "both_correct": "Her iki sürüm doğru",
            "improved": "V2 ile düzelen",
            "regressed": "V2 ile bozulan",
            "both_wrong": "Her iki sürüm yanlış",
            "net_change": "Net kazanım"
        })
    )

    st.subheader("Alan bazında değişim")

    changes_chart = full_field_changes.copy()

    changes_chart["label"] = (
        changes_chart["method"]
        + " "
        + changes_chart["field"]
    )

    changes_chart = changes_chart.set_index(
        "label"
    )[[
        "improved",
        "regressed"
    ]].rename(columns={
        "improved": "Düzeltilen",
        "regressed": "Bozulan"
    })

    grouped_chart(
        changes_chart,
        "Düzeltilen ve Bozulan Alan Tahminleri",
        "Kayıt sayısı"
    )

    show_table(
        full_field_changes.rename(columns={
            "method": "Yöntem",
            "field": "Alan",
            "improved": "Düzeltilen",
            "regressed": "Bozulan",
            "net_change": "Net değişim"
        })
    )

    # Gercek hata ornekleri

    st.divider()

    st.subheader("Değişen tahminleri incele")

    change_type = st.radio(
        "Değişim türü",
        [
            "Düzeltilen tahminler",
            "Bozulan tahminler"
        ],
        horizontal=True,
        key="full_change_type"
    )

    filter_method = st.selectbox(
        "Yöntem",
        ["Tümü", "Regex", "spaCy"],
        key="full_method"
    )

    filter_field = st.selectbox(
        "Alan",
        ["Tümü"] + FIELDS,
        key="full_field"
    )

    selected_changes = (
        full_improvements.copy()
        if change_type == "Düzeltilen tahminler"
        else full_regressions.copy()
    )

    if filter_method != "Tümü":

        selected_changes = selected_changes[
            selected_changes["method"] == filter_method
        ]

    if filter_field != "Tümü":

        selected_changes = selected_changes[
            selected_changes["field"] == filter_field
        ]

    st.caption(
        f"Gösterilen kayıt: {len(selected_changes)}"
    )

    show_table(
        selected_changes.rename(columns={
            "method": "Yöntem",
            "field": "Alan",
            "input": "Orijinal girdi",
            "normalized_input": "Normalize girdi",
            "gold": "Referans",
            "v1": "V1 tahmini",
            "v2": "V2 tahmini"
        })
    )

    # Sonuclari indirme

    st.subheader("Deney sonuçlarını indir")

    c1, c2 = st.columns(2)

    with c1:

        download_csv(
            full_metrics,
            "v2_full_metrics.csv",
            "Precision, Recall ve F1"
        )

        download_csv(
            full_exact,
            "v2_full_exact_match.csv",
            "Exact Match sonuçları"
        )

        download_csv(
            full_improvements,
            "v2_full_improvements.csv",
            "Düzeltilen tahminler"
        )

    with c2:

        download_csv(
            full_f1,
            "v2_full_f1_comparison.csv",
            "F1 karşılaştırması"
        )

        download_csv(
            full_predictions,
            "v2_full_predictions.csv",
            "Tüm test tahminleri"
        )

        download_csv(
            full_regressions,
            "v2_full_regressions.csv",
            "Bozulan tahminler"
        )


# =====================================
# 13. SINIRLILIKLAR
# =====================================

st.divider()

with st.expander("Sistem sınırlılıkları"):

    st.markdown("""
- Sistem İngilizce malzeme satırları için geliştirilmiştir.
- Tek ana miktar, ölçü birimi ve malzeme çıkarır.
- Birden fazla malzeme ve miktar tam desteklenmez.
- Bazı malzeme nitelikleri model tarafından atlanabilir.
- NYT referans etiketlerinde tutarsızlıklar bulunabilir.
- Girdi doğrulama tüm anlamsız metinleri tespit edemez.
- Bütün sayı ve ölçü birimi biçimleri desteklenmez.
- V2 yeni eğitilmiş bir model değildir.
- V2 mevcut yöntemlere ortak ön ve son işleme ekler.
- Geliştirme testleri genel başarıyı garanti etmez.
- V2 bazı önceki doğru tahminleri bozabilir.
- V2 değerlendirmesinde orijinal test kümesi tekrar kullanılmıştır.
- Küçük performans farklarının istatistiksel anlamlılığı ölçülmemiştir.
- Genel deneyde tüm kayıtları korumak için arayüzün girdi doğrulaması uygulanmamıştır.
    """)

st.caption(
    "Doğal Dil İşleme Dönem Projesi • 2026 | "
    "Python • Regex • spaCy • Streamlit"
)
