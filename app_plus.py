import logging
from html import escape
from pathlib import Path

import pandas as pd
import spacy
import streamlit as st

from safe_input import prepare_analysis_input
from analysis_service import analyze_v1, analyze_ingredient_line
from inference_v2 import analyze_v2
from evaluate import display_value, values_equal
from export_results import export_csv, export_json


# =====================================
# 1. PROJE AYARLARI
# =====================================

BASE = Path(__file__).resolve().parent
MODEL = BASE / "models" / "model-best"
RESULTS = BASE / "results"

LOG = logging.getLogger(__name__)

FIELDS = {
    "MIKTAR": "Miktar",
    "BIRIM": "Ölçü birimi",
    "MALZEME": "Malzeme"
}

VERSIONS = {
    "V1": "Temel",
    "V2": "Normalizasyonlu",
    "Plus": "Zenginleştirilmiş"
}

EXAMPLES = [
    "3 tablespoons melted unsalted butter",
    "2 cups flour",
    "1½ cups coconut milk",
    "Half a cup of warm milk",
    "250g dark chocolate",
    "2-4 cloves of garlic",
    "3 large eggs",
    "Sea salt to taste",
    "2 (14-ounce) cans diced tomatoes",
    "1 2-inch piece of fresh ginger",
    "1 cup powdered sugar",
    "2 cups peeled and chopped potatoes",
    "1 cup milk or oat milk",
    "1/0 cup milk"
]


# =====================================
# 2. ARAYUZ TASARIMI
# =====================================

CSS = """<style>

.block-container {
    max-width: 1250px;
    padding-top: 2.2rem;
    padding-bottom: 2rem;
}

.ip-grid {
    display: grid;
    grid-template-columns: repeat(2,minmax(0,1fr));
    gap: 12px;
}

.ip-card {
    border: 1px solid #34465e;
    border-radius: 12px;
    padding: 13px 16px;
    background: #1a2535;
    color: #e8eef8;
    min-width: 0;
    overflow-wrap: anywhere;
}

.ip-head {
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 10px;
    color: #bfdbfe;
}

.ip-values {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 9px;
}

.ip-cell {
    background: #111b29;
    border-radius: 8px;
    padding: 8px 10px;
    min-width: 0;
}

.ip-label {
    font-size: 11px;
    color: #afbdd0;
    display: block;
}

.ip-value {
    font-size: 17px;
    font-weight: 650;
    color: #f1f5f9;
}

.ip-detail {
    border-top: 1px solid #34465e;
    margin-top: 9px;
    padding-top: 6px;
    font-size: 13px;
}

.ip-row {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    padding: 3px 0;
}

.ip-row span:last-child {
    text-align: right;
    min-width: 0;
    overflow-wrap: anywhere;
}

@media (max-width: 700px) {
    .ip-grid {
        grid-template-columns: 1fr;
    }
}

</style>"""


# =====================================
# 3. MODEL YUKLEME
# =====================================

@st.cache_resource
def load_model():
    return spacy.load(MODEL)


# =====================================
# 4. YARDIMCI FONKSIYONLAR
# =====================================

def value(x):
    return "—" if x is None or x == "" else str(x)


def esc(x):
    return escape(value(x), quote=True)


def clear_result():
    st.session_state.pop("ip_result", None)


def choose_example():
    example = st.session_state["ip_example"]

    if example != "Seçiniz":
        st.session_state["ip_input"] = example

    clear_result()


def clear_input():
    st.session_state["ip_input"] = ""
    st.session_state["ip_example"] = "Seçiniz"
    clear_result()


def table(df):
    st.dataframe(
        df,
        hide_index=True,
        width="stretch"
    )


# =====================================
# 5. SURUME GORE ANALIZ
# =====================================

def run_version(text, nlp, version, prepared):

    if version not in VERSIONS:
        raise ValueError("Geçersiz sürüm")

    result = {
        **prepared,
        "version": version,
        "parser_input": None,
        "prediction": None,
        "structure": None,
        "details": None,
        "detail_status": "not_applied",
        "requires_review": False
    }

    if not prepared["valid"]:
        return result

    try:
        if version == "Plus":
            return {
                **analyze_ingredient_line(
                    text,
                    nlp,
                    version="V2"
                ),
                "version": "Plus"
            }

        result["parser_input"] = text

        result["prediction"] = (
            analyze_v1(text, nlp)
            if version == "V1"
            else analyze_v2(text, nlp)
        )

    except OverflowError:
        result.update(
            valid=False,
            prediction=None,
            errors=["Sayısal işlem sınırı aşıldı."]
        )

    return result


def analyze_request(
    text,
    version,
    compare,
    model_loader=load_model
):
    prepared = prepare_analysis_input(text)

    versions = (
        list(VERSIONS)
        if compare and prepared["valid"]
        else [version]
    )

    nlp = model_loader() if prepared["valid"] else None

    return {
        "input": text,
        "selected": version,
        "compare": compare,
        "results": {
            v: run_version(text, nlp, v, prepared)
            for v in versions
        }
    }


# =====================================
# 6. SONUC KARTLARI
# =====================================

def detail_row(label, text):
    return (
        '<div class="ip-row">'
        f'<span class="ip-label">{esc(label)}</span>'
        f'<span>{esc(text)}</span>'
        '</div>'
    )


def card_html(method, version, pred, detail):

    base = pred.get("MALZEME")

    identity = (
        detail.get("ingredient_identity")
        if detail is not None
        else base
    )

    amount = display_value(pred.get("MIKTAR"))

    label = (
        "Malzeme kimliği"
        if detail is not None
        else "Malzeme"
    )

    extras = ""

    if version == "Plus":
        extras = '<div class="ip-detail">'

        if detail is None:
            extras += "Tek malzeme zenginleştirmesi uygulanmadı."

        else:
            extras += detail_row(
                "Hazırlanma",
                ", ".join(detail.get("preparation") or [])
            )

            if base != identity:
                extras += detail_row(
                    "Temel tahmin",
                    base
                )

            phrase = detail.get("ingredient_phrase")

            if phrase and phrase != identity:
                extras += detail_row(
                    "Tam ifade",
                    phrase
                )

            qualifier = detail.get("restored_qualifier")

            if qualifier:
                extras += detail_row(
                    "Geri kazanılan nitelik",
                    qualifier
                )

        extras += "</div>"

    return "".join([
        '<div class="ip-card">',
        '<div class="ip-head">',
        f'{esc(method)} {esc(version)}',
        '</div>',

        '<div class="ip-values">',

        '<div class="ip-cell">',
        '<span class="ip-label">Miktar</span>',
        f'<span class="ip-value">{esc(amount)}</span>',
        '</div>',

        '<div class="ip-cell">',
        '<span class="ip-label">Birim</span>',
        f'<span class="ip-value">{esc(pred.get("BIRIM"))}</span>',
        '</div>',

        '</div>',

        f'<span class="ip-label">{esc(label)}</span>',
        f'<span class="ip-value">{esc(identity)}</span>',

        extras,

        '</div>'
    ])


# =====================================
# 7. SURUM SONUCLARINI GOSTER
# =====================================

def render_version(result):

    version = result["version"]

    st.subheader(
        f"{version} — {VERSIONS[version]}"
    )

    for error in result.get("errors", []):
        st.error(error)

    if not result["valid"] or result["prediction"] is None:
        return

    p = result["prediction"]

    if result.get("requires_review"):
        st.warning("İnsan incelemesi gerekli.")

    for warning in result.get("warnings", []):
        st.warning(warning)

    structure = result.get("structure") or {}

    if (
        structure
        and structure.get("structure") != "single_or_unresolved"
    ):
        st.info(
            "Karmaşık yapı: kartlar bütün satırın "
            "temel tahminleridir; parçalar ayrı "
            "analiz edilmemiştir."
        )

    details = result.get("details") or {}

    cards = "".join(
        card_html(
            label,
            version,
            p[key],
            details.get(key)
        )
        for key, label in [
            ("regex", "Regex"),
            ("spacy", "spaCy")
        ]
    )

    st.html(
        '<div class="ip-grid">'
        + cards
        + '</div>'
    )

    matched = sum(
        values_equal(
            field,
            p["regex"][field],
            p["spacy"][field]
        )
        for field in FIELDS
    )

    st.caption(
        f"{matched}/3 temel alan uyumu. "
        "Yöntem uyumu doğruluk garantisi değildir."
    )

    if (
        structure
        and structure.get("structure") != "single_or_unresolved"
    ):
        with st.expander(f"{version} — Malzeme yapısı"):
            st.json(structure)

    if p.get("package_size") or p.get("compound_metadata"):

        with st.expander(f"{version} — Paket ve ölçü bilgileri"):
            st.json({
                "package_size": p.get("package_size"),
                "compound_metadata": p.get("compound_metadata")
            })


# =====================================
# 8. TEKNIK ANALIZ AYRINTILARI
# =====================================

def technical(result):

    p = result.get("prediction")

    if p is None:
        return

    with st.expander("Normalizasyon ve NER ayrıntıları"):

        st.caption("Çözümleyiciye verilen metin")
        st.text(result["parser_input"])

        st.caption("Modelin analiz ettiği metin")
        st.text(p["normalized_input"])

        entities = p.get("entities", [])

        if entities:
            table(pd.DataFrame(entities))
        else:
            st.info("NER etiketi bulunamadı.")

        st.caption(
            "Karakter konumları model girdisine aittir."
        )

        st.json(p.get("raw_entities", {}))

    with st.expander("Alan bazında yöntem karşılaştırması"):

        table(pd.DataFrame([
            {
                "Alan": label,

                "Regex": value(
                    display_value(p["regex"][f])
                ),

                "spaCy": value(
                    display_value(p["spacy"][f])
                ),

                "Uyum": (
                    "Aynı"
                    if values_equal(
                        f,
                        p["regex"][f],
                        p["spacy"][f]
                    )
                    else "Farklı"
                )
            }
            for f, label in FIELDS.items()
        ]))

    with st.expander("Tam JSON ve çıkarım durumları"):
        st.json(result)


# =====================================
# 9. CSV VE JSON INDIRME
# =====================================

def downloads(result):

    version = result["version"]
    prefix = f"ingredient_{version.lower()}"

    try:
        csv_data = export_csv(result)
        json_data = export_json(result)

    except (TypeError, ValueError, OverflowError):

        LOG.exception("Export failed")
        st.error("Sonuç dışa aktarılamadı.")
        return

    a, b = st.columns(2)

    a.download_button(
        f"{version} — CSV indir",
        csv_data,
        f"{prefix}.csv",
        "text/csv",
        key="ip_csv",
        width="stretch"
    )

    b.download_button(
        f"{version} — JSON indir",
        json_data,
        f"{prefix}.json",
        "application/json",
        key="ip_json",
        width="stretch"
    )


# =====================================
# 10. MALZEME ANALIZI SAYFASI
# =====================================

def analysis_page(version):

    st.header("Malzeme satırı çözümleyici")

    st.caption(
        f"Aktif sürüm: {version} · İngilizce tek malzeme satırı"
    )

    st.session_state.setdefault("ip_input", EXAMPLES[0])

    st.selectbox(
        "Hazır örnekler",
        ["Seçiniz"] + EXAMPLES,
        key="ip_example",
        on_change=choose_example
    )

    text = st.text_input(
        "Malzeme satırı",
        key="ip_input",
        max_chars=500,
        on_change=clear_result
    )

    compare = st.checkbox(
        "Tüm sürümleri ayrıca karşılaştır",
        key="ip_compare",
        on_change=clear_result
    )

    a, b = st.columns([4, 1])

    submitted = a.button(
        "Malzemeyi analiz et",
        type="primary",
        width="stretch"
    )

    b.button(
        "Temizle",
        on_click=clear_input,
        width="stretch"
    )

    if submitted:

        clear_result()

        try:
            with st.spinner("Analiz ediliyor..."):

                st.session_state["ip_result"] = analyze_request(
                    text,
                    version,
                    compare
                )

        except Exception:
            LOG.exception("Analysis failed")

            st.error(
                "Analiz tamamlanamadı. "
                "Terminal günlüğünü kontrol edin."
            )

    saved = st.session_state.get("ip_result")

    if (
        not saved
        or saved["selected"] != version
        or saved["input"] != text
        or saved["compare"] != compare
    ):
        return

    st.divider()

    st.caption("Analiz edilen girdi")
    st.text(saved["input"])

    for v, result in saved["results"].items():
        render_version(result)

    selected = saved["results"][version]

    if (
        selected["valid"]
        and selected["prediction"] is not None
    ):
        st.divider()

        st.caption(
            f"Teknik ayrıntılar ve indirmeler: {version}"
        )

        technical(selected)
        downloads(selected)


# =====================================
# 11. DENEY DOSYALARINI OKU
# =====================================

def read_csv(path, required=(), *, allow_empty=False):

    try:
        df = pd.read_csv(
            RESULTS / path,
            keep_default_na=False
        )

        if (
            not set(required).issubset(df.columns)
            or (df.empty and not allow_empty)
        ):
            raise ValueError("Eksik veri veya sütun")

        return df

    except (OSError, ValueError):

        st.warning(
            f"Sonuç dosyası okunamadı veya eksik: {path}"
        )

        return None


def result_table(
    title,
    path,
    *,
    required=(),
    empty_message=None
):
    df = read_csv(
        path,
        required,
        allow_empty=empty_message is not None
    )

    if df is not None:

        if df.empty and empty_message is not None:
            st.success(empty_message)

        else:
            with st.expander(title):
                table(df.round(4))

    return df


# =====================================
# 12. PERFORMANS METRIKLERI
# =====================================

def metric_panel(metrics_path, exact_path):

    cols = [
        "method",
        "field",
        "precision_pct",
        "recall_pct",
        "f1_pct"
    ]

    df = read_csv(metrics_path, cols)

    if df is not None:

        for c in cols[2:]:
            df[c] = pd.to_numeric(
                df[c],
                errors="coerce"
            )

        micro = df[df["field"] == "MICRO"]

        st.subheader("Micro F1 (%)")

        # Dort yontem ayni satirda.
        # Alti yontem iki satirda 3+3.
        per_row = 4 if len(micro) == 4 else 3

        for start in range(0, len(micro), per_row):

            group = micro.iloc[
                start:start + per_row
            ]

            for col, row in zip(
                st.columns(len(group)),
                group.to_dict("records")
            ):
                score = row["f1_pct"]

                col.metric(
                    row["method"].replace("_", " "),
                    f"%{score:.2f}" if pd.notna(score) else "—"
                )

        field_order = [
            *FIELDS,
            "MICRO",
            "MACRO"
        ]

        method_order = list(
            dict.fromkeys(df["method"])
        )

        chart_data = (
            df[df["field"].isin(field_order)]
            .groupby(
                ["field", "method"],
                as_index=False
            )["f1_pct"]
            .mean()
            .dropna(subset=["f1_pct"])
        )

        st.caption("Alan bazında F1 karşılaştırması")

        if chart_data.empty:

            st.info(
                "Gösterilecek geçerli F1 değeri bulunamadı."
            )

        else:

            st.vega_lite_chart(
                chart_data,
                {
                    "mark": {
                        "type": "bar"
                    },

                    "height": 300,

                    "encoding": {

                        "x": {
                            "field": "field",
                            "type": "nominal",
                            "sort": field_order,
                            "axis": {
                                "title": None,
                                "labelAngle": 0
                            }
                        },

                        "xOffset": {
                            "field": "method",
                            "type": "nominal",
                            "sort": method_order
                        },

                        "y": {
                            "field": "f1_pct",
                            "type": "quantitative",
                            "title": "F1 (%)",
                            "scale": {
                                "domain": [0, 100],
                                "nice": False,
                                "zero": True
                            },
                            "axis": {
                                "values": [0, 20, 40, 60, 80, 100]
                            }
                        },

                        "color": {
                            "field": "method",
                            "type": "nominal",
                            "sort": method_order,
                            "legend": {
                                "title": None,
                                "orient": "bottom",
                                "columns": 3
                            }
                        },

                        "tooltip": [
                            {
                                "field": "method",
                                "type": "nominal",
                                "title": "Yöntem"
                            },
                            {
                                "field": "field",
                                "type": "nominal",
                                "title": "Alan"
                            },
                            {
                                "field": "f1_pct",
                                "type": "quantitative",
                                "title": "F1 (%)",
                                "format": ".2f"
                            }
                        ]
                    }
                },
                width="stretch"
            )

        with st.expander("Precision / Recall / F1 tablosu"):

            table(df[cols].round(2))

    result_table(
        "Tam eşleşme sonuçları",
        exact_path
    )


# =====================================
# 13. MODEL PERFORMANSI SAYFASI
# =====================================

def performance_page():

    experiment = st.radio(
        "Deney",
        [
            "NYT — V1",
            "NYT — V1/V2",
            "60 örneklik ek test"
        ],
        horizontal=True
    )

    if experiment == "NYT — V1":

        st.caption(
            "7.935 kayıtlık orijinal test kümesi."
        )

        metric_panel(
            "comparison_metrics.csv",
            "exact_match.csv"
        )

    elif experiment == "NYT — V1/V2":

        st.warning(
            "V2 geliştirilirken test hataları "
            "incelenmiştir; bağımsız V2 testi değildir."
        )

        metric_panel(
            "v2_full_metrics.csv",
            "v2_full_exact_match.csv"
        )

        result_table(
            "Satır bazında değişim",
            "v2_full_row_changes.csv"
        )

    else:

        st.warning(
            "Sentetik ek test; bağımsız insan "
            "etiketleme onayı doğrulanmadı."
        )

        metric_panel(
            "independent/independent_metrics.csv",
            "independent/independent_exact_match.csv"
        )

        result_table(
            "Kategori sonuçları",
            "independent/independent_category_metrics.csv"
        )

        result_table(
            "Hazırlanma sonuçları",
            "independent/independent_preparation_metrics.csv"
        )


# =====================================
# 14. HATA ANALIZI SAYFASI
# =====================================

def errors_page():

    result_table(
        "Yöntemlerin ortak sonuçları",
        "joint_results.csv"
    )

    result_table(
        "Alan bazında hatalar",
        "field_error_analysis.csv"
    )

    result_table(
        "Kategori bazında hatalar",
        "category_error_analysis.csv"
    )

    result_table(
        "V1 örnek hatalar",
        "error_examples.csv"
    )

    df = read_csv(
        "independent/independent_errors.csv",
        ["method", "field"]
    )

    if df is not None:

        method = st.selectbox(
            "Ek test — yöntem",
            ["Tümü"] + sorted(df["method"].unique())
        )

        table(
            df
            if method == "Tümü"
            else df[df["method"] == method]
        )


# =====================================
# 15. IYILESTIRMELER VE DENEYLER
# =====================================

def improvements_page():

    st.caption(
        "Hedeflenmiş geliştirme testleri, "
        "genel model başarısı değildir."
    )

    result_table(
        "V2 geliştirme senaryoları",
        "v2_combined_summary.csv"
    )

    result_table(
        "V2 regresyonları",
        "v2_combined_regressions.csv",
        required=(
            "suite",
            "method",
            "input",
            "field",
            "expected",
            "actual"
        ),
        empty_message=(
            "V2 birleşik regresyon testlerinde "
            "yeni regresyon tespit edilmedi."
        )
    )

    st.subheader("Ablation Study")

    st.caption(
        "7.935 doğrulama örneği; "
        "Plus katmanlarını kapsamaz."
    )

    df = read_csv(
        "ablation/ablation_contributions.csv",
        [
            "layer",
            "method",
            "MICRO_delta_pp"
        ]
    )

    if df is not None:

        df["MICRO_delta_pp"] = pd.to_numeric(
            df["MICRO_delta_pp"],
            errors="coerce"
        )

        st.bar_chart(
            df.pivot_table(
                index="layer",
                columns="method",
                values="MICRO_delta_pp"
            ),
            stack=False,
            height=280
        )

        table(df.round(4))

    st.caption(
        "Negatif katkı, katman çıkarıldığında "
        "performansın arttığını gösterir."
    )

    st.subheader("İşlem süresi")

    df = read_csv(
        "benchmark/benchmark_summary.csv",
        [
            "method",
            "mean_ms",
            "p95_ms"
        ]
    )

    if df is not None:

        for c in ["mean_ms", "p95_ms"]:

            df[c] = pd.to_numeric(
                df[c],
                errors="coerce"
            )

        st.bar_chart(
            df.set_index("method")[
                ["mean_ms", "p95_ms"]
            ],
            stack=False,
            height=280
        )

        table(df.round(4))

    st.caption(
        "Benchmark sonuçları deney bilgisayarına özgüdür."
    )


# =====================================
# 16. PROJE BILGILERI
# =====================================

def about_page():

    st.subheader("Proje kapsamı")

    st.write(
        "İngilizce tek malzeme satırından "
        "miktar, birim ve malzeme adı çıkarımı."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Eğitim bölümü",
        "63.478"
    )

    b.metric(
        "Doğrulama",
        "7.935"
    )

    c.metric(
        "Test",
        "7.935"
    )

    st.caption(
        "NER eğitiminde hizalama kontrolünü "
        "geçen örnekler kullanılmıştır."
    )

    st.markdown(
        "**Regex:** Kural tabanlı. "
        "**spaCy:** Tok2Vec + NER. "
        "V1, V2 ve Plus aynı eğitilmiş "
        "spaCy modelini kullanır."
    )

    st.info(
        "Plus yeniden eğitilmiş model değildir. "
        "Karmaşık yapı parçaları ayrı analiz edilmez. "
        "İnsan incelemesi uyarısı kesin hata "
        "göstergesi değildir."
    )

    st.caption(
        "Çalışma zamanında LLM veya harici "
        "AI API kullanılmaz."
    )


# =====================================
# 17. ANA UYGULAMA
# =====================================

def main():

    st.set_page_config(
        page_title="Ingredient Parser | NLP Project",
        page_icon="🥗",
        layout="wide"
    )

    st.html(CSS)

    with st.sidebar:

        st.title("🥗 Ingredient Parser")

        st.caption(
            "Doğal Dil İşleme Dönem Projesi"
        )

        version = st.radio(
            "Çözümleme sürümü",
            list(VERSIONS),
            index=2,
            format_func=lambda v: f"{v} — {VERSIONS[v]}",
            key="ip_version",
            on_change=clear_result
        )

        st.caption(
            "V1: orijinal · V2: normalizasyon "
            "· Plus: ek çıkarım"
        )

        st.divider()

        if MODEL.is_dir():
            st.success("Model klasörü mevcut")

        else:
            st.error("Model klasörü bulunamadı")

        st.caption(
            "NYT Ingredient Phrase Tagger "
            "· İngilizce · Regex + spaCy NER"
        )

        st.markdown(
            "[Veri seti kaynağı]"
            "(https://github.com/nytimes/ingredient-phrase-tagger)"
        )

    st.title(
        "Tarif Malzeme Satırlarının Yapılandırılması"
    )

    st.caption(
        "Kural tabanlı çözümleme ile "
        "dizi etiketleyicinin karşılaştırılması"
    )

    pages = {
        "Malzeme analizi": lambda: analysis_page(version),
        "Model performansı": performance_page,
        "Hata analizi": errors_page,
        "İyileştirmeler ve deneyler": improvements_page,
        "Proje bilgileri": about_page
    }

    page = st.radio(
        "Sayfa",
        list(pages),
        horizontal=True,
        label_visibility="collapsed"
    )

    st.divider()

    pages[page]()


if __name__ == "__main__":
    main()