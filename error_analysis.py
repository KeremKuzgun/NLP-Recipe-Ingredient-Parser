import re
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


RESULTS_DIR = Path("results")

PREDICTIONS_PATH = RESULTS_DIR / "test_predictions.csv"

FIELDS = ["MIKTAR", "BIRIM", "MALZEME"]
METHODS = ["Regex", "spaCy"]

df = pd.read_csv(
    PREDICTIONS_PATH,
    keep_default_na=False
)

total = len(df)


# 1. Boolean alanlarini dogrula

for method in METHODS:

    columns = [
        f"{method}_{field}_correct"
        for field in FIELDS
    ]

    columns.append(f"{method}_exact_match")

    for column in columns:

        values = (
            df[column]
            .astype(str)
            .str.lower()
            .map({"true": True, "false": False})
        )

        if values.isna().any():
            raise ValueError(
                f"Gecersiz boolean alan: {column}"
            )

        df[column] = values.astype(bool)


print("=== HATA ANALIZI ===")
print("Toplam test kaydi:", total)


# 2. Modellerin ortak ve farkli sonuclari

regex_correct = df["Regex_exact_match"]
spacy_correct = df["spaCy_exact_match"]

groups = {
    "Her ikisi dogru":
        regex_correct & spacy_correct,

    "Sadece Regex dogru":
        regex_correct & ~spacy_correct,

    "Sadece spaCy dogru":
        ~regex_correct & spacy_correct,

    "Her ikisi yanlis":
        ~regex_correct & ~spacy_correct
}

group_rows = []

print("\n=== ORTAK SONUCLAR ===")

for name, mask in groups.items():

    count = int(mask.sum())

    percentage = count / total * 100

    print(
        f"{name}: {count} "
        f"(%{percentage:.2f})"
    )

    group_rows.append({
        "group": name,
        "count": count,
        "percentage": percentage
    })

pd.DataFrame(group_rows).to_csv(
    RESULTS_DIR / "joint_results.csv",
    index=False,
    encoding="utf-8-sig"
)


# 3. Alan bazinda hata analizi

field_rows = []

print("\n=== ALAN BAZINDA HATALAR ===")

for field in FIELDS:

    r = df[f"Regex_{field}_correct"]
    s = df[f"spaCy_{field}_correct"]

    row = {
        "field": field,
        "regex_errors": int((~r).sum()),
        "spacy_errors": int((~s).sum()),
        "both_correct": int((r & s).sum()),
        "regex_only_correct": int((r & ~s).sum()),
        "spacy_only_correct": int((~r & s).sum()),
        "both_wrong": int((~r & ~s).sum())
    }

    field_rows.append(row)

field_df = pd.DataFrame(field_rows)

print(field_df.to_string(index=False))

field_df.to_csv(
    RESULTS_DIR / "field_error_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)


# 4. Hata kategorileri

text = df["input"]

categories = {

    "Kesirli miktar":
        text.str.contains(
            r"\d+\s*[/⁄]\s*\d+|[½¼¾⅓⅔⅛⅜⅝⅞⅙⅚]",
            regex=True
        ),

    "Miktar araligi":
        df["gold_MIKTAR"].str.contains(
            r"\d\s*-\s*\d",
            regex=True
        ),

    "Birimsiz malzeme":
        df["gold_BIRIM"].eq(""),

    "Miktarsiz malzeme":
        df["gold_MIKTAR"].eq(""),

    "Virgul iceren":
        text.str.contains(",", regex=False),

    "Parantez iceren":
        text.str.contains(r"[()]"),

    "Alternatif malzeme":
        text.str.contains(
            r"\bor\b",
            case=False,
            regex=True
        ),

    "Hazirlama aciklamasi":
        text.str.contains(
            r"\b(?:chopped|peeled|sliced|diced|"
            r"minced|grated|crushed|cooked|"
            r"trimmed|drained|rinsed|ground)\b",
            case=False,
            regex=True
        ),

    "Uzun malzeme satiri":
        text.str.split().str.len().ge(10)
}


category_rows = []

print("\n=== KATEGORI BAZINDA BASARI ===")

for category, mask in categories.items():

    subset = df[mask]

    if subset.empty:
        continue

    regex_accuracy = (
        subset["Regex_exact_match"].mean() * 100
    )

    spacy_accuracy = (
        subset["spaCy_exact_match"].mean() * 100
    )

    category_rows.append({
        "category": category,
        "total": len(subset),
        "regex_exact_match_pct": regex_accuracy,
        "spacy_exact_match_pct": spacy_accuracy,
        "difference_pct_points":
            spacy_accuracy - regex_accuracy
    })

category_df = pd.DataFrame(category_rows)

print(
    category_df.round(2).to_string(index=False)
)

category_df.to_csv(
    RESULTS_DIR / "category_error_analysis.csv",
    index=False,
    encoding="utf-8-sig"
)


# 5. Rapor icin gercek hata ornekleri

example_frames = []

example_columns = ["input"]

for field in FIELDS:

    example_columns.extend([
        f"gold_{field}",
        f"Regex_{field}",
        f"spaCy_{field}"
    ])

example_columns.extend([
    "Regex_exact_match",
    "spaCy_exact_match"
])

print("\n=== ORNEK HATALAR ===")

for group_name in [
    "Sadece Regex dogru",
    "Sadece spaCy dogru",
    "Her ikisi yanlis"
]:

    subset = df[groups[group_name]]

    if subset.empty:
        continue

    examples = subset.sample(
        n=min(5, len(subset)),
        random_state=42
    )[example_columns].copy()

    examples.insert(0, "group", group_name)

    example_frames.append(examples)

    print(f"\n--- {group_name} ---")

    for _, row in examples.iterrows():

        print("\nInput:", row["input"])

        for field in FIELDS:

            print(
                f"{field} | "
                f"Gold: {row[f'gold_{field}']} | "
                f"Regex: {row[f'Regex_{field}']} | "
                f"spaCy: {row[f'spaCy_{field}']}"
            )

if example_frames:

    pd.concat(
        example_frames,
        ignore_index=True
    ).to_csv(
        RESULTS_DIR / "error_examples.csv",
        index=False,
        encoding="utf-8-sig"
    )


# 6. F1 karsilastirma grafigi

metrics = pd.read_csv(
    RESULTS_DIR / "comparison_metrics.csv"
)

f1_table = metrics.pivot(
    index="field",
    columns="method",
    values="f1_pct"
).reindex([
    "MIKTAR",
    "BIRIM",
    "MALZEME",
    "MICRO",
    "MACRO"
])

ax = f1_table[METHODS].plot(
    kind="bar",
    figsize=(11, 6),
    rot=0,
    color=["#64748b", "#16a34a"]
)

ax.set_title("Regex ve spaCy F1 Skoru Karşılaştırması")
ax.set_xlabel("Değerlendirme Alanı")
ax.set_ylabel("F1 Skoru (%)")
ax.set_ylim(0, 110)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=3)

ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "f1_comparison.png",
    dpi=200
)

plt.close()


# 7. Kategori bazinda basari grafigi

category_plot = category_df.set_index(
    "category"
)[[
    "regex_exact_match_pct",
    "spacy_exact_match_pct"
]]

category_plot.columns = METHODS

ax = category_plot.plot(
    kind="barh",
    figsize=(11, 8),
    color=["#64748b", "#16a34a"]
)

ax.set_title("Kategori Bazında Tam Doğru Ayrıştırma")
ax.set_xlabel("Exact Match (%)")
ax.set_ylabel("")
ax.set_xlim(0, 110)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f", padding=3)

ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "category_comparison.png",
    dpi=200
)

plt.close()


print("\n=== OLUSTURULAN DOSYALAR ===")

for filename in [
    "joint_results.csv",
    "field_error_analysis.csv",
    "category_error_analysis.csv",
    "error_examples.csv",
    "f1_comparison.png",
    "category_comparison.png"
]:

    print(RESULTS_DIR / filename)

print("\n=== HATA ANALIZI TAMAMLANDI ===")
