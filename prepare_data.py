from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")
DATA_PATH = DATA_DIR / "nyt-ingredients.csv"
SEED = 42

# 1. Veri setini yukle
df = pd.read_csv(DATA_PATH)
original_count = len(df)

print("=== VERI HAZIRLAMA ===")
print("Baslangic kayit sayisi:", original_count)

# 2. Eksik girdi ve malzeme adlarini temizle
df = df.dropna(subset=["input", "name"]).copy()

df = df[
    df["input"].str.strip().ne("")
    & df["name"].str.strip().ne("")
].copy()

missing_removed = original_count - len(df)

# 3. Bos alanlari duzenle
df["unit"] = df["unit"].fillna("")
df["comment"] = df["comment"].fillna("")
df["range_end"] = df["range_end"].fillna(0)

# 4. Tekrar kontrolu icin standart girdi anahtari
# Orijinal input metni degistirilmez.
df["input_key"] = (
    df["input"]
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
)

# 5. Etiketleri karsilastirmak icin standartlastir
df["name_key"] = (
    df["name"]
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
)

df["unit_key"] = (
    df["unit"]
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
)

# 6. Ayni girdiye ait farkli etiketleri tespit et
label_columns = [
    "input_key",
    "name_key",
    "qty",
    "range_end",
    "unit_key"
]

unique_labels = df[label_columns].drop_duplicates()

label_counts = unique_labels.groupby("input_key").size()

conflict_keys = label_counts[label_counts > 1].index

conflict_mask = df["input_key"].isin(conflict_keys)

helper_columns = [
    "input_key",
    "name_key",
    "unit_key"
]

conflicts = df[conflict_mask].copy()

conflicts.drop(columns=helper_columns).to_csv(
    DATA_DIR / "conflicting_records.csv",
    index=False,
    encoding="utf-8"
)

df = df[~conflict_mask].copy()

# 7. Tekrarlanan girdileri kaldir
before_duplicates = len(df)

df = df.drop_duplicates(
    subset=["input_key"],
    keep="first"
).reset_index(drop=True)

duplicates_removed = before_duplicates - len(df)

# 8. Egitim, dogrulama ve test ayrimi
train, temporary = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED
)

val, test = train_test_split(
    temporary,
    test_size=0.50,
    random_state=SEED
)

# 9. Veri sizintisi kontrolu
train_keys = set(train["input_key"])
val_keys = set(val["input_key"])
test_keys = set(test["input_key"])

assert train_keys.isdisjoint(val_keys)
assert train_keys.isdisjoint(test_keys)
assert val_keys.isdisjoint(test_keys)

# 10. Yardimci sutunlari kaldir
df = df.drop(columns=helper_columns)
train = train.drop(columns=helper_columns)
val = val.drop(columns=helper_columns)
test = test.drop(columns=helper_columns)

# 11. Veri kumelerini kaydet
datasets = {
    "cleaned": df,
    "train": train,
    "val": val,
    "test": test
}

for name, dataset in datasets.items():
    dataset.to_csv(
        DATA_DIR / f"{name}.csv",
        index=False,
        encoding="utf-8"
    )

# 12. Sonuclari goster
print("\n=== TEMIZLEME SONUCLARI ===")
print("Orijinal kayit:", original_count)
print("Eksik oldugu icin silinen:", missing_removed)
print("Celiskili benzersiz girdi:", len(conflict_keys))
print("Celiskili oldugu icin ayrilan kayit:", len(conflicts))
print("Silinen tekrar:", duplicates_removed)
print("Temiz veri sayisi:", len(df))

print("\n=== VERI DAGILIMI ===")

for name in ["train", "val", "test"]:
    dataset = datasets[name]

    print(f"\n{name.upper()}")
    print("Kayit sayisi:", len(dataset))
    print("Yuzde:", round(len(dataset) / len(df) * 100, 2))
    print("Birimsiz kayit:", (dataset["unit"] == "").sum())
    print("Sifir miktar:", (dataset["qty"] == 0).sum())
    print("Miktar araligi:", (dataset["range_end"] > 0).sum())

print("\n=== VERI SIZINTISI KONTROLU ===")
print("Train - Val:", len(train_keys & val_keys))
print("Train - Test:", len(train_keys & test_keys))
print("Val - Test:", len(val_keys & test_keys))

print("\n=== OLUSTURULAN DOSYALAR ===")
print("data/cleaned.csv")
print("data/train.csv")
print("data/val.csv")
print("data/test.csv")
print("data/conflicting_records.csv")

print("\nVERI HAZIRLAMA TAMAMLANDI.")
