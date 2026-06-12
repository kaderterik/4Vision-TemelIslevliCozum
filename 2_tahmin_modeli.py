"""
2_tahmin_modeli.py
------------------
XGBoost ile 11-17 Mayıs 2026 haftası için talep tahmini yapar.

Not: MLP (Çok Katmanlı Algılayıcı) modeli de eğitilmiş ve validasyon setinde
XGBoost ile karşılaştırılmıştır. Optimal blending araması, validasyonda MLP'nin
XGBoost'a anlamlı katkı sağlamadığını ortaya koymuş ve nihai ağırlık %100 XGBoost
olarak belirlenmiştir. Dürüstlük adına MLP eğitim kodu ve ağırlık araması
büyük oranda korunmuş, ancak nihai tahmin yalnızca XGBoost üzerinden yapılmaktadır.

Çıktı: outputs/tahmin_11_17_mayis.xlsx
Çalıştır: python 2_tahmin_modeli.py
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

from xgboost import XGBRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 60)
print("TAHMİN MODELİ — XGBoost (+ MLP Karşılaştırma)")
print("=" * 60)

# ─────────────────────────────────────────
# 1. VERİ YÜKLE
# ─────────────────────────────────────────

df = pd.read_pickle(os.path.join(DATA_DIR, "df_talep.pkl"))
df = df.sort_values(["cikis_tm", "varis_tm", "tarih"]).reset_index(drop=True)

# ─────────────────────────────────────────
# 2. ÖZELLİK MÜHENDİSLİĞİ
# ─────────────────────────────────────────

# Tüm koridorlar × tüm günler için tam grid oluştur
# (bazı günlerde bazı koridorlar eksik olabilir → 0 desi kabul et)
tum_tarihler = pd.date_range(df["tarih"].min(), df["tarih"].max(), freq="D")
koridorlar = df[["cikis_tm","varis_tm"]].drop_duplicates()

full_index = koridorlar.merge(pd.DataFrame({"tarih": tum_tarihler}), how="cross")
df_full = full_index.merge(df, on=["cikis_tm","varis_tm","tarih"], how="left")
df_full["toplam_desi"] = df_full["toplam_desi"].fillna(0)
df_full = df_full.sort_values(["cikis_tm","varis_tm","tarih"]).reset_index(drop=True)

print(f"Tam grid: {df_full.shape[0]} satır ({len(tum_tarihler)} gün × {len(koridorlar)} koridor)")

# Tarih özellikleri
df_full["haftanin_gunu"]  = df_full["tarih"].dt.dayofweek        # 0=Pzt, 6=Paz
# ayin_haftasi: Gerçek "ayın kaçıncı haftası" (1–5 arası). ISO hafta % 4 değil!
df_full["ayin_haftasi"]   = ((df_full["tarih"].dt.day - 1) // 7 + 1)
df_full["ay"]             = df_full["tarih"].dt.month
df_full["yilin_gunu"]     = df_full["tarih"].dt.dayofyear
df_full["hafta_sonu"]     = (df_full["haftanin_gunu"] >= 5).astype(int)

# Koridor label encoding
le_cikis = LabelEncoder()
le_varis  = LabelEncoder()
df_full["cikis_enc"] = le_cikis.fit_transform(df_full["cikis_tm"])
df_full["varis_enc"] = le_varis.fit_transform(df_full["varis_tm"])

# Lag özellikleri (her koridor için ayrı ayrı)
print("Lag özellikleri hesaplanıyor...")
df_full = df_full.sort_values(["cikis_tm","varis_tm","tarih"])

for lag in [7, 14, 21, 28]:
    df_full[f"lag_{lag}"] = df_full.groupby(["cikis_tm","varis_tm"])["toplam_desi"].shift(lag)

# Rolling ortalamalar
for pencere in [7, 14, 28]:
    df_full[f"rolling_mean_{pencere}"] = (
        df_full.groupby(["cikis_tm","varis_tm"])["toplam_desi"]
        .transform(lambda x: x.shift(1).rolling(pencere, min_periods=1).mean())
    )

# Aynı haftanın günü için ortalama (son 4 hafta)
df_full["ayni_gun_4hafta_ort"] = df_full.groupby(["cikis_tm","varis_tm","haftanin_gunu"])["toplam_desi"]\
    .transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())

print("✓ Özellik mühendisliği tamamlandı")

# ─────────────────────────────────────────
# 3. MODEL EĞİTİMİ
# ─────────────────────────────────────────

OZELLIKLER = [
    "haftanin_gunu", "ayin_haftasi", "ay", "yilin_gunu", "hafta_sonu",
    "cikis_enc", "varis_enc",
    "lag_7", "lag_14", "lag_21", "lag_28",
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_28",
    "ayni_gun_4hafta_ort"
]

HEDEF = "toplam_desi"

# Eğitim: lag özellikleri olan tüm satırlar (ilk 28 gün hariç)
df_train = df_full.dropna(subset=OZELLIKLER).copy()

# Son 14 günü validasyon olarak ayır
val_baslangic = pd.Timestamp("2026-04-27")
df_egitim = df_train[df_train["tarih"] < val_baslangic]
df_val    = df_train[df_train["tarih"] >= val_baslangic]

X_train = df_egitim[OZELLIKLER]
y_train = df_egitim[HEDEF]
X_val   = df_val[OZELLIKLER]
y_val   = df_val[HEDEF]

print(f"\nEğitim seti: {len(X_train)} satır")
print(f"Validasyon seti: {len(X_val)} satır")

xgb_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbosity=0
)

print("XGBoost modeli eğitiliyor...")
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

mlp_model = make_pipeline(
    StandardScaler(),
    MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=300,
        early_stopping=True,
        random_state=42
    )
)

print("MLP Regressor (Neural Network) eğitiliyor...")
mlp_model.fit(X_train, y_train)

# Validasyon skoru
y_pred_xgb_val = np.maximum(xgb_model.predict(X_val), 0)
y_pred_mlp_val = np.maximum(mlp_model.predict(X_val), 0)

# ─── Optimal Ağırlık Araması (Grid Search) ───
# Her iki modelin validasyon tahminleri arasında en düşük MAPE'yi veren
# XGBoost ağırlığını (w) 0'dan 1'e kadar tarıyoruz.
best_mape = float("inf")
best_w = 1.0
for w in np.linspace(0, 1, 101):
    y_pred_blend = w * y_pred_xgb_val + (1 - w) * y_pred_mlp_val
    mape = mean_absolute_percentage_error(
        y_val[y_val > 0], y_pred_blend[y_val > 0]
    ) * 100
    if mape < best_mape:
        best_mape = mape
        best_w = w

xgb_mae = mean_absolute_error(y_val, y_pred_xgb_val)
xgb_mape = mean_absolute_percentage_error(y_val[y_val > 0], y_pred_xgb_val[y_val > 0]) * 100
mlp_mae  = mean_absolute_error(y_val, y_pred_mlp_val)
mlp_mape = mean_absolute_percentage_error(y_val[y_val > 0], y_pred_mlp_val[y_val > 0]) * 100

print(f"\n{'─'*55}")
print(f"MODEL KARŞILAŞTIRMASI (Validasyon Seti: ≥27 Nisan)")
print(f"{'─'*55}")
print(f"  XGBoost    → MAE: {xgb_mae:>10,.0f} desi | MAPE*: {xgb_mape:.2f}%")
print(f"  MLP Neural → MAE: {mlp_mae:>10,.0f} desi | MAPE*: {mlp_mape:.2f}%")
print(f"  (* MAPE yalnızca gerçek talep > 0 olan koridor-günler üzerinden)")
print(f"")
print(f"  Optimal XGBoost ağırlığı : {best_w:.2f}")
print(f"  Optimal MLP ağırlığı     : {1 - best_w:.2f}")
if best_w >= 0.99:
    print(f"  → KARAR: Ağırlık araması %100 XGBoost seçti.")
    print(f"    MLP validasyonda anlamlı katkı sağlamadı; nihai tahmin saf XGBoost'tur.")
else:
    print(f"  → KARAR: XGBoost ({best_w:.0%}) + MLP ({1-best_w:.0%}) karışımı kullanılıyor.")
print(f"{'─'*55}")

y_pred_val = best_w * y_pred_xgb_val + (1 - best_w) * y_pred_mlp_val
mae  = mean_absolute_error(y_val, y_pred_val)
mape_val = mean_absolute_percentage_error(
    y_val[y_val > 0], y_pred_val[y_val > 0]
) * 100

# ─────────────────────────────────────────
# 4. 11-17 MAYIS TAHMİNİ
# ─────────────────────────────────────────

print("\n11-17 Mayıs tahmini yapılıyor...")

tahmin_tarihleri = pd.date_range("2026-05-11", "2026-05-17", freq="D")

# Son bilinen lag değerlerini al (10 Mayıs'a kadar olan gerçek veri)
df_gecmis = df_full[df_full["tarih"] <= pd.Timestamp("2026-05-10")].copy()

tahmin_satirlari = []

for tarih in tahmin_tarihleri:
    for _, koridor in koridorlar.iterrows():
        cikis = koridor["cikis_tm"]
        varis = koridor["varis_tm"]

        gkdf = df_gecmis[(df_gecmis["cikis_tm"] == cikis) & (df_gecmis["varis_tm"] == varis)]\
               .sort_values("tarih")

        def get_lag(gun):
            t = tarih - pd.Timedelta(days=gun)
            row = gkdf[gkdf["tarih"] == t]
            return row["toplam_desi"].values[0] if len(row) > 0 else 0

        def get_rolling(pencere):
            son_n = gkdf.tail(pencere)["toplam_desi"]
            return son_n.mean() if len(son_n) > 0 else 0

        def get_ayni_gun_ort(gun_idx):
            ayni_gunler = gkdf[gkdf["haftanin_gunu"] == gun_idx].tail(4)["toplam_desi"]
            return ayni_gunler.mean() if len(ayni_gunler) > 0 else 0

        haftanin_gunu = tarih.dayofweek
        # ayin_haftasi: Eğitimle tutarlı formül — ayın gerçek hafta sırası (1–5)
        ayin_haftasi_val = (tarih.day - 1) // 7 + 1

        ozell = {
            "haftanin_gunu"    : haftanin_gunu,
            "ayin_haftasi"     : ayin_haftasi_val,
            "ay"               : tarih.month,
            "yilin_gunu"       : tarih.dayofyear,
            "hafta_sonu"       : int(haftanin_gunu >= 5),
            "cikis_enc"        : le_cikis.transform([cikis])[0],
            "varis_enc"        : le_varis.transform([varis])[0],
            "lag_7"            : get_lag(7),
            "lag_14"           : get_lag(14),
            "lag_21"           : get_lag(21),
            "lag_28"           : get_lag(28),
            "rolling_mean_7"   : get_rolling(7),
            "rolling_mean_14"  : get_rolling(14),
            "rolling_mean_28"  : get_rolling(28),
            "ayni_gun_4hafta_ort": get_ayni_gun_ort(haftanin_gunu),
        }
        tahmin_satirlari.append({
            "cikis_tm": cikis,
            "varis_tm": varis,
            "tarih"   : tarih,
            **ozell
        })

df_tahmin_input = pd.DataFrame(tahmin_satirlari)
X_tahmin = df_tahmin_input[OZELLIKLER]
tahmin_xgb = np.maximum(xgb_model.predict(X_tahmin), 0)
tahmin_mlp = np.maximum(mlp_model.predict(X_tahmin), 0)
tahminler = best_w * tahmin_xgb + (1 - best_w) * tahmin_mlp

df_tahmin_input["tahmin_desi"] = np.round(tahminler, 2)

# Sadece anlamlı tahminleri tut (>10 desi)
df_cikti = df_tahmin_input[df_tahmin_input["tahmin_desi"] > 10][
    ["cikis_tm", "varis_tm", "tarih", "tahmin_desi"]
].copy()

df_cikti.columns = ["Çıkış Transfer Merkezi", "Varış Transfer Merkezi", "Tarih", "Tahmin Edilen Desi"]
df_cikti["Tarih"] = df_cikti["Tarih"].dt.strftime("%Y-%m-%d")
df_cikti = df_cikti.sort_values(["Tarih", "Çıkış Transfer Merkezi", "Varış Transfer Merkezi"])

# ─────────────────────────────────────────
# 5. EXCEL ÇIKTI
# ─────────────────────────────────────────

cikti_yolu = os.path.join(OUT_DIR, "tahmin_11_17_mayis.xlsx")

with pd.ExcelWriter(cikti_yolu, engine="openpyxl") as writer:
    df_cikti.to_excel(writer, sheet_name="Tahminler", index=False)

    # Özet sheet
    ozet = df_cikti.copy()
    ozet["Tarih"] = pd.to_datetime(ozet["Tarih"])
    ozet_gunluk = ozet.groupby("Tarih")["Tahmin Edilen Desi"].agg(["sum","count"])\
                  .reset_index()
    ozet_gunluk.columns = ["Tarih", "Toplam Tahmin Desi", "Koridor Sayısı"]
    ozet_gunluk["Tarih"] = ozet_gunluk["Tarih"].dt.strftime("%Y-%m-%d")
    ozet_gunluk.to_excel(writer, sheet_name="Günlük Özet", index=False)

print(f"\n✓ Tahmin Excel kaydedildi: {cikti_yolu}")
print(f"  Toplam {len(df_cikti)} tahmin satırı")
print(f"\nGünlük toplam tahminler:")

for tarih in tahmin_tarihleri:
    tarih_str = tarih.strftime("%Y-%m-%d")
    gunluk = df_cikti[df_cikti["Tarih"] == tarih_str]["Tahmin Edilen Desi"].sum()
    gunler = ["Pzt","Sal","Çar","Per","Cum","Cmt","Paz"]
    print(f"  {tarih_str} ({gunler[tarih.dayofweek]}): {gunluk:,.0f} desi")

# Model ve tahminleri kaydet
xgb_model.save_model(os.path.join(DATA_DIR, "xgboost_model.json"))
with open(os.path.join(DATA_DIR, "mlp_model.pkl"), "wb") as f:
    pickle.dump(mlp_model, f)
with open(os.path.join(DATA_DIR, "ensemble_weights.pkl"), "wb") as f:
    pickle.dump({"xgb_weight": best_w, "mlp_weight": 1 - best_w}, f)

df_tahmin_input.to_pickle(os.path.join(DATA_DIR, "df_tahminler.pkl"))

print("\n✓ Model ve tahminler kaydedildi.")
print("  Bir sonraki adım: python 3_optimizasyon.py")
