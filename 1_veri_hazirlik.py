"""
1_veri_hazirlik.py
------------------
Veri setlerini okur, temizler ve keşifsel analiz yapar.
Çalıştır: python 1_veri_hazirlik.py
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
import os

import glob
import unicodedata

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def find_file(pattern):
    path_pattern = os.path.join(DATA_DIR, pattern)
    matches = glob.glob(path_pattern)
    if matches:
        return matches[0]
    # Fallback to normalized checking
    clean_pat = pattern.replace('*', '').lower()
    for name in os.listdir(DATA_DIR):
        n_name = unicodedata.normalize('NFC', name).lower()
        if clean_pat in n_name or clean_pat.replace('ı', 'i').replace('ç', 'c').replace('ğ', 'g').replace('ö', 'o').replace('ş', 's').replace('ü', 'u') in n_name:
            return os.path.join(DATA_DIR, name)
    raise FileNotFoundError(f"Could not find file matching pattern: {pattern} in {DATA_DIR}")

# ─────────────────────────────────────────
# 1. VERİLERİ OKU
# ─────────────────────────────────────────

print("=" * 60)
print("VERİ YÜKLEME")
print("=" * 60)

# Desi Talep
talep_path = find_file("*Desi_talep*.xlsx")
print(f"Desi Talep yükleniyor: {talep_path}")
df_talep = pd.read_excel(talep_path)
df_talep.columns = ["cikis_tm", "varis_tm", "tarih", "toplam_desi"]
df_talep["tarih"] = pd.to_datetime(df_talep["tarih"])
print(f"Desi Talep: {df_talep.shape[0]} satır, {df_talep['tarih'].nunique()} gün, "
      f"{df_talep[['cikis_tm','varis_tm']].drop_duplicates().shape[0]} koridor")

# Kiralık Araçlar
kiralik_path = find_file("*Kiral*k*.xlsx")
print(f"Kiralık Araçlar yükleniyor: {kiralik_path}")
df_kiralik = pd.read_excel(kiralik_path)
df_kiralik.columns = ["cikis_tm", "varis_tm", "arac_sayisi", "arac_turu"]
print(f"Kiralık Araçlar: {df_kiralik.shape[0]} güzergah")

# Araç Kapasite & Maliyet
maliyet_path = find_file("*Kapasite_Maliyet*.xlsx")
print(f"Araç Kapasite & Maliyet yükleniyor: {maliyet_path}")
df_maliyet = pd.read_excel(maliyet_path)
df_maliyet.columns = [
    "arac_turu", "kapasite_desi",
    "kiralik_gunluk_tl", "kiralik_km_tl",
    "spot_sabit_tl", "spot_km_tl"
]
print(f"Araç Maliyet: {df_maliyet.shape[0]} araç türü")

# Koordinatlar
koord_path = find_file("*Koordinatlar*.xlsx")
print(f"Koordinatlar yükleniyor: {koord_path}")
df_koord = pd.read_excel(koord_path)
df_koord.columns = ["tm_adi", "enlem", "boylam"]
print(f"Koordinatlar: {df_koord.shape[0]} transfer merkezi")

# ─────────────────────────────────────────
# 2. MESAFE MATRİSİ (Haversine)
# ─────────────────────────────────────────

def haversine_km(lat1, lon1, lat2, lon2):
    """İki koordinat arasındaki km cinsinden mesafe."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))

mesafe_dict = {}
for _, r1 in df_koord.iterrows():
    for _, r2 in df_koord.iterrows():
        km = haversine_km(r1["enlem"], r1["boylam"], r2["enlem"], r2["boylam"])
        mesafe_dict[(r1["tm_adi"], r2["tm_adi"])] = round(km, 1)

print(f"\nMesafe matrisi oluşturuldu: {len(mesafe_dict)} çift")
print("Örnek mesafeler:")
print(f"  İstanbul -> Yalova: {mesafe_dict.get(('İstanbul','Yalova'), 'yok')} km")
print(f"  İstanbul -> Eskişehir: {mesafe_dict.get(('İstanbul','Eskişehir'), 'yok')} km")
print(f"  Kocaeli -> Tekirdağ: {mesafe_dict.get(('Kocaeli','Tekirdağ'), 'yok')} km")

# ─────────────────────────────────────────
# 3. KİRALIK ARAÇ KAPASİTE HESABI
# ─────────────────────────────────────────

# Her kiralık güzergah için günlük toplam kapasiteyi hesapla
arac_kapasite = df_maliyet.set_index("arac_turu")["kapasite_desi"].to_dict()

df_kiralik["kiralik_kapasite_desi"] = (
    df_kiralik["arac_sayisi"] * df_kiralik["arac_turu"].map(arac_kapasite)
)

print("\nKiralık araç kapasiteleri:")
print(df_kiralik[["cikis_tm","varis_tm","arac_sayisi","arac_turu","kiralik_kapasite_desi"]].to_string(index=False))

# ─────────────────────────────────────────
# 4. EKSİK GÜN / KORİDOR ANALİZİ
# ─────────────────────────────────────────

print("\n" + "=" * 60)
print("VERİ KALİTESİ")
print("=" * 60)

print(f"Tarih aralığı: {df_talep['tarih'].min().date()} → {df_talep['tarih'].max().date()}")
print(f"Eksik değer: {df_talep['toplam_desi'].isna().sum()}")
print(f"Negatif desi: {(df_talep['toplam_desi'] < 0).sum()}")

# Haftalık pattern
df_talep["haftanin_gunu"] = df_talep["tarih"].dt.dayofweek
gunler = ["Pazartesi","Salı","Çarşamba","Perşembe","Cuma","Cumartesi","Pazar"]
print("\nHaftalık ortalama talep:")
for g, isim in enumerate(gunler):
    ort = df_talep[df_talep["haftanin_gunu"] == g]["toplam_desi"].mean()
    print(f"  {isim}: {ort:,.0f} desi")

# ─────────────────────────────────────────
# 5. VERİLERİ KAYDET (temizlenmiş)
# ─────────────────────────────────────────

df_talep.to_pickle(os.path.join(DATA_DIR, "df_talep.pkl"))
df_kiralik.to_pickle(os.path.join(DATA_DIR, "df_kiralik.pkl"))
df_maliyet.to_pickle(os.path.join(DATA_DIR, "df_maliyet.pkl"))
df_koord.to_pickle(os.path.join(DATA_DIR, "df_koord.pkl"))

import pickle
with open(os.path.join(DATA_DIR, "mesafe_dict.pkl"), "wb") as f:
    pickle.dump(mesafe_dict, f)

print("\n✓ Tüm veriler temizlendi ve kaydedildi.")
print("  Bir sonraki adım: python 2_tahmin_modeli.py")
