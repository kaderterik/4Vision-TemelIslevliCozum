"""
3_optimizasyon.py
-----------------
Tahmin edilen taleplere göre spot araç optimizasyonu yapar.

Yöntem: Branch-and-Bound (DFS) — Matematiksel Kesin (Exact) Çözücü
  - Bu fazda konsolidasyon (yük birleştirme) kapsam dışıdır.
  - Bu nedenle problem koridor × gün bazında ayrıştırılabilirdir (separable).
  - Her bağımsız alt-problem için Branch-and-Bound ile kanıtlanmış
    global optimum elde edilmektedir; sezgisel yöntemlere (GA, ALNS vb.)
    gerek yoktur.

Çıktı: outputs/arac_planlama_11_17_mayis.xlsx
Çalıştır: python 3_optimizasyon.py
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 60)
print("ARAÇ OPTİMİZASYONU (Branch-and-Bound Global Optimum)")
print("=" * 60)

# ─────────────────────────────────────────
# 1. VERİ YÜKLE
# ─────────────────────────────────────────

df_kiralik = pd.read_pickle(os.path.join(DATA_DIR, "df_kiralik.pkl"))
df_maliyet = pd.read_pickle(os.path.join(DATA_DIR, "df_maliyet.pkl"))

with open(os.path.join(DATA_DIR, "mesafe_dict.pkl"), "rb") as f:
    mesafe_dict = pickle.load(f)

# Tahmin çıktısını yükle
df_tahmin = pd.read_pickle(os.path.join(DATA_DIR, "df_tahminler.pkl"))
df_tahmin = df_tahmin[df_tahmin["tahmin_desi"] > 10][
    ["cikis_tm", "varis_tm", "tarih", "tahmin_desi"]
].copy()

print(f"Tahmin satırı: {len(df_tahmin)}")

# ─────────────────────────────────────────
# 2. ARAÇ BİLGİLERİ
# ─────────────────────────────────────────

araclar = {}
for _, r in df_maliyet.iterrows():
    araclar[r["arac_turu"]] = {
        "kapasite"   : r["kapasite_desi"],
        "spot_sabit" : r["spot_sabit_tl"],
        "spot_km"    : r["spot_km_tl"],
    }

arac_sira = sorted(araclar.keys(), key=lambda x: araclar[x]["kapasite"], reverse=True)
print("\nAraç türleri (büyükten küçüğe kapasite):")
for a in arac_sira:
    print(f"  {a}: {araclar[a]['kapasite']:,} desi | "
          f"Spot: {araclar[a]['spot_sabit']:,} TL sabit + {araclar[a]['spot_km']} TL/km")

# Kiralık araç kapasite tablosu
kiralik_kapasite = {}
for _, r in df_kiralik.iterrows():
    key = (r["cikis_tm"], r["varis_tm"])
    kap = r["arac_sayisi"] * araclar[r["arac_turu"]]["kapasite"]
    kiralik_kapasite[key] = kiralik_kapasite.get(key, 0) + kap

# ─────────────────────────────────────────
# 4. BRANCH AND BOUND KESİN ÇÖZÜ CÜ
# ─────────────────────────────────────────

# Şartname kısıtı: Spot araç kapasitesinin en az %10'u dolu olmalıdır
MIN_DOLULUK = 0.10

def solve_exact_spot(demand, km):
    """
    Kalan desi ve km için en düşük maliyetli spot araç kombinasyonunu
    Branch-and-Bound (DFS) ile matematiksel olarak kesin (optimal) bulur.

    Kısıt (Şartname FAQ #1): Her spot araç, kapasitesinin en az %10'u dolu olmalıdır.
    Bu nedenle, bir araç tipi için count adet araç seçildiğinde:
      demand_per_vehicle = min(cur_demand, count × cap) / count ≥ MIN_DOLULUK × cap
    sağlanmazsa o count değeri elenir.
    """
    if demand <= 0:
        return {}, 0.0

    v_list = [(name, araclar[name]) for name in arac_sira]

    # Hiçbir araç türü minimum dolulukla çalışamıyorsa hemen dön
    min_fill_desi = min(info["kapasite"] * MIN_DOLULUK for _, info in v_list)
    if demand < min_fill_desi:
        return {}, 0.0

    best_cost = float("inf")
    best_combo = {}

    def dfs(idx, cur_demand, cur_cost, cur_combo):
        nonlocal best_cost, best_combo
        if cur_demand <= 0:
            if cur_cost < best_cost:
                best_cost = cur_cost
                best_combo = cur_combo.copy()
            return
        if idx >= len(v_list):
            return
        if cur_cost >= best_cost:
            return

        name, info = v_list[idx]
        cap  = info["kapasite"]
        cost = info["spot_sabit"] + km * info["spot_km"]
        min_dolu = cap * MIN_DOLULUK   # Bu tür için min. dolu desi / araç

        max_needed = int(np.ceil(cur_demand / cap))
        for count in range(max_needed + 1):
            if cur_cost + count * cost >= best_cost:
                break

            if count > 0:
                # %10 doluluk kısıtı: Araç başına taşınan desi ≥ min_dolu
                # demand_per_vehicle = min(cur_demand, count×cap) / count
                demand_per_veh = min(cur_demand, count * cap) / count
                if demand_per_veh < min_dolu:
                    # Bu count geçersiz — daha fazla araç da iyileşmez, skip
                    break

            cur_combo[name] = count
            dfs(idx + 1, cur_demand - count * cap, cur_cost + count * cost, cur_combo)
            del cur_combo[name]

    dfs(0, demand, 0, {})

    final_combo = {n: c for n, c in best_combo.items() if c > 0}
    total_cost = sum(
        count * (araclar[n]["spot_sabit"] + km * araclar[n]["spot_km"])
        for n, count in final_combo.items()
    )
    return final_combo, total_cost


# ─────────────────────────────────────────
# 5. HER GÜN × HER KORİDOR İÇİN PLANLAMA
# ─────────────────────────────────────────

print("\nOptimizasyon çalışıyor (Branch-and-Bound)...")

plan_satirlari = []
toplam_kiralik_maliyet = 0
toplam_spot_maliyet = 0

tahmin_tarihleri = sorted(df_tahmin["tarih"].unique())

for tarih in tahmin_tarihleri:
    gun_talep = df_tahmin[df_tahmin["tarih"] == tarih]

    for _, satir in gun_talep.iterrows():
        cikis = satir["cikis_tm"]
        varis = satir["varis_tm"]
        talep = satir["tahmin_desi"]
        km    = mesafe_dict.get((cikis, varis), 300.0) # Varsayılan mesafe 300 km

        # Kiralık kapasite düşümü
        kiralik_kap = kiralik_kapasite.get((cikis, varis), 0)
        kalan_talep = max(talep - kiralik_kap, 0)

        # Kiralık araç maliyeti hesaplama
        kiralik_satirlari = []
        for _, kr in df_kiralik.iterrows():
            if kr["cikis_tm"] == cikis and kr["varis_tm"] == varis:
                kiralik_row = df_maliyet[df_maliyet["arac_turu"] == kr["arac_turu"]].iloc[0]
                km_maliyet  = km * kiralik_row["kiralik_km_tl"]
                sabit       = kiralik_row["kiralik_gunluk_tl"]
                arac_maliyet = (sabit + km_maliyet) * kr["arac_sayisi"]
                
                kiralik_satirlari.append({
                    "Tarih"             : tarih.strftime("%Y-%m-%d"),
                    "Çıkış TM"          : cikis,
                    "Varış TM"          : varis,
                    "Araç Türü"         : kr["arac_turu"],
                    "Araç Sayısı"       : kr["arac_sayisi"],
                    "Araç Tipi"         : "Kiralık",
                    "Mesafe (km)"       : round(km, 1),
                    "Tahmin Talep (desi)": round(talep, 1),
                    "Yüklenen Desi"     : round(min(araclar[kr["arac_turu"]]["kapasite"] * kr["arac_sayisi"], talep), 1),
                    "Maliyet (TL)"      : round(arac_maliyet, 2),
                })
                toplam_kiralik_maliyet += arac_maliyet

        plan_satirlari.extend(kiralik_satirlari)

        # Spot araç optimizasyonu (Şartname kısıtı: min %10 doluluk)
        # En küçük araç = Kamyonet (5600 desi) → min eşik = 560 desi
        min_spot_esik = min(info["kapasite"] for info in araclar.values()) * MIN_DOLULUK
        if kalan_talep >= min_spot_esik:
            combo, cost = solve_exact_spot(kalan_talep, km)
            for v_name, count in combo.items():
                if count > 0:
                    v_cost = (araclar[v_name]["spot_sabit"] + km * araclar[v_name]["spot_km"]) * count
                    plan_satirlari.append({
                        "Tarih"             : tarih.strftime("%Y-%m-%d"),
                        "Çıkış TM"          : cikis,
                        "Varış TM"          : varis,
                        "Araç Türü"         : v_name,
                        "Araç Sayısı"       : count,
                        "Araç Tipi"         : "Spot",
                        "Mesafe (km)"       : round(km, 1),
                        "Tahmin Talep (desi)": round(talep, 1),
                        "Yüklenen Desi"     : round(min(araclar[v_name]["kapasite"] * count, kalan_talep), 1),
                        "Maliyet (TL)"      : round(v_cost, 2),
                    })
                    toplam_spot_maliyet += v_cost

df_plan = pd.DataFrame(plan_satirlari)

# ─────────────────────────────────────────
# 10. EXCEL ÇIKTI VE ÖZET
# ─────────────────────────────────────────

toplam = toplam_kiralik_maliyet + toplam_spot_maliyet

print(f"\n{'='*60}")
print("OPTİMİZASYON SONUÇLARI")
print(f"{'='*60}")
print(f"  Kiralık araç maliyeti : {toplam_kiralik_maliyet:>15,.2f} TL")
print(f"  Spot araç maliyeti    : {toplam_spot_maliyet:>15,.2f} TL")
print(f"  TOPLAM MALİYET        : {toplam:>15,.2f} TL")
print(f"{'='*60}")

# Günlük özet
print("\nGünlük maliyet özeti:")
gunluk_ozet = df_plan.groupby(["Tarih", "Araç Tipi"])["Maliyet (TL)"].sum().unstack(fill_value=0)
print(gunluk_ozet.to_string())

# Excel yaz
cikti_yolu = os.path.join(OUT_DIR, "arac_planlama_11_17_mayis.xlsx")

with pd.ExcelWriter(cikti_yolu, engine="openpyxl") as writer:
    # Ana plan
    df_plan.to_excel(writer, sheet_name="Araç Planı", index=False)

    # Günlük özet
    ozet_data = df_plan.groupby(["Tarih", "Araç Tipi"]).agg(
        Toplam_Maliyet=("Maliyet (TL)", "sum"),
        Toplam_Arac=("Araç Sayısı", "sum"),
        Toplam_Desi=("Yüklenen Desi", "sum"),
    ).reset_index()
    ozet_data.to_excel(writer, sheet_name="Günlük Özet", index=False)

    # Maliyet özeti
    ozet_df = pd.DataFrame([
        {"Kategori": "Kiralık Araç Toplam", "Maliyet (TL)": round(toplam_kiralik_maliyet, 2)},
        {"Kategori": "Spot Araç Toplam",    "Maliyet (TL)": round(toplam_spot_maliyet, 2)},
        {"Kategori": "GENEL TOPLAM",         "Maliyet (TL)": round(toplam, 2)},
    ])
    ozet_df.to_excel(writer, sheet_name="Maliyet Özeti", index=False)

print(f"\n✓ Araç planı kaydedildi: {cikti_yolu}")
print(f"  Toplam {len(df_plan)} satır araç ataması")

print(f"\n✓ Araç planı kaydedildi: {cikti_yolu}")
print(f"  Toplam {len(df_plan)} satır araç ataması")

# Toplam maliyeti kaydet (README için)
maliyet_txt_yolu = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TOPLAM_MALIYET.txt")
with open(maliyet_txt_yolu, "w") as f:
    f.write(f"{toplam:.2f}")

# ─────────────────────────────────────────
# 11. DASHBOARD VERİSİNİ HAZIRLA (JSON)
# ─────────────────────────────────────────
print("\nJSON veri yapısı oluşturuluyor...")
import json

df_plan_str = df_plan.copy()
df_plan_str["Tarih"] = df_plan_str["Tarih"].astype(str)

df_tahmin_str = df_tahmin.copy()
df_tahmin_str["tarih"] = df_tahmin_str["tarih"].dt.strftime("%Y-%m-%d")

# 1. KPI Metrikleri
total_cost = float(df_plan["Maliyet (TL)"].sum())
rental_cost = float(df_plan[df_plan["Araç Tipi"] == "Kiralık"]["Maliyet (TL)"].sum())
spot_cost = float(df_plan[df_plan["Araç Tipi"] == "Spot"]["Maliyet (TL)"].sum())
total_vehicles = int(df_plan["Araç Sayısı"].sum())
total_desi = float(df_plan["Yüklenen Desi"].sum())

# Yarışma baz hesaplamaları
baseline_cost = 13309944.30
net_saving = baseline_cost - total_cost
saving_percent = (net_saving / baseline_cost) * 100

# 2. Günlük Maliyetler
daily_costs = df_plan_str.groupby(["Tarih", "Araç Tipi"])["Maliyet (TL)"].sum().unstack(fill_value=0).reset_index()
daily_costs_list = []
for _, r in daily_costs.iterrows():
    daily_costs_list.append({
        "tarih": r["Tarih"],
        "kiralik": float(r.get("Kiralık", 0)),
        "spot": float(r.get("Spot", 0))
    })

# 3. Araç Türü Dağılımı (Sadece Spot)
spot_vehicles = df_plan_str[df_plan_str["Araç Tipi"] == "Spot"].groupby("Araç Türü")["Araç Sayısı"].sum().reset_index()
vehicle_dist = []
for _, r in spot_vehicles.iterrows():
    vehicle_dist.append({
        "arac_turu": r["Araç Türü"],
        "arac_sayisi": int(r["Araç Sayısı"])
    })

# 4. Günlük Toplam Talep
daily_forecast = df_tahmin_str.groupby("tarih")["tahmin_desi"].sum().reset_index()
daily_forecast_list = []
for _, r in daily_forecast.iterrows():
    daily_forecast_list.append({
        "tarih": r["tarih"],
        "desi": float(r["tahmin_desi"])
    })

# 5. En Çok Talep Alan 10 Koridor
df_tahmin_str["Koridor"] = df_tahmin_str["cikis_tm"] + " -> " + df_tahmin_str["varis_tm"]
top_corridors = df_tahmin_str.groupby(["cikis_tm", "varis_tm", "Koridor"])["tahmin_desi"].sum().reset_index()\
                .sort_values(by="tahmin_desi", ascending=False).head(10)
top_corridors_list = []
for _, r in top_corridors.iterrows():
    top_corridors_list.append({
        "koridor": r["Koridor"],
        "cikis": r["cikis_tm"],
        "varis": r["varis_tm"],
        "desi": float(r["tahmin_desi"])
    })

# 6. Tarih Bazlı Detaylı Sefer Listesi
plan_details = {}
for date in df_plan_str["Tarih"].unique():
    day_df = df_plan_str[df_plan_str["Tarih"] == date]
    day_list = []
    for _, r in day_df.iterrows():
        day_list.append({
            "cikis": r["Çıkış TM"],
            "varis": r["Varış TM"],
            "arac_turu": r["Araç Türü"],
            "arac_sayisi": int(r["Araç Sayısı"]),
            "arac_tipi": r["Araç Tipi"],
            "mesafe": float(r["Mesafe (km)"]),
            "talep": float(r["Tahmin Talep (desi)"]),
            "yuklenen": float(r["Yüklenen Desi"]),
            "maliyet": float(r["Maliyet (TL)"])
        })
    plan_details[date] = day_list

# 7. Transfer Merkezleri Koordinatları
df_koord = pd.read_pickle(os.path.join(DATA_DIR, "df_koord.pkl"))
coordinates = []
for _, r in df_koord.iterrows():
    coordinates.append({
        "name": r["tm_adi"],
        "lat": float(r["enlem"]),
        "lon": float(r["boylam"])
    })

# Paketle
dashboard_data = {
    "kpis": {
        "total_cost": total_cost,
        "rental_cost": rental_cost,
        "spot_cost": spot_cost,
        "total_vehicles": total_vehicles,
        "total_desi": total_desi,
        "baseline_cost": baseline_cost,
        "net_saving": net_saving,
        "saving_percent": saving_percent
    },
    "daily_costs": daily_costs_list,
    "vehicle_dist": vehicle_dist,
    "daily_forecast": daily_forecast_list,
    "top_corridors": top_corridors_list,
    "plan_details": plan_details,
    "coordinates": coordinates
}

# JSON dosyasına kaydet
json_path = os.path.join(DATA_DIR, "dashboard_data.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(dashboard_data, f, ensure_ascii=False, indent=2)
print(f"✓ dashboard_data.json kaydedildi: {json_path}")


# ─────────────────────────────────────────
# 12. PREMİUM STANDALONE HTML GENERATION
# ─────────────────────────────────────────
print("Premium HTML Dashboard arayüzü oluşturuluyor...")

html_template = """<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>TEKNOFEST — Lojistik Anahat Optimizasyonu</title>
    <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><rect width='100' height='100' rx='18' fill='%230c0f1d'/><rect width='100' height='100' rx='18' fill='none' stroke='%23ff6000' stroke-width='6'/><text x='50' y='67' font-family='Arial Black,Arial' font-weight='900' font-size='52' text-anchor='middle' fill='%23ff6000'>T</text></svg>">
    
    <!-- Google Fonts -->
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Outfit:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    
    <!-- Chart.js -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    
    <!-- Leaflet.js (for maps) -->
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    
    <style>
        :root {
            --bg-color: #070a13;
            --sidebar-bg: #0c0f1d;
            --card-bg: rgba(18, 24, 43, 0.75);
            --card-border: rgba(255, 255, 255, 0.05);
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --primary: #ff6000;
            --primary-light: #ff7d26;
            --primary-glow: rgba(255, 96, 0, 0.2);
            --cyan: #06b6d4;
            --cyan-glow: rgba(6, 182, 212, 0.15);
            --green: #10b981;
            --green-glow: rgba(16, 185, 129, 0.2);
            --purple: #8b5cf6;
            --purple-glow: rgba(139, 92, 246, 0.15);
            --red: #f43f5e;
            --red-glow: rgba(244, 63, 94, 0.15);
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: 'Plus Jakarta Sans', 'Outfit', sans-serif;
            scroll-behavior: smooth;
        }

        body {
            background-color: var(--bg-color);
            background-image: 
                radial-gradient(at 0% 0%, rgba(255, 96, 0, 0.05) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(6, 182, 212, 0.05) 0px, transparent 50%);
            background-attachment: fixed;
            color: var(--text-primary);
            display: flex;
            min-height: 100vh;
            overflow-x: hidden;
        }

        /* Custom Scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-track {
            background: rgba(15, 23, 42, 0.3);
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(148, 163, 184, 0.2);
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(255, 96, 0, 0.5);
        }

        /* Sidebar Style */
        .sidebar {
            width: 280px;
            background-color: var(--sidebar-bg);
            border-right: 1px solid var(--card-border);
            padding: 35px 25px;
            display: flex;
            flex-direction: column;
            position: fixed;
            top: 0;
            bottom: 0;
            left: 0;
            z-index: 100;
            box-shadow: 10px 0 30px rgba(0, 0, 0, 0.25);
        }

        .logo-container {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            margin-bottom: 45px;
            padding-bottom: 25px;
            border-bottom: 1px solid var(--card-border);
            gap: 6px;
        }

        .logo-badge {
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 2.5px;
            color: rgba(255,255,255,0.35);
            text-transform: uppercase;
        }

        .logo-wordmark {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 28px;
            font-weight: 900;
            letter-spacing: -1px;
            line-height: 1;
        }

        .logo-tek  { color: #ffffff; }
        .logo-no   { color: var(--primary); }
        .logo-fest { color: #ffffff; }

        .nav-menu {
            list-style: none;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }

        .nav-item a {
            display: flex;
            align-items: center;
            gap: 15px;
            color: var(--text-secondary);
            text-decoration: none;
            padding: 14px 18px;
            border-radius: 12px;
            font-weight: 600;
            font-size: 14.5px;
            transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
            border: 1px solid transparent;
        }

        .nav-item a:hover, .nav-item.active a {
            color: #ffffff;
            background: linear-gradient(135deg, rgba(255, 96, 0, 0.12) 0%, rgba(255, 96, 0, 0.03) 100%);
            border: 1px solid rgba(255, 96, 0, 0.25);
            box-shadow: 0 4px 20px rgba(255, 96, 0, 0.05);
        }

        .nav-item.active a {
            border-left: 4px solid var(--primary);
        }

        .status-panel {
            margin-top: auto;
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid var(--card-border);
            border-radius: 14px;
            padding: 20px;
        }

        .status-item {
            font-size: 13px;
            margin-bottom: 10px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .status-item:last-child {
            margin-bottom: 0;
        }

        .status-label {
            color: var(--text-secondary);
        }

        .status-val {
            font-weight: 700;
            color: #ffffff;
        }

        .pulse-indicator {
            width: 8px;
            height: 8px;
            background-color: var(--green);
            border-radius: 50%;
            display: inline-block;
            margin-right: 6px;
            box-shadow: 0 0 10px var(--green);
            animation: pulse-glow 1.5s infinite;
        }

        @keyframes pulse-glow {
            0% { transform: scale(0.9); opacity: 0.6; }
            50% { transform: scale(1.2); opacity: 1; box-shadow: 0 0 14px var(--green); }
            100% { transform: scale(0.9); opacity: 0.6; }
        }

        /* Main Content Style */
        .content {
            margin-left: 280px;
            flex: 1;
            padding: 45px 50px;
            max-width: 1680px;
            width: calc(100% - 280px);
        }

        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 35px;
            animation: fadeIn 0.8s ease-out;
        }

        .header-title h1 {
            font-size: 34px;
            font-weight: 800;
            letter-spacing: -0.75px;
            color: #ffffff;
            background: linear-gradient(135deg, #ffffff 30%, #ff8c00 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .header-title p {
            color: var(--text-secondary);
            margin-top: 6px;
            font-size: 15px;
        }

        .date-pill {
            background: rgba(255, 96, 0, 0.1);
            border: 1px solid rgba(255, 96, 0, 0.25);
            padding: 8px 18px;
            border-radius: 30px;
            color: var(--primary-light);
            font-weight: 700;
            font-size: 13.5px;
            display: flex;
            align-items: center;
            gap: 8px;
            box-shadow: 0 4px 15px rgba(255, 96, 0, 0.05);
        }

        /* KPI Grid */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 22px;
            margin-bottom: 35px;
            animation: fadeIn 1s ease-out;
        }

        .card-kpi {
            background: var(--card-bg);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--card-border);
            border-radius: 18px;
            padding: 24px;
            position: relative;
            overflow: hidden;
            box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.4);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .card-kpi:hover {
            transform: translateY(-5px);
            border-color: rgba(255, 255, 255, 0.12);
            box-shadow: 0 15px 35px -5px rgba(0, 0, 0, 0.5);
        }

        .card-kpi::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 4px;
        }

        .kpi-total::before { background: linear-gradient(90deg, var(--cyan), #3b82f6); }
        .kpi-rental::before { background: linear-gradient(90deg, #60a5fa, #3b82f6); }
        .kpi-spot::before { background: linear-gradient(90deg, var(--primary), #ea580c); }
        .kpi-saving::before { background: linear-gradient(90deg, var(--green), #059669); }
        .kpi-load::before { background: linear-gradient(90deg, var(--purple), #7c3aed); }

        .kpi-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
        }

        .card-kpi .label {
            font-size: 13.5px;
            color: var(--text-secondary);
            font-weight: 700;
            letter-spacing: 0.25px;
        }

        .kpi-icon-container {
            width: 38px;
            height: 38px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .kpi-total .kpi-icon-container { background: rgba(6, 182, 212, 0.1); color: var(--cyan); }
        .kpi-rental .kpi-icon-container { background: rgba(96, 165, 250, 0.1); color: #60a5fa; }
        .kpi-spot .kpi-icon-container { background: rgba(255, 96, 0, 0.1); color: var(--primary); }
        .kpi-saving .kpi-icon-container { background: rgba(16, 185, 129, 0.1); color: var(--green); }
        .kpi-load .kpi-icon-container { background: rgba(139, 92, 246, 0.1); color: var(--purple); }

        .card-kpi .value {
            font-size: 24px;
            font-weight: 800;
            color: #ffffff;
            letter-spacing: -0.5px;
        }

        .kpi-footer {
            margin-top: 12px;
            font-size: 12px;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .badge-trend {
            padding: 2px 6px;
            border-radius: 4px;
            font-weight: 700;
        }

        .badge-trend-green {
            background-color: rgba(16, 185, 129, 0.15);
            color: var(--green);
            border: 1px solid rgba(16, 185, 129, 0.2);
        }

        .badge-trend-blue {
            background-color: rgba(6, 182, 212, 0.15);
            color: var(--cyan);
            border: 1px solid rgba(6, 182, 212, 0.2);
        }

        .kpi-subtext {
            color: var(--text-muted);
        }

        /* Charts Section */
        .charts-grid {
            display: grid;
            grid-template-columns: 2.2fr 1.1fr;
            gap: 22px;
            margin-bottom: 25px;
            animation: fadeIn 1.2s ease-out;
        }

        .charts-row-full {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 22px;
            margin-bottom: 35px;
            animation: fadeIn 1.3s ease-out;
        }

        .card-chart {
            background: var(--card-bg);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--card-border);
            border-radius: 20px;
            padding: 26px;
            box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.4);
            transition: all 0.3s ease;
        }

        .card-chart:hover {
            border-color: rgba(255, 255, 255, 0.08);
        }

        .chart-header-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 22px;
        }

        .chart-header {
            font-size: 17px;
            font-weight: 700;
            color: #ffffff;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .chart-header::before {
            content: '';
            width: 4px;
            height: 16px;
            background-color: var(--primary);
            border-radius: 2px;
            display: inline-block;
        }

        .chart-container {
            position: relative;
            width: 100%;
            height: 310px;
        }

        .pie-container {
            height: 280px;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        /* Interactive Map */
        .map-section {
            margin-bottom: 35px;
            animation: fadeIn 1.4s ease-out;
        }

        #map-container {
            height: 520px;
            border-radius: 16px;
            border: 1px solid var(--card-border);
            box-shadow: inset 0 0 20px rgba(0,0,0,0.6);
        }

        /* Table Section */
        .table-section {
            background: var(--card-bg);
            backdrop-filter: blur(16px);
            border: 1px solid var(--card-border);
            border-radius: 20px;
            padding: 26px;
            box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.4);
            margin-bottom: 20px;
            animation: fadeIn 1.5s ease-out;
        }

        .table-controls {
            display: flex;
            gap: 15px;
            margin-bottom: 22px;
            align-items: center;
        }

        .filter-select, .search-input {
            background-color: rgba(10, 15, 28, 0.85);
            border: 1px solid var(--card-border);
            color: #ffffff;
            padding: 12px 18px;
            border-radius: 10px;
            outline: none;
            font-size: 14px;
            font-weight: 500;
            transition: all 0.3s ease;
        }

        .filter-select:focus, .search-input:focus {
            border-color: var(--primary);
            box-shadow: 0 0 12px var(--primary-glow);
        }

        .filter-select {
            cursor: pointer;
            padding-right: 30px;
        }

        .search-input {
            flex: 1;
            max-width: 320px;
        }

        .table-wrapper {
            overflow-x: auto;
            max-height: 480px;
            overflow-y: auto;
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.03);
        }

        table {
            width: 100%;
            border-collapse: collapse;
            text-align: left;
        }

        th {
            background-color: rgba(13, 19, 35, 0.95);
            color: #ffffff;
            padding: 16px 20px;
            font-size: 13.5px;
            font-weight: 700;
            position: sticky;
            top: 0;
            border-bottom: 2px solid var(--card-border);
            z-index: 10;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        td {
            padding: 14px 20px;
            font-size: 14px;
            color: var(--text-secondary);
            border-bottom: 1px solid rgba(255, 255, 255, 0.02);
            transition: all 0.2s ease;
        }

        tr {
            transition: background-color 0.2s ease;
        }

        tr:hover td {
            color: #ffffff;
            background-color: rgba(255, 255, 255, 0.02);
        }

        .badge {
            padding: 5px 10px;
            border-radius: 8px;
            font-size: 11.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.25px;
            display: inline-block;
        }

        .badge-kiralik {
            background-color: rgba(96, 165, 250, 0.12);
            color: #60a5fa;
            border: 1px solid rgba(96, 165, 250, 0.25);
        }

        .badge-spot {
            background-color: rgba(255, 96, 0, 0.12);
            color: var(--primary-light);
            border: 1px solid rgba(255, 96, 0, 0.25);
        }

        /* Animations */
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(15px); }
            to { opacity: 1; transform: translateY(0); }
        }

        /* Responsive design */
        @media (max-width: 1300px) {
            .kpi-grid {
                grid-template-columns: repeat(3, 1fr);
            }
            .charts-grid, .charts-row-full {
                grid-template-columns: 1fr;
            }
        }

        @media (max-width: 900px) {
            body {
                flex-direction: column;
            }
            .sidebar {
                width: 100%;
                height: auto;
                position: relative;
                padding: 25px;
            }
            .content {
                margin-left: 0;
                width: 100%;
                padding: 25px;
            }
            .kpi-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }

        @media (max-width: 600px) {
            .kpi-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>

    <!-- SIDEBAR -->
    <div class="sidebar">
        <div class="logo-container">
            <div class="logo-wordmark">
                <span class="logo-tek">TEKNO</span><span class="logo-no">FE</span><span class="logo-fest">ST</span>
            </div>
            <div class="logo-badge">Lojistik Optimizasyon</div>
        </div>
        <ul class="nav-menu">
            <li class="nav-item active"><a href="#kpi-section">📊 Genel Durum</a></li>
            <li class="nav-item"><a href="#charts-section">📈 Analiz Raporları</a></li>
            <li class="nav-item"><a href="#map-section">🗺️ Coğrafi Yol Ağı</a></li>
            <li class="nav-item"><a href="#table-section">📋 Detaylı Sefer Planı</a></li>
        </ul>
        <div class="status-panel">
            <div class="status-item">
                <span class="status-label">Ağ Durumu</span>
                <span class="status-val" style="color: var(--green);">
                    <span class="pulse-indicator"></span>Aktif
                </span>
            </div>
            <div class="status-item">
                <span class="status-label">Tahmin Modeli</span>
                <span class="status-val">XGBoost (Optimal)</span>
            </div>
            <div class="status-item">
                <span class="status-label">Opt. Algoritması</span>
                <span class="status-val" style="color: var(--primary-light);">Branch & Bound</span>
            </div>
        </div>
    </div>

    <!-- MAIN CONTENT -->
    <div class="content">
        <!-- HEADER -->
        <div class="header">
            <div class="header-title">
                <h1>Lojistik Anahat Optimizasyon Arayüzü</h1>
                <p>Yapay Zeka Destekli 11-17 Mayıs 2026 Sefer ve Kaynak Planlama Sonuçları</p>
            </div>
            <div class="date-pill">
                <svg width="16" height="16" fill="currentColor" viewBox="0 0 16 16">
                    <path d="M3.5 0a.5.5 0 0 1 .5.5V1h8V.5a.5.5 0 0 1 1 0V1h1a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H2a2 2 0 0 1-2-2V3a2 2 0 0 1 2-2h1V.5a.5.5 0 0 1 .5-.5zM1 4v10a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V4H1z"/>
                </svg>
                <span>11 - 17 Mayıs 2026</span>
            </div>
        </div>

        <!-- KPI CARDS -->
        <div class="kpi-grid" id="kpi-section">
            <!-- TOPLAM MALİYET -->
            <div class="card-kpi kpi-total">
                <div class="kpi-header">
                    <span class="label">Toplam Sefer Maliyeti</span>
                    <div class="kpi-icon-container">
                        <svg width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                            <rect x="2" y="4" width="20" height="16" rx="2" ry="2"></rect>
                            <line x1="12" y1="18" x2="12" y2="6"></line>
                            <path d="M17 12H7"></path>
                        </svg>
                    </div>
                </div>
                <div class="value" id="kpi-total-val">0.00 TL</div>
                <div class="kpi-footer">
                    <span class="badge-trend badge-trend-blue">B&B Kesin Çözüm</span>
                    <span class="kpi-subtext">Kanıtlanmış Global Optimum</span>
                </div>
            </div>

            <!-- KİRALIK MALİYET -->
            <div class="card-kpi kpi-rental">
                <div class="kpi-header">
                    <span class="label">Kiralık Filo Maliyeti</span>
                    <div class="kpi-icon-container">
                        <svg width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                            <rect x="1" y="3" width="15" height="13"></rect>
                            <polygon points="16 8 20 8 23 11 23 16 16 16 16 8"></polygon>
                            <circle cx="5.5" cy="18.5" r="2.5"></circle>
                            <circle cx="18.5" cy="18.5" r="2.5"></circle>
                        </svg>
                    </div>
                </div>
                <div class="value" id="kpi-rental-val">0.00 TL</div>
                <div class="kpi-footer">
                    <span class="kpi-subtext">Sabit Sözleşmeli Araçlar</span>
                </div>
            </div>

            <!-- SPOT MALİYET -->
            <div class="card-kpi kpi-spot">
                <div class="kpi-header">
                    <span class="label">Spot Araç Maliyeti</span>
                    <div class="kpi-icon-container">
                        <svg width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                            <circle cx="12" cy="12" r="10"></circle>
                            <polyline points="12 6 12 12 16 14"></polyline>
                        </svg>
                    </div>
                </div>
                <div class="value" id="kpi-spot-val">0.00 TL</div>
                <div class="kpi-footer">
                    <span class="kpi-subtext">Dinamik İhtiyaç Kaynaklı</span>
                </div>
            </div>

            <!-- TOPLAM TASARRUF -->
            <div class="card-kpi kpi-saving">
                <div class="kpi-header">
                    <span class="label">Net Maliyet Tasarrufu</span>
                    <div class="kpi-icon-container">
                        <svg width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                            <polyline points="23 18 13.5 8.5 8.5 13.5 1 6"></polyline>
                            <polyline points="17 18 23 18 23 12"></polyline>
                        </svg>
                    </div>
                </div>
                <div class="value" id="kpi-saving-val" style="color: var(--green);">0.00 TL</div>
                <div class="kpi-footer">
                    <span class="badge-trend badge-trend-green" id="kpi-saving-pct">%0.0</span>
                    <span class="kpi-subtext">Baz Senaryoya Göre Kazanç</span>
                </div>
            </div>

            <!-- HACİM VE SEFER -->
            <div class="card-kpi kpi-load">
                <div class="kpi-header">
                    <span class="label">Taşınan Hacim & Sefer</span>
                    <div class="kpi-icon-container">
                        <svg width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
                        </svg>
                    </div>
                </div>
                <div class="value" id="kpi-load-val">0 Desi</div>
                <div class="kpi-footer">
                    <span class="kpi-subtext" id="kpi-shipments-val">0 Sefer Planlandı</span>
                </div>
            </div>
        </div>

        <!-- CHARTS GRID -->
        <div class="charts-grid" id="charts-section">
            <!-- CHART 1: GÜNLÜK MALİYET -->
            <div class="card-chart">
                <div class="chart-header-row">
                    <div class="chart-header">Günlük Maliyet Dağılımı ve Trendi</div>
                </div>
                <div class="chart-container">
                    <canvas id="costChart"></canvas>
                </div>
            </div>
            
            <!-- CHART 2: MALİYET KIRILIMI -->
            <div class="card-chart">
                <div class="chart-header-row">
                    <div class="chart-header">Maliyet Kırılım Payı</div>
                </div>
                <div class="pie-container">
                    <canvas id="costPieChart"></canvas>
                </div>
            </div>
        </div>

        <div class="charts-row-full">
            <!-- CHART 3: GÜNLÜK TAHMİN DEMAND -->
            <div class="card-chart">
                <div class="chart-header-row">
                    <div class="chart-header">Günlük Toplam Talep Tahmini (Desi)</div>
                </div>
                <div class="chart-container">
                    <canvas id="demandChart"></canvas>
                </div>
            </div>

            <!-- CHART 4: SPOT ARAÇ TİPLERİ -->
            <div class="card-chart">
                <div class="chart-header-row">
                    <div class="chart-header">Planlanan Spot Araç Türü Dağılımı</div>
                </div>
                <div class="chart-container">
                    <canvas id="vehicleChart"></canvas>
                </div>
            </div>
        </div>

        <!-- MAP SECTION -->
        <div class="card-chart map-section" id="map-section">
            <div class="chart-header-row">
                <div class="chart-header">Lojistik Anahat Ağı Coğrafi Görünümü (Tüm Hatlar)</div>
            </div>
            <div id="map-container"></div>
        </div>

        <!-- TABLE SECTION -->
        <div class="table-section" id="table-section">
            <div class="chart-header-row">
                <div class="chart-header">Detaylı Sefer Planı Tablosu</div>
            </div>
            <div class="table-controls">
                <select class="filter-select" id="dateFilter">
                    <!-- Dates will be populated dynamically -->
                </select>
                <input type="text" class="search-input" id="searchFilter" placeholder="İl veya TM Ara (Çıkış/Varış)...">
            </div>
            <div class="table-wrapper">
                <table id="planTable">
                    <thead>
                        <tr>
                            <th>Tarih</th>
                            <th>Çıkış TM</th>
                            <th>Varış TM</th>
                            <th>Araç Türü</th>
                            <th>Araç Sayısı</th>
                            <th>Sözleşme Tipi</th>
                            <th>Mesafe (km)</th>
                            <th>Tahmin Talep (desi)</th>
                            <th>Yüklenen Desi</th>
                            <th>Planlanan Maliyet</th>
                        </tr>
                    </thead>
                    <tbody id="tableBody">
                        <!-- Table rows will be populated dynamically -->
                    </tbody>
                </table>
            </div>
        </div>
    </div>

    <!-- EMBEDDED DATA -->
    <script>
        const dashboardData = /*DASHBOARD_DATA_PLACEHOLDER*/;
    </script>

    <!-- DASHBOARD JS -->
    <script>
        document.addEventListener("DOMContentLoaded", function() {
            initDashboard();
        });

        function initDashboard() {
            const kpis = dashboardData.kpis;
            document.getElementById("kpi-total-val").innerText = kpis.total_cost.toLocaleString('tr-TR', {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " TL";
            document.getElementById("kpi-rental-val").innerText = kpis.rental_cost.toLocaleString('tr-TR', {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " TL";
            document.getElementById("kpi-spot-val").innerText = kpis.spot_cost.toLocaleString('tr-TR', {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " TL";
            document.getElementById("kpi-saving-val").innerText = kpis.net_saving.toLocaleString('tr-TR', {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " TL";
            document.getElementById("kpi-saving-pct").innerText = "%" + kpis.saving_percent.toFixed(1) + " Tasarruf";
            document.getElementById("kpi-shipments-val").innerText = kpis.total_vehicles.toLocaleString('tr-TR') + " Sefer Planlandı";
            document.getElementById("kpi-load-val").innerText = kpis.total_desi.toLocaleString('tr-TR', {maximumFractionDigits: 0}) + " Desi";

            // Configure Chart.js defaults
            Chart.defaults.color = '#94a3b8';
            Chart.defaults.font.family = "'Plus Jakarta Sans', sans-serif";
            Chart.defaults.font.size = 12;

            const dailyCosts = dashboardData.daily_costs;
            const dates = dailyCosts.map(d => d.tarih);
            const rentalCosts = dailyCosts.map(d => d.kiralik);
            const spotCosts = dailyCosts.map(d => d.spot);

            // Chart 1: Stacked Bar Chart
            const ctxCost = document.getElementById('costChart').getContext('2d');
            
            // Create Gradients
            const gradRental = ctxCost.createLinearGradient(0, 0, 0, 300);
            gradRental.addColorStop(0, '#0284c7');
            gradRental.addColorStop(1, 'rgba(2, 132, 199, 0.2)');

            const gradSpot = ctxCost.createLinearGradient(0, 0, 0, 300);
            gradSpot.addColorStop(0, '#ff6000');
            gradSpot.addColorStop(1, 'rgba(255, 96, 0, 0.2)');

            new Chart(ctxCost, {
                type: 'bar',
                data: {
                    labels: dates,
                    datasets: [
                        {
                            label: 'Kiralık Filo',
                            data: rentalCosts,
                            backgroundColor: gradRental,
                            borderColor: '#0284c7',
                            borderWidth: 1.5,
                            borderRadius: 6
                        },
                        {
                            label: 'Spot Araçlar',
                            data: spotCosts,
                            backgroundColor: gradSpot,
                            borderColor: '#ff6000',
                            borderWidth: 1.5,
                            borderRadius: 6
                        }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: { stacked: true, grid: { display: false } },
                        y: { 
                            stacked: true, 
                            grid: { color: 'rgba(255, 255, 255, 0.04)' },
                            ticks: {
                                callback: function(value) {
                                    return (value / 1e6).toFixed(1) + 'M TL';
                                }
                            }
                        }
                    },
                    plugins: {
                        legend: { position: 'top', labels: { boxWidth: 15, padding: 15 } },
                        tooltip: {
                            callbacks: {
                                label: function(context) {
                                    return context.dataset.label + ': ' + context.raw.toLocaleString('tr-TR') + ' TL';
                                }
                            }
                        }
                    }
                }
            });

            // Chart 2: Donut Chart
            const ctxPie = document.getElementById('costPieChart').getContext('2d');
            new Chart(ctxPie, {
                type: 'doughnut',
                data: {
                    labels: ['Kiralık Araçlar', 'Spot Araçlar'],
                    datasets: [{
                        data: [kpis.rental_cost, kpis.spot_cost],
                        backgroundColor: ['#60a5fa', '#ff6000'],
                        borderColor: '#0c0f1d',
                        borderWidth: 3,
                        hoverOffset: 6
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: { position: 'bottom', labels: { boxWidth: 12, padding: 20 } },
                        tooltip: {
                            callbacks: {
                                label: function(context) {
                                    const val = context.raw;
                                    const pct = ((val / kpis.total_cost) * 100).toFixed(1);
                                    return context.label + ': ' + val.toLocaleString('tr-TR') + ' TL (' + pct + '%)';
                                }
                            }
                        }
                    },
                    cutout: '72%'
                }
            });

            // Chart 3: Demand Line Chart
            const dailyForecast = dashboardData.daily_forecast;
            const fDates = dailyForecast.map(d => d.tarih);
            const fDesi = dailyForecast.map(d => d.desi);

            const ctxDemand = document.getElementById('demandChart').getContext('2d');
            const gradDemand = ctxDemand.createLinearGradient(0, 0, 0, 300);
            gradDemand.addColorStop(0, 'rgba(255, 96, 0, 0.15)');
            gradDemand.addColorStop(1, 'rgba(255, 96, 0, 0.00)');

            new Chart(ctxDemand, {
                type: 'line',
                data: {
                    labels: fDates,
                    datasets: [{
                        label: 'Toplam Hacim (Desi)',
                        data: fDesi,
                        borderColor: '#ff6000',
                        borderWidth: 3,
                        backgroundColor: gradDemand,
                        fill: true,
                        tension: 0.35,
                        pointBackgroundColor: '#ffffff',
                        pointBorderColor: '#ff6000',
                        pointBorderWidth: 2,
                        pointRadius: 4,
                        pointHoverRadius: 6
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: { grid: { display: false } },
                        y: { 
                            grid: { color: 'rgba(255, 255, 255, 0.04)' },
                            ticks: {
                                callback: function(value) {
                                    return (value / 1e6).toFixed(1) + 'M Desi';
                                }
                            }
                        }
                    },
                    plugins: { 
                        legend: { display: false },
                        tooltip: {
                            callbacks: {
                                label: function(context) {
                                    return 'Günlük Talep: ' + context.raw.toLocaleString('tr-TR') + ' Desi';
                                }
                            }
                        }
                    }
                }
            });

            // Chart 4: Spot Vehicles Bar Chart
            const vehicleDist = dashboardData.vehicle_dist;
            const vehTypes = vehicleDist.map(v => v.arac_turu);
            const vehCounts = vehicleDist.map(v => v.arac_sayisi);

            const ctxVehicle = document.getElementById('vehicleChart').getContext('2d');
            const gradVeh = ctxVehicle.createLinearGradient(0, 0, 0, 300);
            gradVeh.addColorStop(0, '#8b5cf6');
            gradVeh.addColorStop(1, 'rgba(139, 92, 246, 0.1)');

            new Chart(ctxVehicle, {
                type: 'bar',
                data: {
                    labels: vehTypes,
                    datasets: [{
                        data: vehCounts,
                        backgroundColor: gradVeh,
                        borderColor: '#8b5cf6',
                        borderWidth: 1.5,
                        borderRadius: 6
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        x: { grid: { display: false } },
                        y: { grid: { color: 'rgba(255, 255, 255, 0.04)' } }
                    },
                    plugins: { 
                        legend: { display: false },
                        tooltip: {
                            callbacks: {
                                label: function(context) {
                                    return 'Sefer Sayısı: ' + context.raw + ' Sefer';
                                }
                            }
                        }
                    }
                }
            });

            initMap();

            const dateFilter = document.getElementById("dateFilter");
            const datesList = Object.keys(dashboardData.plan_details).sort();
            
            datesList.forEach(date => {
                let opt = document.createElement("option");
                opt.value = date;
                opt.innerText = date;
                dateFilter.appendChild(opt);
            });

            dateFilter.addEventListener("change", populateTable);
            document.getElementById("searchFilter").addEventListener("input", populateTable);
            
            populateTable();
        }

        function initMap() {
            const map = L.map('map-container').setView([39.1, 35.2], 6);

            L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
                attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
                subdomains: 'abcd',
                maxZoom: 20
            }).addTo(map);

            const coordDict = {};
            
            dashboardData.coordinates.forEach(center => {
                coordDict[center.name] = [center.lat, center.lon];
                
                L.circleMarker([center.lat, center.lon], {
                    radius: 7,
                    fillColor: "#ff6000",
                    color: "#ffffff",
                    weight: 1.5,
                    opacity: 0.9,
                    fillOpacity: 0.8
                }).addTo(map)
                .bindPopup(`<div style="color:#000; font-family:'Plus Jakarta Sans',sans-serif; font-size:13px; font-weight:600;">${center.name} Transfer Merkezi</div><div style="color:#555; font-size:11px;">Enlem: ${center.lat}, Boylam: ${center.lon}</div>`);
            });

            const activeConnections = new Set();
            Object.values(dashboardData.plan_details).forEach(dayList => {
                dayList.forEach(item => {
                    const key = [item.cikis, item.varis].sort().join("-");
                    if (!activeConnections.has(key)) {
                        activeConnections.add(key);
                        const start = coordDict[item.cikis];
                        const end = coordDict[item.varis];
                        
                        if (start && end) {
                            L.polyline([start, end], {
                                color: "#ff6000",
                                weight: 1.5,
                                opacity: 0.25
                            }).addTo(map);
                        }
                    }
                });
            });
        }

        function populateTable() {
            const selectedDate = document.getElementById("dateFilter").value;
            const searchVal = document.getElementById("searchFilter").value.toLowerCase();
            const tableBody = document.getElementById("tableBody");
            
            tableBody.innerHTML = "";
            
            const rows = dashboardData.plan_details[selectedDate] || [];
            
            rows.forEach(r => {
                if (r.cikis.toLowerCase().includes(searchVal) || r.varis.toLowerCase().includes(searchVal)) {
                    const tr = document.createElement("tr");
                    const badgeClass = r.arac_tipi === "Kiralık" ? "badge-kiralik" : "badge-spot";
                    
                    tr.innerHTML = `
                        <td>${selectedDate}</td>
                        <td><strong style="color: #ffffff;">${r.cikis}</strong></td>
                        <td><strong style="color: #ffffff;">${r.varis}</strong></td>
                        <td>${r.arac_turu}</td>
                        <td style="text-align: center;"><strong style="color: #ffffff;">${r.arac_sayisi}</strong></td>
                        <td><span class="badge ${badgeClass}">${r.arac_tipi}</span></td>
                        <td>${r.mesafe.toFixed(1)} km</td>
                        <td>${r.talep.toLocaleString('tr-TR')}</td>
                        <td>${r.yuklenen.toLocaleString('tr-TR')}</td>
                        <td><strong style="color: #ff6000;">${r.maliyet.toLocaleString('tr-TR', {minimumFractionDigits: 2, maximumFractionDigits: 2})} TL</strong></td>
                    `;
                    tableBody.appendChild(tr);
                }
            });
        }
    </script>
</body>
</html>
"""

# Replace placeholder with raw JSON data
json_data_str = json.dumps(dashboard_data, ensure_ascii=False, indent=2)
final_html_content = html_template.replace("/*DASHBOARD_DATA_PLACEHOLDER*/", json_data_str)

html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(final_html_content)

print(f"✓ Standalone HTML dashboard generated: {html_path}")
print(f"✓ Tüm adımlar başarıyla tamamlandı! Toplam Maliyet: {toplam:,.2f} TL")

