# Hepsiburada Yapay Zeka Destekli Lojistik Anahat Optimizasyonu Yarışması

- **Sitemize Bu Link Üzerinden Ulaşabilirsiniz :** https://4visionteknofest.netlify.app/

## Toplam Maliyet Sonucu

- **Nihai Optimize Maliyet**: **10,466,267.10 TL** (11–17 Mayıs 2026 haftası)
- **Referans Baseline Maliyeti**: **13,309,944.30 TL**
- **Net Tasarruf**: **2,843,677.20 TL (%21.4)**

> [!NOTE]
> **Referans Baseline Tanımı**: Referans maliyet, tahmin edilen taleplere kiralık araç
> kapasitesi düşüldükten sonra kalan hacmin **Greedy (Büyükten Küçüğe Sıralı)** yöntemiyle
> spot araçlara atanması ile hesaplanmıştır. Geliştirilen kesin Branch-and-Bound algoritması
> bu referansa göre **%21.4** net maliyet tasarrufu sağlamıştır.
>
> **Aynı koridorda Kiralık + Spot araç görünmesi normaldir**: Kiralık araçlar sabitlenmiş
> filodur ve kapasiteyi kısmen karşılar; kalan talep (kiralık kapasite aşımı) zorunlu olarak
> spot araçlarla tamamlanır. Örn. 53.536 desi talepte 1 Kiralık Tır (22.400) yetmez;
> kalan ~31.136 desi için en ucuz Spot kombinasyonu (Tır + Kamyon) atanır.

---

## Proje Yapısı

```
├── data/                          # Kaynak veri ve ara pickle dosyaları
│   ├── Araç_Kapasite_Maliyet.xlsx
│   ├── Desi_talep (1).xlsx
│   ├── Kiralık_Araçlar.xlsx
│   └── Koordinatlar v2.xlsx
├── outputs/                       # Çıktı Excel dosyaları
│   ├── tahmin_11_17_mayis.xlsx    # 11-17 Mayıs tahmin edilen talepler
│   └── arac_planlama_11_17_mayis.xlsx  # Optimum araç planlaması ve maliyetler
├── 1_veri_hazirlik.py             # Veri temizleme, mesafe hesabı ve hazırlık
├── 2_tahmin_modeli.py             # Talep tahmin modeli (XGBoost; MLP karşılaştırmalı)
├── 3_optimizasyon.py              # Spot araç optimizasyonu (Branch-and-Bound)
├── index.html                     # Bağımsız interaktif dashboard (tarayıcıda çift tıkla aç)
└── requirements.txt               # Bağımlı Python kütüphaneleri
```

---

## Kullanılan Yöntemler ve Mühendislik Kararları

### 1. Talep Tahmini — XGBoost (MLP Karşılaştırmalı)

- **Eğitilen Modeller**: Zaman serisi ve yapısal özellikleri öğrenmek amacıyla
  **XGBoost Regressor** ve **MLP Neural Network (Çok Katmanlı Algılayıcı)**
  modelleri ayrı ayrı eğitilmiş ve karşılaştırılmıştır.

- **Validasyon Stratejisi**: Son 14 gün (27 Nisan – 10 Mayıs 2026) hold-out
  validasyon seti olarak ayrılmıştır.

- **Model Seçimi**:
  - Validasyon seti üzerinde 0'dan 1'e kadar 101 farklı karışım ağırlığı taranmıştır.
  - Optimal ağırlık araması sonucu **%100 XGBoost** seçilmiştir; MLP ağırlığı %0'dır.
  - Bu dürüstçe şöyle yorumlanmalıdır: MLP, bu veri seti ve özellik setinde
    XGBoost'a anlamlı bir doğruluk katkısı sağlamamıştır.
  - Nihai model saf XGBoost'tur; MLP kodu ve ağırlık araması şeffaflık
    amacıyla kodda korunmuştur.

- **Performans Karşılaştırması** _(yalnızca gerçek talep > 0 olan koridor-günler)_:

  | Model                                      | MAE (desi) | MAPE\*      |
  | ------------------------------------------ | ---------- | ----------- |
  | Naive Baseline (son 4 aynı-gün ortalaması) | 4,564      | ~791%       |
  | XGBoost (seçilen model)                    | **4,097**  | **640.65%** |

  > \* MAPE, yalnızca gerçek talep > 0 olan koridor-günler üzerinden hesaplanmıştır.
  > Sporadik sıfır talep gözlemlerinde MAPE birer bolan hatadan dolayı şişmektedir;
  > operasyonel planlamayı doğrudan etkileyen esas metrik **MAE**'dir.
  > XGBoost, baseline'a kıyasla **%10.3 MAE iyileşmesi** sağlamaktadır (4.564 → 4.097 desi).

### 2. Spot Araç Optimizasyonu — Branch-and-Bound (Kesin Çözücü)

- **Ayrıştırılabilirlik (Separability)**:
  - Yarışma kurallarına göre bu fazda konsolidasyon (yük birleştirme) kapsam dışındadır.
  - Bu durum, her koridor × gün çiftinin kendi içinde bağımsız olarak çözülebileceğini gösterir.
  - Yaklaşık sonuç veren ve global optimum garantisi sunmayan Genetik Algoritma (GA)
    veya ALNS gibi sezgisel yöntemler bu problem yapısında gereksizdir.
  - Her bağımsız alt-problem için **kesin Branch-and-Bound (DFS) çözücüsü**
    uygulanmış ve **kanıtlanmış global optimum** elde edilmiştir.

---

## Kurulum ve Çalıştırma

### 1. Kütüphaneleri Yükleme

```bash
pip install -r requirements.txt
```

### 2. Pipeline'ı Çalıştırma

```bash
# Veriyi oku ve temizle
python 1_veri_hazirlik.py

# Modeli eğit ve 11-17 Mayıs taleplerini tahmin et
python 2_tahmin_modeli.py

# Tahminlere göre en düşük maliyetli araç atamasını yap ve dashboard üret
python 3_optimizasyon.py
```

### 3. Dashboard'u Görüntüleme

`index.html` dosyasına çift tıklayarak tarayıcıda açın.
Python kurulumu veya sunucu gerekmez — tüm veriler HTML içine gömülüdür.

---

## Teslim Kalemleri

| Dosya                                    | İçerik                                                                             |
| ---------------------------------------- | ---------------------------------------------------------------------------------- |
| `outputs/tahmin_11_17_mayis.xlsx`        | 11-17 Mayıs haftası günlük koridor bazlı desi tahminleri                           |
| `outputs/arac_planlama_11_17_mayis.xlsx` | Hangi gün, hangi hatta, hangi tip araçtan kaç adet atandığı ve maliyet kırılımları |
| `TOPLAM_MALIYET.txt`                     | Kodlar tarafından otomatik güncellenen nihai toplam maliyet                        |
| `index.html`                             | Tüm sonuçları görselleştiren interaktif standalone dashboard                       |
