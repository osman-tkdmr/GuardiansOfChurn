# Churn Tahmin Modeli — İş Değeri Analiz Raporu
**İncelenen Dosya:** `My_solution_after_camp/6-model.ipynb` (destekleyici bağlam: `3-analysis.ipynb`, `CLAUDE.md`)
**Proje:** GuardiansOfChurn — Telekom Müşteri Kaybı (Churn) Tahmini
**Segmentler:** Broadband (3.33M müşteri) · Prepaid (3.34M müşteri) · Postpaid (3.33M müşteri) — toplam 10M kayıt

---

## 1. Yönetici Özeti

Şirket, 10 milyon müşterilik veri tabanında churn riskini zaten bir üretim modeliyle (PySpark RandomForest, `SOLUTION.md` referans baseline) tahmin ediyor; ancak bu baseline'ın segmentler arası tutarsız ve iyileştirmeye açık bir performansı var (Broadband'de AUC 0.63 gibi neredeyse rastgeleye yakın bir seviyede). Bu proje, **"Hangi müşteri ne zaman ayrılacak?" sorusuna daha isabetli ve iş ekiplerinin doğrudan kullanabileceği bir öncelik listesiyle cevap veren, segment-özel bir tahmin sistemi kurmayı** hedeflemiştir. Çözüm tek cümleyle: *üç müşteri segmenti (broadband/prepaid/postpaid) için ayrı ayrı eğitilmiş, 4 modelli (LightGBM+XGBoost+CatBoost+PyTorch MLP) bir ensemble ile, pazarlama/saha ekiplerinin "en riskli %5-%10'u hedefle" kararını verebileceği bir risk skoru ve lift/precision tablosu üretmek.*

---

## 2. Teknik Araçlar ve Uygulanabilirlik

**Kritik bileşenler:**

| Katman | Araç | Amaç |
|---|---|---|
| Veri hazırlama | DuckDB, pandas | 10M satırlık JSONL → CSV, segment bazlı ayrıştırma |
| Eksik veri | scikit-learn (KNN Imputer) | Sadece train setine fit edilerek veri sızıntısı önlenmiş |
| Modelleme | LightGBM, XGBoost, CatBoost, PyTorch (MLP) | 4 farklı algoritma ailesi, segment başına ayrı eğitim |
| Optimizasyon | Optuna (HPO + ensemble ağırlıkları) | Hiperparametre araması + ROC-AUC'yi maksimize eden blend ağırlıkları |
| Doğrulama | 5-Katlı Stratified CV, ayrık test seti | Aşırı öğrenmeye (overfitting) karşı sağlam metodoloji |
| Yorumlanabilirlik | SHAP | GBM modelleri için "kara kutu" eleştirisine karşı açıklama katmanı |

**Ölçeklenebilirlik notu:** Pipeline, GPU'lu bir ortamda (`cuda` — RTX 3050 Ti) ve segment başına ~2.8M satırlık train setiyle çalışacak şekilde tasarlanmış; Optuna çalışmaları SQLite'a kaydedilerek kesintiye dayanıklı hale getirilmiş. Bu, mevcut IT altyapısına **doğrudan entegre edilebilir** bir mimari — ancak üretime alınmadan önce şu noktalar netleştirilmeli: (a) modelin ne sıklıkla yeniden eğitileceği (batch/aylık mı, gerçek zamanlı mı), (b) skorların CRM/pazarlama otomasyon sistemine (kampanya motoru) nasıl aktarılacağı, (c) 4 modelli ensemble'ın üretimdeki bakım/servis maliyetinin tek model alternatifine karşı gerekçelendirilmesi (bkz. Bölüm 5).

---

## 3. Çıktıların İş Dilinde Yorumlanması ("So What?" Analizi)

### 3.1. ROC-AUC — Baseline'a Karşı Segment Sonuçları

| Segment | Churn Oranı | Baseline AUC | En İyi Tekil Model | Ensemble AUC | Yorum |
|---|---|---|---|---|---|
| **Broadband** | %0.29 (çok nadir) | 0.6284 | LightGBM/CatBoost: 0.6338 (+0.0054) | 0.6321 (+0.0037) | Model, rastgele tahminden (0.50) yalnızca sınırlı ölçüde iyi. **Bu segmentte churn'ü yakalamak yapısal olarak zor** — muhtemelen elde mevcut sinyal (özellik seti) yetersiz. |
| **Prepaid** | %1.87 | 0.7099 | CatBoost: 0.7125 (+0.0026) | 0.7120 (+0.0021) | Orta düzey ayrım gücü — kampanya hedeflemesi için kullanılabilir. |
| **Postpaid** | %1.85 | 0.7792 | XGBoost: 0.7829 (+0.0037) | 0.7829 (+0.0037) | En güçlü segment. Modelin ayrım gücü retention ekiplerinin güvenle aksiyon alabileceği seviyede. |

**İş anlamı:** AUC'deki +0.002 ile +0.005 arasındaki artışlar küçük görünse de, **10 milyonluk müşteri tabanında sıralama kalitesindeki her küçük iyileşme, kampanya bütçesinin binlerce doğru müşteriye daha isabetli yönlendirilmesi** anlamına gelir — asıl parasal etki AUC'de değil, aşağıdaki lift tablosundadır.

### 3.2. Lift / Precision@k Tabloları — Asıl İş Değeri Burada

Bu, raporun en kritik çıktısıdır çünkü retention kampanyasının **bütçe/hedef kitle** kararını doğrudan besler:

| Segment | Hedeflenen Kitle | Lift (rastgeleye göre) | Yakalanan Churn (recall) |
|---|---|---|---|
| Broadband | En riskli %5 | **2.1x** | %10.5 |
| Prepaid | En riskli %5 | **2.8x** | %14.2 |
| Postpaid | En riskli %5 | **3.9x** | %19.6 |
| Postpaid | En riskli %20 | **2.8x** | %56.7 |

**"So What?":** Postpaid segmentinde, tüm müşteri kitlesinin sadece **%5'ine** retention teklifi (indirim, arama, kampanya) göndererek, gerçekleşecek churn'lerin **%19.6'sını** önceden yakalayabilirsiniz — rastgele seçimle aynı sonucu almak için kitlenin **%20'sine** ulaşmanız gerekirdi. Bu, **retention kampanya bütçesinin ~4 kata kadar daha verimli kullanılması** anlamına gelir: aynı bütçeyle 4 kat daha fazla gerçek risk altındaki müşteriye ulaşılır, ya da aynı sonucu %75-80 daha az müşteriyi arayarak elde edersiniz.

### 3.3. PR-AUC (Average Precision) — Neden Düşük ve Neden Endişe Değil

PR-AUC değerleri (0.0048 – 0.0561) ilk bakışta çok düşük görünüyor, ancak bu **churn'ün nadir bir olay olmasının doğal sonucudur** (baz oran %0.3-%1.9). Doğru okuma mutlak değer değil, **baz orana göre kaç kat iyileşme** sağlandığıdır — postpaid'de PR-AUC (0.056), baz oranın (0.0185) **~3 katı**, bu da modelin rastgele tahminden anlamlı ölçüde daha isabetli olduğunu gösterir. Yönetime bu metrik sunulurken mutlaka lift tablosuyla birlikte anlatılmalı; PR-AUC tek başına yanlış izlenim (modelin "kötü" olduğu) verebilir.

### 3.4. SHAP Grafikleri — "Kara Kutu" Riskine Karşı Şeffaflık

SHAP özet grafikleri, hangi müşteri davranışlarının (örn. `customer_support_calls`, `satisfaction_score`, `overdue_payments` gibi feature engineering'de türetilmiş risk skorları) churn tahminini en çok etkilediğini gösteriyor. **İş anlamı:** Bu, yalnızca "kim ayrılacak" değil, **"neden ayrılacak"** sorusuna kısmi bir cevap sağlar — pazarlama ekibi sadece kimi arayacağını değil, hangi itirazı (fatura, şikayet, memnuniyet) öne çıkararak arayacağını da bu çıktıdan çıkarabilir. Not: SHAP sadece 3 GBM bileşeni için hesaplanmış; ensemble'ın kendisi ve MLP için doğrudan açıklama yok — yönetime sunumda bu sınır belirtilmeli.

### 3.5. Ensemble vs. Tek Model — Notebook'un Kendi Kritik Bulgusu

Notebook'un son bölümü dürüst bir öz-eleştiri içeriyor: **3 segmentin 3'ünde de, tek başına en iyi ayarlanmış model (LightGBM/XGBoost/CatBoost), 4 modelli ensemble'dan daha yüksek AUC kazancı sağlıyor.** Bu, iş açısından önemli bir sinyal: 4 kat eğitim/HPO/bakım maliyetine katlanan ensemble, ham doğruluk açısından karşılığını tam vermiyor; asıl faydası "yanlış model seçme riskini dağıtmak" gibi daha yumuşak bir garanti. **Üretime geçişte bu, maliyet-fayda kararı olarak yönetime taşınmalı.**

---

## 4. Projenin İş Değeri Önermesi

> **Not:** Notebook içinde ARPU (müşteri başına ortalama gelir), retention teklifi maliyeti veya çağrı merkezi işçilik maliyeti gibi finansal veriler bulunmuyor. Aşağıdaki rakamlar, gerçek finans verileriyle doldurulması gereken bir **çerçeve/formül** olarak sunulmuştur — kesin TL rakamı için Finans/CRM ekibinden ARPU ve kampanya maliyeti alınmalıdır.

- **Maliyet Azaltma:**
  Postpaid segmentinde en riskli %10'u hedefleyerek churn'lerin %32'sini yakalamak mümkün. Örnek: 3.3M postpaid müşterinin %1.85'i (~62.000 kişi) yıllık churn ediyorsa, bu modelle en riskli %10'a (330.000 kişi) odaklanılarak bunların ~%32'si (~19.800 müşteri) proaktif olarak elde tutulabilir hale gelir. Ortalama müşteri yaşam boyu değeri (LTV) × kurtarılan müşteri sayısı = **doğrudan gelir koruması**. Ayrıca "herkese kampanya" yerine "en riskli %5-10'a kampanya" stratejisi, kampanya/indirim maliyetini **%80-95 oranında daraltılmış bir kitleye** yoğunlaştırır.

- **Zaman Kazancı:**
  Şu anda muhtemelen geniş/kural-bazlı risk listeleriyle çalışan saha/CRM ekibi, precision@k tablosu sayesinde net, önceliklendirilmiş bir arama listesi alır. Örnek: Postpaid'de %5'lik hedefte precision %7.3 — yani aranan her ~14 müşteriden 1'i gerçekten churn edecek. Bu, "kimi arayayım" analiz/triyaj sürecini **saatler mertebesinden, otomatik üretilen bir liste indirmeye (dakikalar)** indirger.

- **Risk Yönetimi / Strateji:**
  Bu model doğrudan üç stratejik kararı besler: **(1)** retention kampanya bütçesinin segmentler arası dağılımı (postpaid/prepaid'de yüksek güvenle hedefleme yapılabilirken, broadband'de model zayıf — burada farklı bir strateji, örn. fiyat/hizmet kalitesi araştırması gerekebilir), **(2)** SHAP çıktılarına dayalı **proaktif müşteri deneyimi iyileştirmeleri** (örn. çağrı merkezi şikayet sayısı yüksek olan müşterilere önceliklendirilmiş destek), **(3)** segment bazlı fiyatlandırma/paket tekliflerinin risk skoruna göre kişiselleştirilmesi.

---

## 5. Sonuç ve Aksiyon Önerileri

Bu notebook, metodolojik olarak sağlam bir **PoC / geliştirilmiş model prototipi** aşamasındadır (doğru train/test ayrımı, sızıntısız CV, resumable HPO — bunlar üretim kalitesinde mühendislik pratikleri). Ancak üretime alınmadan önce şu 3 kritik nokta çözülmeli:

1. **Ensemble karmaşıklığını sorgulayın:** Notebook'un kendi bulgusuna göre tek iyi ayarlanmış model, 4'lü ensemble'a yakın/daha iyi sonuç veriyor. Üretime geçmeden önce, özellikle broadband segmentinde, tek model + basit izleme ile 4 model + Optuna HPO'nun getirdiği ek altyapı/bakım maliyetini karşılaştıran bir maliyet-fayda analizi yapılmalı.

2. **Broadband segmentini ayrı ele alın:** AUC ~0.63 ile bu segment, prepaid/postpaid'e kıyasla çok daha zayıf bir sinyal taşıyor. Üretime "aynı güvenle" sunmadan önce, ya yeni özellik kaynakları (örn. ağ kalitesi, kullanım paterni verisi) araştırılmalı ya da bu segment için beklenti yönetimi (daha düşük hedefleme hassasiyeti) yapılmalı.

3. **Finansal varsayımları netleştirip A/B test tasarımı kurun:** Bölüm 4'teki tahminler formül düzeyinde kaldı çünkü gerçek ARPU/kampanya maliyeti veride yok. Üretim öncesi: (a) Finans'tan gerçek LTV/ARPU rakamları alınmalı, (b) modelin önerdiği hedef kitleyle gerçek bir retention kampanyası **kontrol grubuyla A/B test edilerek**, lift tablosundaki teorik kazanımların gerçek dünyada doğrulanması sağlanmalı — bu, yönetime "modelin ürettiği sayı gerçek geliri ne kadar etkiledi" sorusuna somut cevap verecek tek yöntemdir.
