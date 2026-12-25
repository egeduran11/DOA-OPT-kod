# DOA-OPT: Belirsiz Bütçeler Altında Depozito İade Altyapısının Aşamalı Matematiksel Optimizasyonu

TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri Yarışması (2026-2027) kapsamında hazırlanan araştırmanın model, deney, doğrulama ve test kodları.

Bu depo, raporda ve ek belgelerde sunulan sonuçları üreten kod sürümünü içerir. Ek belgelerdeki Ek 16'da her dosyanın görevi açıklanmıştır.

## İçerik

| Klasör | İçerik |
|---|---|
| `src/doa_opt/v2/` | Antalya veri hattı ve model çekirdeği: nüfus ızgaraları, aday noktalar, yürüme ağı, davranış modelleri, optimizasyon ve değerlendirme |
| `src/doa_opt/v21/` | Kapasite kısıtlı dağıtım ve yardımcı modüller |
| `scripts/collab/` | Keşif deneyleri (E01–E05) ve doğrulama aşaması (F01–F05) betikleri |
| `tests_final/` | Son model ve algoritmaların doğruluk testleri |
| `sonuclar/dogrulama/` | Doğrulama deneyinin ham sonuç dosyaları, ilçe göstergeleri, parametre envanteri ve hipotez tanımları |
| `sonuclar/kesif_loglari/` | E01–E05 keşif deneylerinin çalıştırma logları |

## Çalıştırma

Python 3.13 ile çalıştırılmıştır. Paket sürümleri `requirements-v2.lock` ve `requirements-cloud-f01.lock` dosyalarında kayıtlıdır.

```
pip install -r requirements-v2.lock
PYTHONPATH=src:scripts/collab python3 -m pytest -q tests_final
```

OpenStreetMap Türkiye kesiti ve WorldPop rasterleri boyutları nedeniyle depoya eklenmemiştir. Veri hattı bu dosyaları kaynaklarından yeniden indirir:

```
PYTHONPATH=src python3 -m doa_opt.v2.ingest all
```

## Önemli not

Davranış, maliyet ve kapasite parametrelerinin bir kısmı varsayımsaldır. Antalya'ya ilişkin bütün sonuçlar bu varsayımsal parametreler altındaki simülasyon sonuçlarıdır ve gerçek depozito iade ağı için doğrulanmış bir öneri değildir.

## Veri kaynakları ve lisanslar

- Nüfus: WorldPop R2025A, CC BY 4.0, DOI 10.5258/SOTON/WP00839
- Yol ağı, ilgi noktaları ve sınırlar: © OpenStreetMap katkıda bulunanlar, ODbL 1.0
- Konaklama istatistikleri: T.C. Kültür ve Turizm Bakanlığı
