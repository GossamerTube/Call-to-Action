# Call-to-Action proje durumu

**16 Aralık 2026 · Üniversite bilgisayarı**

**Phase 1–7 tamamlandı.** 101 birim testi geçti. Sentetik verilerle eğitilen CNN ve klasik OpenCV yöntemi Isaac Sim 5.1 RGB-D kayıtlarıyla sınandı. Phase 8 için kullanıcı talimatı bekleniyor.

## Aktarım ve dosyalar

Proje `C:\temp\Call-to-Action\Call-to-Action-main` klasöründe. README.md dosyasının Windows `Zone.Identifier` kaydı kaynak olarak `Call-to-Action-main.zip` arşivini gösteriyor. `.gitignore` mevcut. `.git` yok ve `git rev-parse --show-toplevel` bu klasörün bir Git deposunda olmadığını bildirdi. Bu kopyadan commit geçmişi görülemiyor.

İlk aktarımda 17 Python dosyasının tamamı Python 3.12.0 ile sözdizimi denetiminden geçti. README.md, Phase 3–7 kullanımını ve test komutlarını içeriyor. Kalıcı çalışma kuralları [AGENTS.md](AGENTS.md) içinde.

| Aşama | Mevcut uygulama ve kanıt |
| --- | --- |
| 1 · Project Foundation | `src/ball.py` içinde kullanıcının `Ball(color, radius, mass, x, y)` sınıfı var. |
| 2 · Dynamic Object Management | `main.py` girdilerden nesne oluşturup `perceived_balls` listesine ekliyor. `test/manual_ball_demo.py` mevcut. Phase 1 ve 2 için ayrı birim test dosyası bulunmadı. |
| 3 · Camera Integration | `src/camera.py` kamera açma, kare okuma, önizleme ve kaynakları serbest bırakmayı içeriyor. |
| 4 · Multi-Object Detection | `src/ball_detection.py` ve `src/ball_detection_demo.py` mevcut. HSV maskeleri, kontur alanı ve dairesellik ile kırmızı, yeşil, mavi ve aynı renkte birden çok top algılanabiliyor. Her karede yeni bir nesne listesi oluşturuluyor. |
| 5 · Decision Making | `src/decision_making.py`, `src/decision_making_demo.py`, `test/manual_decision_demo.py` ve `test/test_decision_making.py` aktarıldı. Beklenen dört dosya da mevcut. Renk ve isteğe bağlı `smallest` veya `largest` kuralıyla seçim yapılıyor. En iyi adayla başka bir eşleşmenin yarıçap farkı varsayılan olarak 1 piksel veya daha azsa hedef seçilmiyor. |

Her iki Python paketinde de `__init__.py` mevcut. `test/test_camera_1.py`, `test/test_camera_2.py` ve `test/test_camera_3.py` eğitim örnekleri çalıştırılmadı. `images/` altında beş JPG var. Bunlar OpenCV alıştırmalarına ait.

## Doğrulama geçmişi

**Önceki bilgisayar** — Kullanıcının aktardığı sonuçlara göre Phase 3'te 14 ve Phase 4'te 21 test geçti. Laptop kamerasından görüntü alındı. Canlı algılama ön testinde kararlılık düşüktü. Gerçek toplarla kapsamlı test yapılmadı. Phase 5 geliştirmesi tamamlandı, önceki test sayısı ve sonucu bildirilmedi.

**Üniversite bilgisayarındaki ilk kontrol** — Sistem Python 3.12.0 ve 3.13.7 ortamlarında OpenCV ve NumPy bulunmadığından test modülleri yüklenemedi. Karar sınıfının görüntü işlemeye ihtiyaç duymayan 21 testi ayrı çalıştırıldığında geçti. Kamerasız demo altı örneği tamamladı. Bu kısmi sonuçlar aşağıdaki tam çalıştırmaya eklenmedi.

### 16 Aralık 2026 · Sanal ortamda tam doğrulama

Proje kökünde `py -3.12 -B -m venv .venv` ile Python 3.12.0 ortamı oluşturuldu. `include-system-site-packages = false` doğrulandı. `.gitignore` içinde `.venv/` zaten vardı. Yalnızca bu ortama `opencv-python` 5.1.0.95 ve `numpy` 2.5.5 kuruldu. İki kütüphanenin de `.venv\Lib\site-packages` içinden yüklendiği doğrulandı. `pip check` bağımlılık hatası bildirmedi.

Testler proje kökünde önce OpenCV ve NumPy kurulduğunda, ardından PyTorch ve torchvision kurulumundan sonra ayrı komutlarla çalıştırıldı. Her iki çalıştırmada da sonuçlar aynıydı. Aşağıdaki tablo son çalıştırmayı gösteriyor. Sanal ortamı etkinleştirmeden tekrarlamak için aynı yorumlayıcıyı kullan.

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v test.test_camera_integration
.\.venv\Scripts\python.exe -B -m unittest -v test.test_ball_detection
.\.venv\Scripts\python.exe -B -m unittest -v test.test_decision_making
```

| Aşama | Çalıştırılan | Geçen | Hata veya başarısızlık | Atlanan |
| --- | ---: | ---: | ---: | ---: |
| 3 · Kamera | 14 | 14 | 0 | 0 |
| 4 · Algılama | 21 | 21 | 0 | 0 |
| 5 · Karar | 26 | 26 | 0 | 0 |
| **Toplam** | **61** | **61** | **0** | **0** |

Üç komut da `OK` ve çıkış kodu 0 ile tamamlandı. Testler yapay görüntüler ve taklit edilen kamera ve pencere çağrıları kullanıyor. Gerçek kamera, robot ve Isaac Sim çalıştırılmadı.

## Yerel ortam ve Isaac Sim

- C sürücüsünde ilk ortam kurulumundan önce 469,08 GB, OpenCV ve NumPy kurulduktan sonra 468,86 GB boş alan ölçüldü. PyTorch kurulumu öncesinde sanal ortam yaklaşık 203 MB yer kaplıyordu. GB ve MB ondalık birimlerdir.
- `python` komutu sistemde 3.12.0, `py` başlatıcısı varsayılan olarak 3.13.7 kullanıyor. Projenin yorumlayıcısı `.venv\Scripts\python.exe`.
- NVIDIA RTX A4500, 20.470 MiB bellek, hesaplama yeteneği 8.6 ve sürücü 596.86 doğrulandı. Sürücü CUDA 13.2 desteği bildiriyor. İlk kontrolde `cuInit` başarılı oldu ve `cuDeviceGetCount` bir cihaz döndürdü. `nvcc` PATH üzerinde bulunamadı.
- İki Isaac Sim kurulumu için sürüm bilgileri `VERSION` ve `apps\isaacsim.exp.full.kit` dosyalarından okundu. Her ikisinde de `isaac-sim.bat` mevcut. İlk incelemede kurulumlar değiştirilmedi ve açılış testi yapılmadı. Phase 7 çalıştırması aşağıda kayıtlıdır.

| Isaac Sim | Kurulum konumu | Derleme |
| --- | --- | --- |
| 5.1.0 | `C:\isaac-sim` | `5.1.0-rc.19+release.26219.9c81211b.gl` |
| 4.5.0 | `C:\isaacsim` | `4.5.0-rc.36+release.19112.f59b3005.gl` |

## GPU destekli PyTorch kurulumu ve doğrulama · 16 Aralık 2026

Kullanıcı onayıyla [resmî CUDA 13.0 paket dizininden](https://download.pytorch.org/whl/cu130/) kurulum yapıldı. Python 3.12.0 ile kullanılan sürümler `torch 2.14.1+cu130` ve `torchvision 0.29.1+cu130`. İki modülün de proje içindeki `.venv\Lib\site-packages` konumundan yüklendiği ve sistem Python 3.12 ortamında bulunmadığı doğrulandı.

```powershell
.\.venv\Scripts\python.exe -I -B -m pip --isolated --disable-pip-version-check --require-virtualenv install --no-cache-dir --only-binary=:all: --progress-bar off --timeout 120 torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -I -B -m pip --isolated --disable-pip-version-check check
```

- `torch.cuda.is_available()` sonucu `True`. PyTorch, CUDA 13.0 ile bir NVIDIA RTX A4500 gördü. Aygıt `cuda:0`, hesaplama yeteneği 8.6.
- GPU üzerinde `[[1, 2], [3, 4]]` ve `[[5, 6], [7, 8]]` tensörlerinin matris çarpımı `[[19, 22], [43, 50]]` sonucunu verdi. CUDA işlemi tamamlandıktan sonra sonuç tensörünün GPU üzerinde olduğu ve değerlerin beklenen sonuçla eşleştiği doğrulandı.
- Ek kontrolde `torchvision.ops.nms` üç kutudan beklenen `[0, 2]` indekslerini `cuda:0` üzerinde döndürdü. Bu iki GPU kontrolü birim testlerinin sayısına dahil edilmedi.
- `pip check` bağımlılık hatası bildirmedi ve çıkış kodu 0 oldu.
- Kurulum sonrası sanal ortam dosyaları 3,42 GB, ilk ortama göre artış 3,21 GB. C sürücüsünde 465,30 GB boş alan ölçüldü.

## Phase 6 — Deep Learning & PyTorch · 16 Aralık 2026

**COMPLETED** · Sentetik veri üzerinde eğitim, yeniden yükleme, çıkarım, karar entegrasyonu ve karşılaştırma tamamlandı. Gerçek kamera performansı henüz bilinmiyor. Bu doğrulama Phase 7 öncesinde yapıldı.

### Deney kaydı

- `src/synthetic_dataset.py` 96 × 96 piksellik sahneleri bellekte üretir. Sınıf sırası arka plan, kırmızı, yeşil, mavi. Geometriden çizilen hedefler ve ayrı rassal diziler kullanıldı. 640 eğitim, 128 doğrulama ve 200 test görüntüsünün SHA-256 değerleri birbirinden farklıydı. Eski eğitim resimleri kullanılmadı.
- `src/ball_model.py` içindeki `ball_cnn_v1` 22.100 parametreli, iki havuzlama katmanlı ve tam çözünürlükte ayrıntı bağlantılı bir CNN'dir. `src/train_ball_model.py` eğitimde Adam (0,003) ve sınıf ağırlıkları 1, 4, 4, 4 olan çapraz entropi kullandı.
- Eğitim `cuda:0` üzerinde NVIDIA RTX A4500 ile 3,693 saniye sürdü. Süre veri üretimi ve model hazırlığını kapsar, Python başlangıcını kapsamaz. PyTorch'un ayırdığı en yüksek tensör belleği 220.775.424 bayttı. İlk epoch'ta eğitim/doğrulama kaybı 0,915115 / 0,600242 ve doğru sınıflanan top piksel oranı %0 idi. Seçilen 12. epoch'ta kayıplar 0,023924 / 0,022021, doğrulamada doğru sınıflanan top piksel oranı %97,87 oldu.
- Yerel `models/ball_cnn.pt` 93.393 bayt. SHA-256 değeri `4BA7A25E317EC508CE8D085956EC5F02346486A389157031418C25F8AB111E3A`. Sınıflar ve ağırlıklar yeniden yüklenerek GPU üzerinde sınandı. [Eğitim kaydı](models/ball_cnn.json) tüm epoch sonuçlarını içerir.
- `src/ai_ball_detection.py` öğrendiği piksel maskesinden kontur ve çevreleyen çemberle `Ball` üretir. Yeni `src/ai_ball_detection_demo.py` modeli bir kez yükler. Mevcut kamera döngüsü ve Phase 5 seçim kuralları değişmedi. Yeniden yüklenen modelle elle çizilmiş ek sahnelerde tek kırmızı, en büyük ve en küçük kırmızı, yeşil, mavi, eksik hedef ve belirsiz hedef olmak üzere yedi senaryo geçti.
- `src/compare_detectors.py` aynı 200 bağımsız kareyi ve toplam 403 topu değerlendirdi. OpenCV 322 doğru, 0 yanlış, 81 kaçırma ve %88,83 F1 elde etti. CNN 386 doğru, 0 yanlış, 17 kaçırma ve %97,85 F1 elde etti. İki yöntem de 40 negatif karede yanlış nesne üretmedi. OpenCV daha hızlıydı ve eşleşen topların geometrisini daha hassas ölçtü. [CSV](phase6_comparison.csv) ve [README](README.md) ayrıntıları içerir.

### Çalıştırma ve testler

Eğitim ve karşılaştırma varsayılan ayarlarla çalıştırıldı. Komutlar kayıtlı modeli, günlüğü ve karşılaştırma dosyasını yeniler.

```powershell
.\.venv\Scripts\python.exe -B -m src.train_ball_model
.\.venv\Scripts\python.exe -B -m src.compare_detectors
.\.venv\Scripts\python.exe -B -m unittest test.test_camera_integration
.\.venv\Scripts\python.exe -B -m unittest test.test_ball_detection
.\.venv\Scripts\python.exe -B -m unittest test.test_decision_making
.\.venv\Scripts\python.exe -B -m unittest -v test.test_ai_ball_detection
```

Başlangıçta önceki 61 test geçti. İlk Phase 6 çalıştırmasında, alan filtresi testi için seçilen 3 piksel yarıçaplı disk şekil filtresine de takıldı. Yalnızca test örneği 5 piksel olarak düzeltildi. Son çalıştırmada kamera 14/14, algılama 21/21, karar 26/26, yeni CPU testleri 21/21 olmak üzere **82/82** geçti. Hata, başarısızlık veya atlama yok. `pip check` sorun bildirmedi. CUDA deneyi ve yedi ek karar senaryosu bu 82 teste dahil edilmedi.

## Phase 7 — 3D Localization · 16 Aralık 2026

**COMPLETED** · Isaac Sim 5.1.0 ve proje Python ortamları arasında dosya tabanlı RGB-D aktarımı, görünür yüzey konumlandırması ve iki pozda doğrulama tamamlandı. Phase 8 başlamadı.

### Kod ve veriler

- `src/localization.py` içindeki `CameraIntrinsics`, `Ball3D`, `pixel_to_camera`, `transform_point`, `localize_ball` ve `localize_target` mevcut algılayıcılardan bağımsızdır. Hedefi Phase 5 seçer. Geçersiz derinlikte konum verilmez. Özgün Ball nesnesi, piksel ölçüleri ve bilinmeyen kütlesi korunur.
- `phase7_capture.py` Isaac Sim 5.1.0'ın kendi Python 3.11.13 ortamıyla Direct3D 12 üzerinde çalıştı. Yerel ilkel şekiller ve oluşturulan yüzeyler kullanıldı. Kurulumlar, okul sahneleri ve Python paketleri değiştirilmedi.
- [table.usda](phase7/table.usda) masa, yükselti, iki kırmızı, bir yeşil, bir mavi küre, ışıklar ve `/World/RGBD` kamerasını içerir. USD dosyası ayrıca programla açıldı ve dokuz sahne öğesi doğrulandı. Kullanıcı arayüzüyle elle açılış denenmedi.
- [front.npz](phase7/front.npz) ve [moved.npz](phase7/moved.npz) gerçek Isaac Sim renderlarından geldi. Her dosyada 960 × 600 RGB uint8, 576.000 geçerli float32 optik Z örneği, `K`, `camera_to_world`, çözünürlük, birim, tür ve hizalama bilgisi var. Birim metre, tür `distance_to_image_plane`. İlk karede Z aralığı 1,156–1,650 m, ikinci karede 1,306–1,800 m.
- Sanal kamerada `fx=fy=800`, `cx=480`, `cy=300` piksel. Pozlar `(0, 0, 1.65)` ve `(0.065, -0.040, 1.80)` m. İkinci pozda 8° dönüş var. İki çekimde `inv(get_view_matrix_ros())` sonucu USD pozu ve X etrafında 180° döndürmeyle doğrulandı.
- `src/localization_demo.py` proje Python 3.12 ortamında iki yöntemle [ilk OpenCV](phase7/front_opencv.png), [ikinci OpenCV](phase7/moved_opencv.png), [ilk CNN](phase7/front_cnn.png) ve [ikinci CNN](phase7/moved_cnn.png) görsellerini üretti. [README](README.md) sahne açma, çekim, PNG üretimi ve test komutlarını içerir.

### Ölçülen sonuçlar

`src/validate_localization.py` sahne geometrisini [reference.json](phase7/reference.json) üzerinden yalnızca doğrulamada kullandı. Aynı pikselin ideal küreyle ilk kesişimine göre dünya noktasının 3B hatası ölçüldü. [validation.csv](phase7/validation.csv) her sonuç için pikseli, tahmini ve referansı saklar.

| Senaryo | OpenCV ilk / ikinci (mm) | CNN ilk / ikinci (mm) |
| --- | ---: | ---: |
| Merkezde yeşil | 0,009 / 0,092 | 0,027 / 0,070 |
| Kenarda mavi | 0,280 / 0,313 | 0,265 / 0,293 |
| Yakın kırmızı | 0,073 / 0,127 | 0,040 / 0,155 |
| Uzak kırmızı | 0,402 / 0,529 | 0,396 / kaçırıldı |

OpenCV 8/8 eşleşme, ortalama 0,228 mm ve en büyük 0,529 mm hata verdi. CNN 7/8 eşleşme, ortalama 0,178 mm ve en büyük 0,396 mm hata verdi. Kaçırılan örnek hata ortalamasına katılmadı. Seçilen büyük kırmızı topun derinliği, iki yöntem ve iki poz için ayrı kopyalarda NaN yapıldığında dört denemede de konum üretilmedi.

### Testler ve sınırlamalar

- Dört önceki test modülü yeniden çalıştırıldı. Phase 3 14/14, Phase 4 21/21, Phase 5 26/26, Phase 6 21/21. Yeni `test/test_localization.py` 19/19 geçti. Toplam **101/101**. Bu testler Isaac Sim gerektirmez. Simülatör çalıştırması ve optik doğrulama ayrıca yapıldı.
- İlk Vulkan oturumu görüntüleyici açılırken çöktü. Direct3D 12 ile ilk görüntünün ölçeği kamera matrisiyle tutarsızdı. Sanal lens ve açıklık aynı oranda ölçeklendi, yüzey örneklemesi artırıldı ve kamera tamponları hazır olana kadar bekleme eklendi. Kapanışta takılan deneme durduruldu. Rapor yalnızca son başarılı iki kaydı kapsar.
- Bulgular iki sabit sanal görüntüde seçilen yüzey pikselleriyle sınırlıdır. Donanım kalibrasyonu, robot tabanına gerçek dönüşüm, küre merkezi, kavrama pozu ve fiziksel hareket yoktur. Phase 8'e geçmeden önce kullanıcı talimatını bekle.
