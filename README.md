## Phase 3 — Camera Integration

`src/camera.py` bilgisayarın kamerasını açar, görüntü alır ve bir OpenCV penceresinde canlı önizleme gösterir. `Camera.read_frame()` başarılı okumada orijinal görüntü dizisini, başarısız okumada `None` döndürür. Kameranın durumunu `Camera.is_open()` ile, geçerli bir görüntünün piksel genişliğini, yüksekliğini ve kanal sayısını `get_frame_info(frame)` ile alabilirsin. Kamerayı kendi kodundan açtığında işin bitince `Camera.close()` çağır.

Kamera modülü `opencv-python` paketini kullanır. OpenCV görüntüleri NumPy dizisi olarak döndürür. Unit testler NumPy ile yapay görüntüler üretir ve Python'un `unittest` ile `unittest.mock` modüllerini kullanır.

- `cv2.VideoCapture()`, `isOpened()` ve `read()` kamerayı açar, durumunu kontrol eder ve bir görüntü okur.
- `cv2.imshow()` görüntüyü gösterir. `cv2.waitKey()` pencereyi günceller ve tuş girişini kontrol eder.
- `release()` kamerayı serbest bırakır. `cv2.destroyAllWindows()` OpenCV pencerelerini kapatır.

### Canlı önizleme

PowerShell'de `main.py` ve `src/` içeren Git deposu kökünden çalıştır.

```powershell
python -m src.camera
```

Komut kamera indeksi `0` ile başlar. Farklı bir cihaz seçmek için aşağıdaki gibi bir indeks ver.

```powershell
python -m src.camera --index 1
```

`Live Camera` penceresine odaklan ve çıkmak için **Q** tuşuna bas. Kamera açılamazsa veya görüntü okunamazsa terminalde kamera indeksini içeren bir hata mesajı görürsün.

OpenCV kurulu değilse paketleri proje içindeki bir sanal ortama kurabilirsin. Ardından önizleme ve test komutlarında `python` yerine `.\.venv\Scripts\python.exe` kullan.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python
```

### Unit testler

```powershell
python -B -m unittest -v test.test_camera_integration
```

Bu komut Phase 3 test modülünü çalıştırır. Testler kamera ve pencere çağrılarını taklit eder.

### Kapsam

Bu aşama kamera erişimini, görüntü yakalamayı, canlı önizlemeyi ve piksel cinsinden görüntü bilgisini kapsar. Renk ve top algılama ile otomatik `Ball` oluşturma Phase 4'e aittir. 3B konum, robot kontrolü ve Isaac Sim entegrasyonu ileriki aşamalarda ele alınır.

## Phase 4 — Multi-Object Detection

`src/ball_detection.py` bir BGR görüntüsünden kırmızı, yeşil ve mavi top adaylarını bulur. `detect_balls(frame)`, kameradan veya dosyadan alınan üç kanallı bir `uint8` NumPy dizisini işler. `draw_detections(frame, perceived_balls)` görüntünün bir kopyasına çemberi, merkez noktasını, renk etiketini, piksel yarıçapını ve sol üstteki toplam sayıyı çizer.

### Algılama adımları

1. **BGR → HSV.** BGR, mavi, yeşil ve kırmızı kanalların yoğunluğunu saklar. HSV’de **Hue** renk tonunu, **Saturation** rengin doygunluğunu, **Value** parlaklığı temsil eder. HSV ile renk tonuna sınır koyarken doygunluk ve parlaklığı ayrı ayrı filtreleyebiliriz.
2. **Renk maskesi.** `cv2.inRange()` seçilen aralıktaki pikselleri beyaz, diğerlerini siyah yapar. OpenCV’nin 8 bit HSV biçiminde H, 0–179 arasındadır. Kırmızı bu ölçeğin iki ucuna yayıldığı için iki maske `cv2.bitwise_or()` ile birleştirilir.
3. **Kontur ve şekil filtresi.** `cv2.findContours()` her maskede birbirine bağlı beyaz bölgelerin dış sınırlarını bulur. Minimum kontur alanı küçük lekeleri eler. Dairesellik `4 × π × alan / çevre²` ile hesaplanır ve ideal bir çemberde 1’e eşittir. Düşük puanlı adaylar elenir.
4. **Merkez, yarıçap ve nesne.** `cv2.minEnclosingCircle()` konturu içine alan en küçük çemberi bulur. `Ball(color, radius, None, x, y)` ölçülen piksel değerlerini saklar. Her görüntüde `perceived_balls` yeniden oluşturulur. Geçerli aday bulunmadığında veya görüntü desteklenen biçimde olmadığında boş liste döner.

### Canlı demo

Git deposunun kökünde PowerShell’den çalıştır.

```powershell
python -m src.ball_detection_demo
```

Komut varsayılan olarak kamera `0` ile başlar. Farklı bir kamera için indeks belirt.

```powershell
python -m src.ball_detection_demo --index 1
```

Önizleme penceresine odaklan ve çıkmak için **Q** tuşuna bas. Canlı demo, Phase 3 kamera döngüsünü kullanır.

### Statik görüntü

`detect_balls()` ve `draw_detections()` dosyadan okunan görüntüyle de çalışır. Kendi görüntünün yolunu kullanarak Python’da aşağıdaki işlemleri çalıştırabilirsin.

```python
import cv2
# Imports OpenCV to read and save an image.

from src.ball_detection import detect_balls, draw_detections
# Imports the detector and visualization functions.

frame = cv2.imread("my_balls.jpg")
# Reads a BGR image from disk.

if frame is not None:
    # Checks that the file was read before adding annotations.

    perceived_balls = detect_balls(frame)
    # Detects balls in this single image.

    annotated_frame = draw_detections(frame, perceived_balls)
    # Draws the detections on a copy of the input image.

    cv2.imwrite("my_balls_detected.jpg", annotated_frame)
    # Saves the annotated image to a separate file.
```

### Eşikleri ayarlama ve sınırlamalar

- `HSV_RANGES` içindeki `((H, S, V), (H, S, V))` çiftleri alt ve üst sınırları belirler. H değerlerini 0–179, S ve V değerlerini 0–255 aralığında tut. Kırmızıyı ayarlarken ölçeğin iki ucundaki aralıkları da kontrol et. Renk tonu yanlışsa H sınırlarını, soluk veya karanlık toplar eleniyorsa ilgili alt S veya V sınırını ayarla. Başlangıç değerlerini kendi kameranda, kullanacağın ışıkta ve arka planda dene.
- `MIN_CONTOUR_AREA` başlangıçta 80 piksel², `MIN_CIRCULARITY` ise 0.80. Küçük lekeler algılanıyorsa alan eşiğini artır. Küçük veya kısmen görünen toplar eleniyorsa alan ve dairesellik eşiklerini görüntüye göre dene. `detect_balls()` bu iki eşiği `min_area` ve `min_circularity` parametreleriyle de kabul eder.
- Birbirine temas eden veya üst üste görünen toplar tek kontur oluşturabilir ve ayrı ayrı algılanamayabilir. Topla aynı renkteki yuvarlak bir arka plan nesnesi algılanabilir. Gölgeler, parlama ve kısmi örtülme maskeyi veya kontur şeklini değiştirebilir.
- Phase 5, güncel `Ball` listesindeki renk ve piksel yarıçapını kullanabilir. Piksel yarıçapı kameraya olan mesafeden etkilenir. Bu yüzden farklı uzaklıklardaki topların fiziksel boyut sıralaması buradan kesin olarak çıkarılamaz. Kütle `None` olarak kalır.

### Unit testler

```powershell
python -B -m unittest -v test.test_camera_integration
python -B -m unittest -v test.test_ball_detection
```

Phase 4 testleri yapay görüntüler kullanır. Canlı demo testlerinde kamera, pencere ve tuş çağrıları taklit edilir.

## Phase 5 — Decision Making

`src/decision_making.py`, o anda algılanan `Ball` nesnelerinden görev için bir hedef seçer. Girdi olarak `perceived_balls` listesini, hedef rengi ve isteğe bağlı boyut ölçütünü alır. Aynı fonksiyonlar elle oluşturulan `Ball` nesneleriyle de çalışır.

### Karar kuralları

- `filter_balls_by_color(perceived_balls, target_color)` yalnızca istenen renkteki nesnelerin bulunduğu yeni bir liste döndürür. Desteklenen renkler `red`, `green` ve `blue`. Büyük ve küçük harfler aynı kabul edilir.
- `select_target_ball(perceived_balls, target_color, size_preference=None)` tek ve geçerli bir eşleşmede mevcut `Ball` nesnesini döndürür. Birden fazla eşleşme varsa `smallest` veya `largest` ölçütüyle piksel yarıçaplarını karşılaştırır.
- Hedef renk bulunmazsa, birden fazla eşleşmeye boyut ölçütü verilmezse veya karşılaştırma için gerekli yarıçap eksik ya da geçersizse sonuç `None` olur. Geçerli yarıçap sonlu, pozitif bir sayıdır. Desteklenmeyen renk ve boyut komutları `ValueError` üretir.
- En iyi aday ile aynı renkteki başka bir adayın yarıçapı arasındaki fark **1 piksel veya daha azsa** seçim belirsizdir ve sonuç `None` olur. Bu eşik, `radius_tolerance` parametresiyle ayarlanabilir.
- `evaluate_target_ball()` sonucu `(seçilen_top, eşleşme_sayısı, neden)` olarak verir. Manuel ve canlı demolar bu açıklamayı gösterir. Karar fonksiyonları giriş listesini değiştirmez ve terminale yazmaz.

Kamera yeni bir kare verdiğinde algılama ve seçim o karenin listesiyle yeniden çalışır. İstenen renk artık görüntüde yoksa önizlemede `Target not found.` görünür. Önizlemedeki hedef işareti ve koordinatlar güncel seçimden gelir.

### Kamerasız demo

Git deposunun kökünde PowerShell’den çalıştır.

```powershell
python -m test.manual_decision_demo
```

Demo, büyük ve küçük kırmızı topu, tek yeşil ve tek mavi topu, bulunmayan hedefi ve boyut ölçütü eksik olan kırmızı hedefi örnekler.

### Canlı kamera demosu

```powershell
python -m src.decision_making_demo --color red --size largest
python -m src.decision_making_demo --color red --size smallest
python -m src.decision_making_demo --color green
python -m src.decision_making_demo --color blue --index 1
```

Pencerede bütün algılamalar görünür. Seçim yapıldığında hedef sarı bir çemberle ve `TARGET` etiketiyle işaretlenir. İstenen renk, boyut tercihi ve kararın nedeni pencerenin altında görünür. Çıkmak için pencereye odaklanıp **Q** tuşuna bas.

### Unit testler

```powershell
python -B -m unittest -v test.test_camera_integration
python -B -m unittest -v test.test_ball_detection
python -B -m unittest -v test.test_decision_making
```

### Ölçüm sınırı ve sonraki aşama

`radius`, görüntüdeki piksel yarıçapıdır. Aynı fiziksel top kameraya yaklaştıkça daha büyük görünebilir. Fiziksel boyut için kamera kalibrasyonu ve derinlik bilgisi gerekir. Phase 5 sabit renk, yarıçap ve tolerans kuralları uygular. Öğrenen bir model ise parametrelerini eğitim verisinden belirler. Bu kurallar, Phase 6’da model davranışını aynı örnekler üzerinde karşılaştırmak için bir referans sağlar.


## Phase 6 — Deep Learning & PyTorch

Bu aşamada iki algılayıcı aynı `Ball` sınıfını kullanır. Phase 4, HSV eşikleriyle top arar. Phase 6, piksel sınıflarını küçük bir CNN ile öğrenir. İkisi de hedef seçimini Phase 5 kurallarına bırakır. İlk deney yalnızca sentetik sahnelerle yapıldı.

### PowerShell ile çalıştırma

Komutları `main.py` dosyasının bulunduğu klasörde çalıştır. Proje ortamı Python 3.12.0, NumPy 2.5.5, opencv-python 5.1.0.95, torch 2.14.1+cu130 ve torchvision 0.29.1+cu130 ile doğrulandı. Isaac Sim kendi Python ortamında kalır. Kurulum kaydı [PROJECT_STATUS.md](PROJECT_STATUS.md) içinde.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m src.train_ball_model --seed 606 --train 640 --validation 128 --batch 32 --epochs 12 --minutes 10
& $py -B -m src.compare_detectors --test 200
```

Eğitim komutu aynı konumdaki yerel ağırlık ve günlük dosyalarını günceller. Eski deneyi saklamak istiyorsan önce `models/ball_cnn.pt`, `models/ball_cnn.json` ve `phase6_comparison.csv` dosyalarını yedekle. Hazır ağırlıklar varsa demo için tekrar eğitim gerekmez. Karşılaştırma hem ağırlık hem günlük dosyasını okur ve CSV'yi yeniden yazar. Modülleri içe aktarmak eğitim veya kamera başlatmaz.

### Sentetik veri ve tensörler

`src/synthetic_dataset.py` görüntüleri bellekte üretir. Her görüntü 96 × 96 pikseldir. Toplar 7–15 piksel yarıçaplı, birbirinden ayrılmış dolu disklerdir. Aynı renk tekrar edebilir. Arka plan, konum, parlaklık ve yatay ışık değişimi rastgeledir. Küçük miktarda gürültü eklenir. Her beşinci kare topsuzdur. Karelerin yarısında renkli dikdörtgen yerleştirmesi denenir. Yer bulunamazsa ilgili şekil atlanır.

Çizim komutu, topu görüntüye ve sınıf numarasını aynı konumdaki hedef maskeye işler. Dikdörtgenler arka plan olarak etiketlenir. Nesne değerlendirmesi için gerçek merkez ve yarıçap ayrıca saklanır. Eğitim etiketleri hiçbir algılayıcının çıktısına dayanmaz. `images/` klasörü kullanılmaz.

| Sınıf | Anlam |
| ---: | --- |
| 0 | Arka plan ve top olmayan şekiller |
| 1 | Kırmızı top |
| 2 | Yeşil top |
| 3 | Mavi top |

Örnekler, aynı kök tohumdan ayrı NumPy dizileriyle üretilir. Eğitim 640, doğrulama 128 ve test 200 kare içerir. Eğitim yalnızca ilk iki kümeyi okur. Karşılaştırma eğitim ve doğrulama görüntülerini sadece SHA-256 tekrar denetimi için yeniden üretir. Üç kümedeki 968 görüntünün tamamı farklıydı.

Tensör, çok boyutlu bir sayı dizisidir. OpenCV'nin BGR görüntüsü RGB'ye çevrilir, renk kanalları başa alınır ve değerler 255'e bölünerek 0–1 aralığına getirilir. `TensorDataset` her görüntüyü kendi maskesiyle eşler. `DataLoader` bunları gruplar. Örneğin 32 görüntülük bir batch için giriş boyutu `[32, 3, 96, 96]`, hedef boyutu `[32, 96, 96]` olur. Maskeler tam sayı sınıf indeksleri olarak kalır. Yalnızca eğitim örneklerinin sırası karıştırılır.

### CNN ne öğreniyor?

`src/ball_model.py` içindeki `BallCNN` sıfırdan eğitilen 22.100 parametreli bir anlamsal bölütleme modelidir. Evrişim filtrelerinin ağırlıkları, bir pikselin çevresindeki renk, kenar ve şekil ipuçlarını birleştirmeyi öğrenir. ReLU negatif tepkileri sıfırlar.

| Adım | 96 × 96 girişte kanal ve çözünürlük | İşlev |
| --- | --- | --- |
| 3 × 3 evrişim ve ReLU | 12 × 96 × 96 | Kenar bilgisini tam çözünürlükte tutar |
| Max pooling, evrişim ve ReLU | 24 × 48 × 48 | Yakın özellikleri birleştirir |
| Max pooling ve iki evrişim | 32, ardından 24 × 24 × 24 | Daha geniş bir bölgedeki şekli değerlendirir |
| Bilinear büyütme ve birleştirme | 36 × 96 × 96 | 24 kanalın yanına baştaki 12 ayrıntı kanalını ekler |
| 3 × 3 evrişim, ReLU ve 1 × 1 çıkış | 16, ardından 4 × 96 × 96 | Piksel başına dört ham skor üretir |

### Eğitim, kaydetme ve yükleme

`src/train_ball_model.py` CUDA erişimi varsa GPU, aksi halde CPU kullanır. Bir epoch, eğitim kümesinin tamamının bir kez işlenmesidir. Her grupta ileri geçiş skorları üretir. `CrossEntropyLoss` bunları hedef maskeyle karşılaştırır. Geri yayılım ağırlıkların hataya etkisini hesaplar. Adam, 0,003 öğrenme oranıyla ağırlıkları günceller. Doğrulamada ağırlıklar sabit kalır.

Arka plan pikselinin kayıp ağırlığı 1, her top pikselinin ağırlığı 4'tür. Ayrıca gerçek top piksellerinin kaçının doğru renkle bulunduğu ölçülür. Bu oran sıfırsa model kaydedilmez. Diğer epoch'lar arasında en düşük doğrulama kaybı seçilir. Varsayılan bütçe 10 dakikadır, her gruptan önce kontrol edilir. Tohum veri üretimini ve PyTorch başlangıcını denetlenebilir kılar. Farklı GPU ve yazılım sürümlerinde sayısal sonuçlar değişebilir.

- `models/ball_cnn.pt` yalnızca `state_dict`, mimari kimliği `ball_cnn_v1` ve sınıf sırasını saklar. `.gitignore` içindeki `*.pt` kuralıyla yerel kalır. Başka bilgisayarda dosya yoksa yukarıdaki eğitim komutuyla yeniden üret.
- [models/ball_cnn.json](models/ball_cnn.json) her epoch'un kayıplarını, doğru renkle bulunan top piksel oranını, süreyi ve ayarları içerir.
- `load_model()` ağırlıkları okuyup sınıf sırasını denetler ve modeli tahmin kipine geçirir. Model yapısı `src/ball_model.py` içinde tutulur.

### Tahmin ve manuel kamera demosu

`src/ai_ball_detection.py` içindeki `predict_mask`, piksel başına softmax olasılıklarını hesaplar. En yüksek olasılık 0,70'in altındaysa piksel arka plan kabul edilir. Geniş görüntülerde uzun kenar en fazla 192 piksele küçültülür. En yakın komşu yöntemi maskeyi özgün boyuta geri taşır. Renk sınıfları birbirine karışmaz, ancak küçük ayrıntılar kaybolabilir.

`balls_from_mask` klasik geometri kullanır. Her renk için ayrı dış konturlar çıkarır. Alanı 80 piksel² altında kalan veya çevreleyen diskin alanının %76'sını doldurmayan adayları eler. `detect_balls_ai(frame, model)` sonucu `Ball(color, radius, None, x, y)` nesnelerinden oluşur. Bu listeyi `select_target_ball` doğrudan kullanabilir. Aynı renkte birden fazla top varsa seçimin belirsiz kalabileceğini unutma.

Aşağıdaki komutlar fiziksel kamerayı açar. Her seferinde bir komut çalıştır. Çıkmak için önizleme penceresinde **Q** tuşuna bas.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m src.ai_ball_detection_demo --color red --size largest
& $py -B -m src.ai_ball_detection_demo --color red --size smallest --confidence 0.70 --min-area 80
& $py -B -m src.ai_ball_detection_demo --color green --index 0
& $py -B -m src.ai_ball_detection_demo --color blue --model models/ball_cnn.pt
& $py -B -m src.decision_making_demo --color red --size largest
```

Son komut klasik yöntemdir. CNN demosu modeli kameradan önce bir kez yükler. Mevcut `show_live_camera` döngüsünde her kare için yeni bir hedef seçer. Merkez koordinatları, renk ve yarıçap gösterilir. Merkezin sınıfı uyumluysa görünen yüzde o tek pikselin güvenidir. Tüm nesnenin doğru bulunduğu olasılığı olarak yorumlanmamalıdır. Sarı `TARGET` etiketi yalnızca seçilen nesneye eklenir.

### Bağımsız karşılaştırma

[phase6_comparison.csv](phase6_comparison.csv) aynı 200 test karesi üzerindeki ölçümleri içerir. 40 karede top yoktu. Kalan karelerde toplam 403 top vardı. Her gerçek nesne için merkez uzaklığı ve mutlak yarıçap hatası ayrı ayrı gerçek yarıçapın yarısını aşmamalıdır. Uygun çiftler merkez uzaklığına, ardından yarıçap hatasına ve indekslere göre sıralanır. Her nesne ve tahmin en fazla bir kez kullanılır. Eşleştirmede renk kullanılmaz.

Doğru pozitif (TP) için hem geometri hem renk tutmalıdır. Yanlış renk bir yanlış pozitif (FP) ve bir kaçırma (FN) sayılır. Precision doğru sayısının tüm tahminlere, recall doğru sayısının tüm gerçek toplara oranıdır. F1 bu iki oranın harmonik ortalamasıdır. Renk doğruluğu ve ortalama hatalar geometrik eşleşmeler üzerinden hesaplanır. Eşleşmeyenler precision, recall ve F1 hesaplarına dahildir.

| Ölçüm | OpenCV | CNN + geometri |
| --- | ---: | ---: |
| TP / FP / FN | 322 / 0 / 81 | 386 / 0 / 17 |
| Precision | %100 | %100 |
| Recall | %79,90 | %95,78 |
| F1 | %88,83 | %97,85 |
| Eşleşenlerde renk doğruluğu | %100 | %100 |
| Ortalama merkez uzaklığı | 0,0035 px | 0,1143 px |
| Ortalama mutlak yarıçap hatası | 0,0030 px | 0,2760 px |
| Ortalama süre | 0,121 ms/kare | 0,646 ms/kare |
| Topsuz karelerde yanlış nesne sayısı | 0 | 0 |

Beş ısınma çağrısından sonra tek karelik işlemler zamanlandı. GPU zamanlayıcıdan önce ve sonra eşitlendi. Ölçüm BGR girdisinden nesne listesine kadar geçen süredir. Kamera, çizim, model yükleme ve eşleştirme hariçtir. OpenCV CPU'da, CNN RTX A4500 üzerinde çalıştı. CNN 64 ek top buldu. OpenCV daha hızlıydı ve eşleşen topların geometrisini daha hassas ölçtü.

### Birim testleri

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m unittest -v test.test_camera_integration
& $py -B -m unittest -v test.test_ball_detection
& $py -B -m unittest -v test.test_decision_making
& $py -B -m unittest -v test.test_ai_ball_detection
```

Phase 6 testleri gerçek GPU, kamera veya eğitilmiş dosya gerektirmez. Modelin GPU eğitimi ve bağımsız değerlendirmesi ayrıca yapıldı. Eski etkileşimli eğitim betiklerini çalıştırmamak için testleri modül adıyla seç.

### Sınırlar

Deney aynı üreticiden gelen ayrık, düz renkli diskleri kapsar. Benzer renkli gerçek nesneler, gölgeler, parlamalar, bulanıklık, perspektif ve kamera uzaklığı sonucu değiştirebilir. Temas eden ya da örtüşen aynı renkli toplar tek bölge oluşturabilir. Merkez ve yarıçap pikseldir. Kütle, fiziksel boyut ve 3B konum bilinmiyor. Gerçek kamera, Isaac Sim ve robot üzerinde doğrulama yapılmadı.


## Phase 7 — RGB-D ile 3B konum

[İlk görüntüde seçilen kırmızı top](phase7/front_opencv.png) · [Kamera taşındıktan sonra CNN sonucu](phase7/moved_cnn.png) · [Ölçümler](phase7/validation.csv)

![Simülasyondan alınan RGB görüntüsü ve ölçülen yüzey noktaları](phase7/front_opencv.png)

Bu demo bir topun algılanan merkez pikselinde **görünen yüzey noktasını** ölçer. Numara, alttaki tablonun satırını gösterir. Turkuaz halka, Phase 5'in o karede seçtiği topu işaretler. Noktaların birimi metredir. Robot konumlandırması, kavrama veya hareket komutu üretilmez.

### Hazır görüntülerle başla

PowerShell'i proje klasöründe aç. Aşağıdaki işlemler kayıtlı NPZ dosyalarını kullanır. Isaac Sim'i veya fiziksel kamerayı başlatmaz.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m src.localization_demo --view front --detector opencv --color red --size largest
& $py -B -m src.localization_demo --view moved --detector opencv --color blue
& $py -B -m src.localization_demo --view front --detector cnn --color red --size smallest
& $py -B -m src.localization_demo --view moved --detector cnn --color green
Invoke-Item .\phase7\front_opencv.png
```

Her komut aynı görünüm ve yöntem için PNG'yi günceller. CNN, Phase 6 ağırlıklarını kullanır. `--size` seçeneği görüntüdeki yarıçapı karşılaştırır. Kamera uzaklığı görünen büyüklüğü etkiler. Tek görünür kırmızı varsa Phase 5 tek adayı seçer. Gerçekte ikinci bir topun algılanmamış olması mümkündür.

### Görüntüden konuma

1. `read_snapshot()` kalibrasyonu, RGB görüntüsünü ve ona hizalanmış derinlik haritasını okur. `detect_rgb()` yalnızca RGB'yi BGR'ye çevirip OpenCV veya CNN'e verir.
2. `localize_target()` önce mevcut `select_target_ball()` fonksiyonunu çağırır. Hedef yoksa veya seçim belirsizse `None` döner. Seçim varsa `localize_ball()` derinliği okur. Demo ayrıca diğer topları tabloda gösterir.
3. `Ball3D.ball` özgün nesnedir. `x`, `y` ve `radius` piksel olarak kalır. Bilinmeyen kütle `None` kalır. `pixel`, derinlik için örneklenen tam sayı konumudur. `depth_valid`, `measurement_type`, `camera_position`, `world_position` ve `base_position` ayrı alanlardır. Geçerli ölçüm tipi `visible_surface` olur.

`CameraIntrinsics` düzeltilmiş, eğik eksen içermeyen pinhole görüntüsünü temsil eder. Sol üst piksel (0, 0), sütun u sağa, satır v aşağı artar. Algılanan merkez en yakın tam piksele yuvarlanır. Hem ışın hem de derinlik aynı **(u, v)** örneğini kullanır. Dizi sırası `depth[v, u]` olur.

| Sanal kamera parametresi | Değer | Anlam |
| --- | ---: | --- |
| width × height | 960 × 600 | Renk ve derinliğin ortak piksel ızgarası |
| fx, fy | 800, 800 px | Yatay ve düşey odak uzunluğu |
| cx, cy | 480, 300 px | Optik eksenin görüntü düzlemindeki kesişimi |

Değerler Isaac Sim kamera API'sinden okundu. Bunlar fiziksel kameraya ait kalibrasyon değerleri değildir. İki çekimde de `distance_to_image_plane` verisi metre cinsinden optik Z derinliğidir. Açıkça `mm` olarak verilen diğer kaynaklarda değer 1000'e bölünür.

```text
Z = depth_m[v, u]
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
range = sqrt(X² + Y² + Z²)
```

OpenCV kamera eksenlerinde X sağa, Y aşağı, Z ileri gider. Öklid uzaklığı `range` eksen dışında Z'den büyüktür. `distance_to_camera` doğrudan Z olarak kabul edilmez. Klasik tek RGB görüntüsü güvenilir metrik derinlik sağlamaz.

Eksik veya yanlış boyutta harita, belirsiz birim, yanlış derinlik türü, doğrulanmamış hizalama, görüntü dışındaki merkez, sıfır, negatif, NaN ve sonsuz derinlik konum üretmez. `aligned=True` yalnızca aynı piksele kayıt yapıldığı bilinen bir kaynaktan gelmelidir. Program iki görüntünün optik olarak hizalı olduğunu yalnızca boyutlarından tespit edemez. Bu simülasyonda aynı durağan kameradan, iki okuma arasında sahne ilerletilmeden veri alındı. Örtülmede merkez pikseli başka bir yüzeye ait olabilir.

### Kamera, dünya ve robot tabanı

`transform_point()` sütun vektörleriyle `[Xw, Yw, Zw, 1] = T_world_from_camera @ [X, Y, Z, 1]` işlemini yapar. Son sütundaki öteleme metredir. Dönüşün dikliği, determinantı, matrisin boyutları ve son satırı kontrol edilir. Geçersiz veya eksik dönüşüm yalnızca ilgili hedef çerçeveyi boş bırakır. Bu deneyde gerçek robot tabanı dönüşümü yoktur.

Isaac Sim dünyasında +Z yukarıdır. USD kamera +Y yukarı ve −Z ileri bakar. OpenCV eksenlerine geçmek için X ekseni çevresinde 180° döndürme uygulanır. `get_view_matrix_ros()` dünyadan optik çerçeveye gider. Tersi, kameradan dünyaya dönüşümdür. İki pozda da bu ters matris, USD priminin sütun düzenine alınan pozu ile `diag(1, -1, -1, 1)` çarpımına göre doğrulandı. Dönüşüm ikinci kez uygulanmaz. [NVIDIA 5.1 eksen kuralları](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/reference_conventions.html) ve [Camera API](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/py/source/extensions/isaacsim.sensors.camera/docs/index.html) kullanıldı.

### Isaac Sim 5.1 grafik arayüzünde sahneyi açma

1. Proje kökünden aşağıdaki PowerShell komutlarını çalıştır. Yazdırılan tam sahne yolunu kopyala. Bu bilgisayardaki Vulkan denemesi çöktüğü için Direct3D 12 seçiliyor.

```powershell
$scene = (Resolve-Path .\phase7\table.usda).Path
Write-Output $scene
$kitRoot = Join-Path $env:TEMP "CallToAction-Phase7-GUI"
New-Item -ItemType Directory -Force -Path $kitRoot | Out-Null
Push-Location $kitRoot
try {
    & "C:\isaac-sim\isaac-sim.bat" --portable-root "$kitRoot" --/app/vulkan=false --/app/extensions/registryEnabled=false
} finally {
    Pop-Location
}
```

2. Isaac Sim açıldığında **File → Open** üzerinden `phase7\table.usda` dosyasını seç. Okuldaki başka bir sahnenin üzerine kaydetme.
3. Viewport'ta kamera seçicisinden **/World/RGBD** kamerasına geç. Gerekirse görünüm oranını 16:10 yap. Sahne statiktir. Hareket başlatman gerekmez.
4. Arayüzde ham 3B sahne görüntülenir. Piksel ve konum yazıları ayrı PNG dosyalarındadır. Video kaydı için bu iki görünümü ayrı kullanabilirsin. Grafik arayüzü etkileşimli olarak denenmedi. Sahne dosyası yeniden açılarak USD nesneleri programla kontrol edildi.

### İki RGB-D kaydını yeniden üretme

Bu adım isteğe bağlıdır. `phase7_capture.py` yalnızca Isaac Sim 5.1'in kendi Python 3.11 ortamında çalışır. Mevcut sahne, NPZ ve referans dosyalarını yeniler. Mevcut çıktıları korumak istiyorsan önceden yedekle. Başlatıcının kurulum dizinine çalıştırılabilir dosya kopyalamaması için hazır `python.exe` seçilir. Ortam değişkenleri yalnızca aşağıdaki işlem süresince kullanılır.

```powershell
$script = (Resolve-Path .\phase7_capture.py).Path
$kitRoot = Join-Path $env:TEMP "CallToAction-Phase7-Kit"
New-Item -ItemType Directory -Force -Path $kitRoot | Out-Null
$previousPython = $env:PYTHONEXE
$previousBytecode = $env:PYTHONDONTWRITEBYTECODE
Push-Location $kitRoot
try {
    $env:PYTHONEXE = "C:\isaac-sim\kit\python\python.exe"
    $env:PYTHONDONTWRITEBYTECODE = "1"
    & "C:\isaac-sim\python.bat" -B "$script" --portable-root "$kitRoot" --/app/vulkan=false --/renderer/multiGpu/enabled=false --/app/renderer/skipWhileMinimized=false
} finally {
    Pop-Location
    $env:PYTHONEXE = $previousPython
    $env:PYTHONDONTWRITEBYTECODE = $previousBytecode
}
```

`CAPTURE COMPLETE` mesajını ve iki NPZ'nin güncel olduğunu kontrol et. Kit hızlı kapanışta hata durumunda da sıfır çıkış kodu verebilir. Çekim tamamlanmadan eski ve yeni kayıtları karıştırma. Sonrasında PNG ve CSV dosyalarını proje Python ortamında tekrar üret.

### Yüzey doğrulaması ve testler

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B -m src.validate_localization
& $py -B -m unittest -v test.test_camera_integration
& $py -B -m unittest -v test.test_ball_detection
& $py -B -m unittest -v test.test_decision_making
& $py -B -m unittest -v test.test_ai_ball_detection
& $py -B -m unittest -v test.test_localization
```

`front` için kamera dünya konumu `(0, 0, 1.65)` m, `moved` için `(0.065, -0.040, 1.80)` m ve Z etrafındaki dönüş 8° idi. İki pozda da kamera aşağıya baktı. Top merkezleri ve fiziksel yarıçapları yalnızca sahne üretiminde ve ayrı `reference.json` dosyasında bulunur. Değerlendirme, sahne için belirtilen kamera pozu ve sanal lens oranıyla aynı örnek pikselden bağımsız bir ışın çıkarır. Işının ideal küreyle ilk kesişimi, tahmin edilen dünya noktasının referansıdır. Her eşleşme için iki yüzey noktası arasındaki Öklid uzaklığı milimetreye çevrilir.

| Yöntem | İlk poz | İkinci poz | Ortalama hata | En büyük hata |
| --- | ---: | ---: | ---: | ---: |
| OpenCV | 4/4 | 4/4 | 0,228 mm | 0,529 mm |
| CNN | 4/4 | 3/4 | 0,178 mm | 0,396 mm |

CNN ikinci pozda uzaktaki kırmızı topu kaçırdı. [validation.csv](phase7/validation.csv) bu gözlemi `missed` olarak tutar. Hatalar yalnızca eşleşen örnekler üzerindedir. Algılayıcılar farklı pikseller seçebildiğinden küçük ortalama farkı genel üstünlük göstermez. Analitik küre ile çizilen çokgen yüzeyin farkı, piksel örneklemesi ve render hassasiyeti bu ölçüme dahildir. Bu kontrol ne hedef merkez hatasını ne de gerçek donanım doğruluğunu ölçer. Geçersiz derinlik deneyi ayrı bir kopyada seçilen örneğe NaN yazılarak gerçekleştirildi.
