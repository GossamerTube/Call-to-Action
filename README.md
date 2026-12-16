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
