# Call-to-Action çalışma kuralları

Bu proje önceki bilgisayarda başladı. Çalışmaya başlarken [PROJECT_STATUS.md](PROJECT_STATUS.md), [README.md](README.md) ve ilgili kaynaklarla testleri oku. Önce mevcut davranışı ve kullanıcının kodlama tarzını anla. Son doğrulama ve sıradaki aşama için durum kaydına bak. Yol haritası tek başına geliştirme izni vermez.

## Vizyon

Uzun vadeli hedef robotik dünyasının OpenAI'ı olmak ve farklı robotların ortak kullanabileceği genel amaçlı bir Robotics AI / Physical AI platformu geliştirmektir. Call-to-Action bunun ilk teknik prototipidir. Tarım robotları olası ilk ticari uygulamalardan biridir.

Robotun farklı renk ve büyüklükteki topları algılaması, nesneleri dinamik kaydetmesi ve göreve uygun hedefi seçmesi amaçlanır. Sonraki hedefler 3B konum hesaplama, kavrama, taşıma, başarısız hareketleri fark etme ve hatalardan öğrenmedir. Sistem zamanla yapay zekâ desteğiyle bağımsız karar verebilmeli, gözlük gibi yeni nesnelere uyum sağlayabilmeli ve öğrendiklerini diğer robotlara aktarabilmelidir.

## Kod yazarken

- Uygulama kodunu yalnızca Python ile yaz. Kullanıcı Python öğrenen bir elektrik mühendisliği öğrencisi. Başlangıç düzeyine uygun, sade ve öğretici örnekler kullan.
- Testler dahil her yeni anlamlı Python kod satırının hemen altına o satırı açıklayan İngilizce bir yorum ekle. Önceden yazılmış kodu sırf yorum eklemek için değiştirme.
- Basit `for` döngülerini ve açık değişken adlarını tercih et. Gereksiz lambda, karmaşık comprehension, decorator, threading, async, kalıtım ve tasarım kalıplarından kaçın.
- Mevcut kodu ancak gerektiğinde değiştir. Hata düzeltirken yalnızca ilgili satırlara müdahale et. Tüm fonksiyonu veya dosyayı yeniden yazma. Mevcut dosyaları silme veya gereksiz yere yeniden adlandırma.
- Her aşamada yalnızca gereken teknolojileri kullan. Proje kapsamında Python, OpenCV, NumPy, PyTorch, bilgisayarlı görü, derin öğrenme, NVIDIA Isaac Sim, robot kinematiği, hareket planlama, robot öğrenmesi, yapay zekâ ajanları ve çok robotlu sistemler yer alır.

## Proje dosyaları ve ölçümler

- Kullanıcının yazdığı `main.py`, `src/ball.py` ve `test/manual_ball_demo.py` dosyalarını koru. `Ball(color, radius, mass, x, y)` parametre sırasını, dinamik nesne oluşturma akışını ve `perceived_balls` listesini koru.
- Bilinmeyen kütleyi `None` olarak sakla. Kameradan gelen `radius` piksel yarıçapıdır. `x` ve `y` görüntüdeki merkezin piksel koordinatlarıdır. Bunlardan doğrudan fiziksel boyut veya robot koordinatı çıkarma.
- `test/test_camera_1.py`, `test/test_camera_2.py`, `test/test_camera_3.py` ve `images/` içeriğini koru. Bu betikler etkileşimli OpenCV alıştırmalarıdır. Pencere açabilir veya dosya yazabilirler. Bunları birim testlerine katma. Görselleri hazır model eğitim veri seti sayma.
- Aktarımda Phase 5 dosyaları eksikse önce eksikleri raporla. Kendiliğinden yeniden oluşturma.

## Testler ve aşama sonu

Her aşama için gerçek birim testleri yaz ve önceki aşamaların testlerini koru. Proje kökünde uygun Python yorumlayıcısıyla test modüllerini ayrı ayrı hedefle. Eğitim betiklerini de yükleyebilen genel test keşfinden kaçın.

```powershell
python -B -m unittest -v test.test_camera_integration
python -B -m unittest -v test.test_ball_detection
python -B -m unittest -v test.test_decision_making
```

- Çalıştırılmayan, yüklenemeyen veya atlanan testleri başarılı gösterme. Önceki bilgisayarın sonuçlarını, yerel sonuçları, kısmi testleri ve demoları ayrı belirt.
- README.md içindeki kullanım, bağımlılık, test ve sınırlama bilgilerini güncel tut.
- **Her aşama sonunda PROJECT_STATUS.md dosyasını güncellemek zorunludur.** Tarihi, tamamlanan işleri, ortamı, çalıştırılan komutları, gerçek sonuçları, eksikleri, sınırlamaları ve sonraki görevleri kaydet.
- Aşama sonunda dur ve kullanıcının açık iznini bekle. İzin almadan sonraki aşamaya geçme.

## İzinler ve güvenlik

- Kullanıcı izni olmadan Git commit veya push yapma. Büyük model, veri seti veya bağımlılık indirme ve paket kurma işlemleri için önceden izin al.
- Üniversite bilgisayarının sistem ayarlarını değiştirme.
- Gerçek robot testlerinden önce NVIDIA Isaac Sim içinde simülasyon ve güvenlik doğrulaması yap. Gerçek robotu hareket ettirmek için ayrıca açık kullanıcı izni al.

## Yol haritası

1. Project Foundation
2. Dynamic Object Management
3. Camera Integration
4. Multi-Object Detection
5. Decision Making
6. Deep Learning & PyTorch
7. 3D Localization
8. Robot Manipulation
9. Isaac Sim Integration
10. Learning from Mistakes
11. Real Robot Deployment
12. Advanced Robot Intelligence
