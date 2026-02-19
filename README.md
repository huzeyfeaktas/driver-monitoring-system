# Driver Monitoring System (DMS)

Gerçek zamanlı sürücü izleme sistemi. Webcam üzerinden sürücünün uyuklama, dikkat dağınıklığı ve telefon kullanımı gibi tehlikeli davranışlarını tespit eder ve sesli uyarı verir.

<img width="1595" height="897" alt="image" src="https://github.com/user-attachments/assets/2044a022-b6fb-42ff-b90a-d2156b8ef3e9" />


![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.14-orange)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Nano-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## Ne Yapar?

| Özellik | Nasıl Çalışıyor |
|---------|----------------|
| **Uyuklama Tespiti** | Göz Açıklık Oranı (EAR) hesaplanır. Gözler belirli bir süre kapalı kalırsa alarm çalar. |
| **Baş Pozisyonu Takibi** | `cv2.solvePnP` ile yaw/pitch/roll açıları hesaplanır. Sürücü yana veya aşağı bakarsa uyarı verilir. |
| **Telefon / Sigara Tespiti** | YOLOv8 Nano modeli ile cep telefonu algılanır. Sigara için COCO'da "toothbrush" sınıfı placeholder olarak kullanılır (custom model eğitilebilir). |
| **Sesli Alarm** | Tehlikeli durum algılandığında arka plan thread'inde ses çalar, cooldown ile tekrar tekrar çalması engellenir. |

---
<img width="1594" height="895" alt="image" src="https://github.com/user-attachments/assets/fd0c699c-f309-4ede-b3c1-35dd8eab57ee" />
<img width="1597" height="897" alt="image" src="https://github.com/user-attachments/assets/7fbdc123-de6b-43a8-8ac3-b7fd59a68c39" />
<img width="1591" height="900" alt="image" src="https://github.com/user-attachments/assets/b7e0a9ac-b563-416b-b29c-4b0b3b9cffa7" />


## Mimari

```
surucu_takip/
├── config.py          # Tüm eşik değerleri ve ayarlar (dataclass tabanlı)
├── utils.py           # CameraStream (thread'li), AlertSystem, yardımcı fonksiyonlar
├── detectors.py       # FaceAnalyzer (MediaPipe) + ObjectDetector (YOLOv8)
├── main.py            # Ana döngü ve HUD overlay
├── requirements.txt   # Bağımlılıklar
└── assets/
    └── alert.wav      # İlk çalıştırmada otomatik oluşturulur
```

Modüller birbirinden bağımsız çalışacak şekilde tasarlandı. Her detector sınıfının tek bir `process(frame)` metodu var — girdi olarak BGR frame alıyor, çıktı olarak sonuç dict'i ve üzerine çizim yapılmış frame dönüyor. Bu sayede bir detector'ı değiştirmek (örn. MediaPipe yerine dlib) diğer modülleri etkilemiyor.

---

## Kurulum

```bash
git clone https://github.com/huzeyfeaktas/driver-monitoring-system.git
cd driver-monitoring-system

python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

pip install -r requirements.txt
```

> YOLOv8 model dosyası (`yolov8n.pt`) ilk çalıştırmada otomatik indirilir. Ses dosyası da yoksa otomatik oluşturulur.

---

## Kullanım

```bash
python main.py
```

- **q** veya **ESC** ile çıkış
- Kamera bulunamazsa hata mesajı ile kapanır

### Test Senaryoları

1. Gözlerini ~2 saniye kapat → ekranda "DROWSY" uyarısı + alarm
2. Kafanı yana/aşağıya çevir → "DISTRACTED" uyarısı
3. Telefonu kameraya göster → "PHONE DETECTED"

---

## Konfigürasyon

Tüm parametreler `config.py` içindeki dataclass'lardan yönetiliyor. Kodun içine hardcoded değer yok.

| Parametre | Varsayılan | Açıklama |
|-----------|-----------|----------|
| `EAR threshold` | 0.21 | Bu değerin altındaki EAR → göz kapalı sayılır |
| `consec_frames` | 45 | Kaç frame boyunca EAR düşük kalırsa uyuklama tetiklenir |
| `yaw_threshold` | 30° | Maksimum yatay baş dönüşü |
| `pitch_threshold` | 25° | Maksimum dikey baş eğimi |
| `distraction_time` | 2.0s | Kaç saniye bakış dışarıda kalırsa uyarı çıkar |
| `inference_interval` | 3 | YOLO kaç frame'de bir çalışsın (performans için) |
| `cooldown_seconds` | 3.0s | Alarm sesleri arası minimum bekleme |

---

## Performans Notları

- **Thread'li kamera**: Frame okuma I/O'su ana döngüyü bloklamaz. Her zaman en güncel frame hazır bekler.
- **YOLO frame atlama**: Her frame'de inference yapmak yerine her 3 frame'de bir çalıştırılır (~%60 CPU tasarrufu). Telefon gibi objeler tek frame'de kaybolmadığı için bu kabul edilebilir.
- **Rolling FPS**: Son 30 frame üzerinden hesaplanır, tek frame dt'den çok daha kararlı.
- **Cooldown alarm**: EAR değeri eşik sınırında gidip geldiğinde alarmın kesik kesik çalmasını önler.

---

## Sigara Tespiti İçin Custom Model

COCO dataseti'nde "cigarette" sınıfı yok. Gerçek sigara tespiti için:

1. ~500+ görüntü topla ve [Roboflow](https://roboflow.com/) veya CVAT ile etiketle
2. YOLO formatında dışa aktar
3. Fine-tune et:
   ```bash
   yolo train model=yolov8n.pt data=cigarette.yaml epochs=50 imgsz=640
   ```
4. `config.py`'deki `model_path`'i eğitilmiş modele güncelle
5. `target_classes`'a yeni sınıf ID'sini ekle

---

## Teknik Stack

- Python 3.10+
- OpenCV — video yakalama ve frame işleme
- MediaPipe Face Mesh — 468 noktalı yüz haritası (EAR + head pose)
- Ultralytics YOLOv8 — obje tespiti
- SciPy — Öklid mesafesi (EAR hesaplama)
- pygame — ses çalma

---

## Lisans

MIT — detaylar için [LICENSE](LICENSE) dosyasına bakın.
