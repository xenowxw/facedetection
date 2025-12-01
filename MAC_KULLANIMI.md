# 🖥️ Mac'te Face Recognition Uygulamasını Çalıştırma

## 🚀 Hızlı Başlangıç

### Yöntem 1: Çift Tıklama (En Kolay)

1. Finder'da `run.command` dosyasını bul
2. Çift tıkla
3. Terminal açılacak ve uygulama başlayacak

### Yöntem 2: Terminal'den

```bash
cd /Users/xenow/Desktop/facedetection
./run.sh
```

Veya:

```bash
cd /Users/xenow/Desktop/facedetection
source venv/bin/activate
python3 main.py
```

## 📋 Gereksinimler

### 1. Python Virtual Environment

Eğer venv yoksa:

```bash
cd /Users/xenow/Desktop/facedetection
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Kamera İzni

İlk çalıştırmada macOS kamera izni isteyecek:
- "Terminal" veya "Python" için kamera izni ver
- Sistem Tercihleri > Güvenlik ve Gizlilik > Kamera

## 🎮 Kullanım

### Başlatma

```bash
./run.sh
```

### Durdurma

- `Q` tuşuna bas
- Veya `Ctrl + C` (terminal'de)

## 🔧 Sorun Giderme

### "command not found: python3"

```bash
# Python3 yüklü mü kontrol et
which python3

# Yüklü değilse Homebrew ile yükle
brew install python3
```

### "No module named 'cv2'"

```bash
# Virtual environment aktif mi?
source venv/bin/activate

# Bağımlılıkları yükle
pip install -r requirements.txt
```

### "Could not open video source"

- Kameranın başka bir uygulama tarafından kullanılmadığından emin ol
- Kamera izni verildiğinden emin ol
- Farklı kamera dene (eğer varsa):
  ```python
  # main.py'de
  self.cam = cv2.VideoCapture(1)  # 0 yerine 1
  ```

### "Permission denied" (run.sh için)

```bash
chmod +x run.sh
chmod +x run.command
```

## 📝 Özellikler

✅ Yüz Tanıma  
✅ Duygu Analizi  
✅ El Takibi (MediaPipe)  
✅ Vücut Pozisyonu (MediaPipe)  
✅ Yaş/Cinsiyet Tahmini  
✅ Sci-Fi UI (Neon açık mavi kare)  
✅ QR/Barcode Okuma  

## 🎯 Kısayollar

- `Q` - Çıkış
- `Ctrl + C` - Durdur (terminal'de)

## 💡 İpuçları

- İlk açılış biraz uzun sürebilir (AI modelleri yükleniyor)
- Kamera izni verilmezse uygulama çalışmaz
- Terminal penceresini kapatma, uygulama çalışırken açık tut

