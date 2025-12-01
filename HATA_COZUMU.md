# 🔧 OpenCV Hatası Çözümü

## ❌ Hata
```
AttributeError: module 'cv2.dnn' has no attribute 'DictValue'
```

## ✅ Çözüm

### Yöntem 1: OpenCV'yi Güncelle

```bash
cd /Users/xenow/Desktop/facedetection
source venv/bin/activate

# Eski versiyonu kaldır
pip uninstall -y opencv-contrib-python opencv-python

# Yeni versiyonu yükle
pip install opencv-contrib-python==4.9.0.80

# Test et
python3 -c "import cv2; print(cv2.__version__)"
```

### Yöntem 2: Script Kullan

```bash
cd /Users/xenow/Desktop/facedetection
./fix_opencv.sh
```

### Yöntem 3: Tam Yeniden Kurulum

```bash
cd /Users/xenow/Desktop/facedetection
source venv/bin/activate

# Tüm OpenCV paketlerini kaldır
pip uninstall -y opencv-contrib-python opencv-python opencv-python-headless

# Temiz yükle
pip install --upgrade pip
pip install opencv-contrib-python==4.9.0.80
pip install -r requirements.txt
```

## 🧪 Test

```bash
python3 -c "import cv2; print('OpenCV:', cv2.__version__)"
```

Başarılı olursa:
```
OpenCV: 4.9.0.80
```

## 🚀 Çalıştır

```bash
./run.sh
```

## 💡 Notlar

- Eğer hala hata alırsan, virtual environment'ı yeniden oluştur:
```bash
rm -rf venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

