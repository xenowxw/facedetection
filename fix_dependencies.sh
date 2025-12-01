#!/bin/bash
# Tüm Bağımlılıkları Düzelt
cd "$(dirname "$0")"
source venv/bin/activate

echo "🔧 Bağımlılıklar düzeltiliyor..."
echo ""

# TensorFlow ve Keras'ı DeepFace uyumlu versiyonlara düşür
echo "1. TensorFlow ve Keras düzeltiliyor (DeepFace uyumluluğu için)..."
pip uninstall -y tensorflow tensorflow-macos keras tf-keras 2>/dev/null
# Bozuk Keras kurulumlarını temizle
rm -rf venv/lib/python3.9/site-packages/keras* 2>/dev/null
pip install tensorflow==2.13.0 keras==2.13.1 --no-cache-dir

# Protobuf güncelle
echo "2. Protobuf güncelleniyor..."
pip install --upgrade "protobuf>=4.25.3,<5"

# MediaPipe yeniden yükle
echo "3. MediaPipe kontrol ediliyor..."
pip install --upgrade mediapipe

# DeepFace yeniden yükle
echo "4. DeepFace kontrol ediliyor..."
pip install --upgrade deepface

# Tüm bağımlılıkları kontrol et
echo "5. Bağımlılık kontrolü..."
pip check 2>&1 | head -5

echo ""
echo "✅ Tamamlandı! Şimdi ./run.sh ile çalıştırabilirsin."

