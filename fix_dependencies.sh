#!/bin/bash
# Tüm Bağımlılıkları Düzelt
cd "$(dirname "$0")"
source venv/bin/activate

echo "🔧 Bağımlılıklar düzeltiliyor..."
echo ""

# Protobuf güncelle
echo "1. Protobuf güncelleniyor..."
pip install --upgrade "protobuf>=4.25.3,<5"

# MediaPipe yeniden yükle
echo "2. MediaPipe kontrol ediliyor..."
pip install --upgrade mediapipe

# Tüm bağımlılıkları kontrol et
echo "3. Bağımlılık kontrolü..."
pip check 2>&1 | head -5

echo ""
echo "✅ Tamamlandı! Şimdi ./run.sh ile çalıştırabilirsin."

