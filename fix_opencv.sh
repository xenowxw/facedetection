#!/bin/bash
# OpenCV Fix Script
cd "$(dirname "$0")"
source venv/bin/activate

echo "🔧 OpenCV düzeltiliyor..."
echo ""

# Uninstall old versions
echo "1. Eski OpenCV kaldırılıyor..."
pip uninstall -y opencv-contrib-python opencv-python opencv-python-headless 2>/dev/null

# Install compatible version
echo "2. Yeni OpenCV yükleniyor..."
pip install opencv-contrib-python==4.9.0.80 --no-cache-dir

# Test
echo ""
echo "3. Test ediliyor..."
python3 -c "import cv2; print('✅ OpenCV versiyonu:', cv2.__version__)" 2>&1

echo ""
echo "✅ Tamamlandı! Şimdi ./run.sh ile çalıştırabilirsin."

