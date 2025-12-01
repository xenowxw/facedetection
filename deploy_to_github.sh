#!/bin/bash
# GitHub'a Yükleme Scripti
cd "$(dirname "$0")"

echo "🚀 GitHub'a yükleniyor..."
echo ""

# Git başlat (eğer yoksa)
if [ ! -d ".git" ]; then
    echo "📦 Git repository başlatılıyor..."
    git init
fi

# Tüm dosyaları ekle
echo "📝 Dosyalar ekleniyor..."
git add .

# Commit mesajı
COMMIT_MSG="Initial commit: Face Recognition System v2.0 - Advanced face recognition with emotion detection"

# Commit yap
echo "💾 Commit yapılıyor..."
git commit -m "$COMMIT_MSG"

# Remote ekle/güncelle
if ! git remote | grep -q origin; then
    echo "🔗 Remote repository ekleniyor..."
    git remote add origin https://github.com/xenowxw/facedetection.git
else
    echo "🔄 Remote repository güncelleniyor..."
    git remote set-url origin https://github.com/xenowxw/facedetection.git
fi

# Branch'i main yap
git branch -M main

# GitHub'a yükle
echo ""
echo "📤 GitHub'a yükleniyor..."
echo "   Repo: https://github.com/xenowxw/facedetection"
echo ""
git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Başarıyla yüklendi!"
    echo "🌐 Repo: https://github.com/xenowxw/facedetection"
else
    echo ""
    echo "❌ Hata! Manuel olarak dene:"
    echo "   git push -u origin main"
fi

