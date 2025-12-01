# 🚀 GitHub'a Yükleme Rehberi

## ✅ Hazırlık Tamamlandı!

Proje GitHub'a yüklemek için hazır:

- ✅ `.gitignore` eklendi (faces/ ve trainer.yml hariç)
- ✅ `README.md` güncellendi
- ✅ `LICENSE` eklendi
- ✅ Tüm yüz verileri temizlendi
- ✅ Tanıma algoritması optimize edildi

## 📤 GitHub'a Yükleme

### 1. GitHub'da Yeni Repo Oluştur

1. https://github.com adresine git
2. "New repository" butonuna tıkla
3. Repository adı: `facedetection` (veya istediğin isim)
4. Description: "Advanced face recognition system with emotion detection"
5. Public veya Private seç
6. **"Initialize with README" seçme!** (zaten README var)
7. "Create repository" tıkla

### 2. Terminal'de Git Komutları

```bash
cd /Users/xenow/Desktop/facedetection

# Git başlat (eğer yoksa)
git init

# Tüm dosyaları ekle
git add .

# İlk commit
git commit -m "Initial commit: Face Recognition System v2.0"

# GitHub repo URL'ini ekle
git remote add origin https://github.com/xenowxw/facedetection.git

# Ana branch'i main yap
git branch -M main

# GitHub'a yükle
git push -u origin main
```

### 3. GitHub Repo URL'ini Bul

GitHub'da oluşturduğun repo sayfasında:
- Yeşil "Code" butonuna tıkla
- HTTPS URL'ini kopyala
- Yukarıdaki komutlarda `KULLANICI_ADI` yerine kendi kullanıcı adını yaz

## 📋 Yüklenen Dosyalar

✅ **Yüklenecek:**
- `main.py` - Ana uygulama
- `requirements.txt` - Bağımlılıklar
- `README.md` - Dokümantasyon
- `LICENSE` - Lisans
- `run.sh`, `run.command` - Çalıştırma scriptleri
- `.gitignore` - Git ignore dosyası
- Tüm yardımcı scriptler

❌ **Yüklenmeyecek (`.gitignore` sayesinde):**
- `faces/` - Yüz verileri (gizlilik)
- `trainer.yml` - Eğitilmiş model
- `venv/` - Virtual environment
- `__pycache__/` - Python cache

## 🎯 Sonraki Adımlar

1. **GitHub'a yükle** (yukarıdaki komutlar)
2. **Repo ayarları:**
   - Settings > Topics ekle: `face-recognition`, `opencv`, `python`, `ai`
   - About bölümüne açıklama ekle
3. **README'yi kontrol et:**
   - GitHub'da görüntüle
   - Gerekirse düzenle

## 💡 İpuçları

- **Stars:** Projeyi beğenirsen kendi repo'na star verebilirsin
- **Issues:** Sorun bildirmek için Issues kullan
- **Releases:** Yeni versiyonlar için Releases oluştur
- **Wiki:** Detaylı dokümantasyon için Wiki kullan

## 🔒 Gizlilik

- `faces/` klasörü **asla** GitHub'a yüklenmez
- Her kullanıcı kendi yüz verilerini lokal olarak saklar
- `.gitignore` sayesinde veriler korunur

---

**Hazır! GitHub'a yükleyebilirsin! 🚀**

