# 📝 GitHub'da Repo Oluşturma Adımları

## 🚀 Hızlı Adımlar

### 1. GitHub'a Git
https://github.com/new adresine git

### 2. Repo Bilgilerini Doldur

**Repository name:** `facedetection`

**Description (opsiyonel):**
```
Advanced face recognition system with emotion detection, hand tracking, and sci-fi UI
```

**Visibility:**
- ✅ Public (herkes görebilir)
- 🔒 Private (sadece sen görebilirsin)

**ÖNEMLİ:**
- ❌ "Add a README file" seçme (zaten var)
- ❌ "Add .gitignore" seçme (zaten var)
- ❌ "Choose a license" seçme (zaten var)

### 3. Create Repository
Yeşil "Create repository" butonuna tıkla

### 4. Sonra Terminal'de

Repo oluşturduktan sonra terminal'de:

```bash
cd /Users/xenow/Desktop/facedetection
./deploy_to_github.sh
```

Veya manuel:

```bash
git init
git add .
git commit -m "Initial commit: Face Recognition System v2.0"
git remote add origin https://github.com/xenowxw/facedetection.git
git branch -M main
git push -u origin main
```

## ✅ Kontrol

Repo oluşturduktan sonra bu URL'yi aç:
https://github.com/xenowxw/facedetection

Eğer sayfa açılıyorsa, repo hazır demektir!

## 🔧 Sorun Giderme

### "Repository not found" hatası
- Repo oluşturulmamış demektir
- Yukarıdaki adımları takip et

### "Permission denied" hatası
- GitHub'a login ol
- SSH key ekle veya HTTPS ile devam et

### "Remote already exists" hatası
```bash
git remote remove origin
git remote add origin https://github.com/xenowxw/facedetection.git
```

