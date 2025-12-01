#!/bin/bash
# Trainer'ı sıfırla ve yeniden eğit
cd "$(dirname "$0")"

echo "🔄 Trainer sıfırlanıyor..."
rm -f trainer.yml

echo "✅ Trainer silindi"
echo ""
echo "Şimdi uygulamayı çalıştır ve yeni kişileri kaydet:"
echo "  ./run.sh"
echo ""
echo "Her yeni kişi için 'New Registration' seç ve farklı isimler ver."

