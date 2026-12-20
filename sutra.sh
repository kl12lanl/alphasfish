#!/usr/bin/env bash
set -euo pipefail

echo "=================================================="
echo "  AlphaFish v2.0 — Стартовый скрипт (sutra.sh)"
echo "=================================================="

if [ -d ".git" ]; then
    echo "[1/4] Обновляем репозиторий из Git..."
    git pull --rebase || true
fi

echo "[2/4] Компилируем Rust-ядро с нативными инструкциями CPU (AVX2)..."
RUSTFLAGS="-C target-cpu=native -C opt-level=3" cargo build --release
cp target/release/custom_fish_rust ./alphafish_bin
chmod +x ./alphafish_bin

echo "[3/4] Проверяем файлы нейросети и дебютной книги..."
if [ -f "custom_net.nnue" ]; then
    echo "  [OK] Найдена нейросеть custom_net.nnue ($(stat -c%s custom_net.nnue 2>/dev/null || wc -c < custom_net.nnue) байт)"
else
    echo "  [WARN] Файл custom_net.nnue не найден, будет использована базовая оценка HCE."
fi

if [ -f "book.bin" ]; then
    echo "  [OK] Найдена дебютная книга book.bin"
fi

echo "[4/4] Контрольный прогон UCI (глубина 10)..."
printf "uci\nsetoption name Hash value 128\nsetoption name OwnBook value true\nsetoption name SyzygyEnabled value true\nisready\nposition startpos\ngo depth 10\nquit\n" | ./alphafish_bin | grep -E "id name|readyok|info depth 10|bestmove"

echo "=================================================="
echo "  Движок ./alphafish_bin полностью готов к бою!"
echo "=================================================="
