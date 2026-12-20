#!/usr/bin/env bash
set -euo pipefail

GAMES="${1:-15000}"

echo "=================================================="
echo "  AlphaFish v2.0 — Тренировочный цикл (utro.sh)"
echo "  Цель: ${GAMES} партий Self-Play + обучение NNUE"
echo "=================================================="

if [ ! -f "./alphafish_bin" ]; then
    echo "[BUILD] Бинарник не найден, собираем через Makefile..."
    make build
fi

echo "[STEP 1] Генерация ${GAMES} партий в многопоточном режиме..."
./alphafish_bin selfplay "${GAMES}"

echo "[STEP 2] Обучение весов нейросети custom_net.nnue..."
./alphafish_bin train

echo "[STEP 3] Проверка скорости и оценки после обновления весов..."
printf "uci\nisready\nposition fen r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4\ngo movetime 250\nquit\n" | ./alphafish_bin | tail -n 5

echo "=================================================="
echo "  Утренний цикл обучения успешно завершён!"
echo "=================================================="
