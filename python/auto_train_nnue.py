import os
import io
import time
import struct
import random
import requests
import chess
import chess.pgn
import chess.engine
import numpy as np
from concurrent.futures import ThreadPoolExecutor

# === НАСТРОЙКИ ДИСТИЛЛЯЦИИ NNUE ===
SF_PATH = "/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else "stockfish"
MAX_POSITIONS = 250000
SF_NODES = 1500         # Быстрая точная оценка каждой позиции через Stockfish
OUT_NNUE = "custom_net.nnue"
EPOCHS = 30
BATCH_SIZE = 512
LR = 0.003
# ================================

INPUT_SIZE = 768
HIDDEN_SIZE = 256

PIECE_TO_IDX = {
    (chess.PAWN, chess.WHITE): 0, (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2, (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4, (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6, (chess.KNIGHT, chess.BLACK): 7,
   GM_PLAYERS = ["DrNykterstein", "Hikaru", "Firouzja2003", "DanielNaroditsky", "FairChess_on_YouTube"]

def collect_fens():
    print("[1/4] Собираю позиции из Self-Play и партий супергроссмейстеров (Lichess API)...")
    fens = []

    # 1. Забираем позиции из твоей накопительной базы Self-Play (до 150 000)
    if os.path.exists("self_play_games.pgn"):
        with open("self_play_games.pgn", "r", encoding="utf-8", errors="ignore") as f:
            while len(fens) < 150000:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                board = game.board()
                for ply, move in enumerate(game.mainline_moves()):
                    board.push(move)
                    if ply >= 6 and not board.is_check() and random.random() < 0.65:
                        fens.append(board.fen())
                        if len(fens) >= 150000:
                            break
    print(f"    [+] Из self_play_games.pgn взято: {len(fens):,} позиций")

    # 2. Добавляем до 100 000 позиций из партий топ-гроссмейстеров с Lichess
    gm_count = 0
    for player in GM_PLAYERS:
        if len(fens) >= MAX_POSITIONS:
            break
        try:
            url = f"https://lichess.org{player}?max=250&perfType=blitz,rapid&pgnInJson=false"
            resp = requests.get(url, headers={"Accept": "application/x-chess-pgn"}, timeout=20)
            if resp.status_code == 200:
                pgn_io = io.StringIO(resp.text)
                while len(fens) < MAX_POSITIONS:
                    game = chess.pgn.read_game(pgn_io)
                    if game is None:
                        break
                    board = game.board()
                    for ply, move in enumerate(game.mainline_moves()):
                        board.push(move)
                        if ply >= 6 and not board.is_check() and random.random() < 0.7:
                            fens.append(board.fen())
                            gm_count += 1
                            if len(fens) >= MAX_POSITIONS:
                                break
        except Exception as e:
            print(f"    [!] Пропуск {player}: {e}")

    print(f"    [+] Из партий супергроссмейстеров добавлено: {gm_count:,} | Всего: {len(fens):,}")
    random.shuffle(fens)
    return fens
    (chess.BISHOP, chess.BLACK): 8, (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10, (chess.KING, chess.BLACK): 11
}

def collect_fens():
    print("[1/4] Собираю уникальные позиции из накопленных партий...")
    fens = []
    if os.path.exists("self_play_games.pgn"):
        with open("self_play_games.pgn", "r", encoding="utf-8", errors="ignore") as f:
            while len(fens) < MAX_POSITIONS:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                board = game.board()
                for ply, move in enumerate(game.mainline_moves()):
                    board.push(move)
                    if ply >= 6 and not board.is_check() and random.random() < 0.65:
                        fens.append(board.fen())
                        if len(fens) >= MAX_POSITIONS:
                            break
    print(f"    [+] Собрано {len(fens):,} позиций из self_play_games.pgn")
    return fens

def label_chunk(chunk):
    X_w, X_b, Y = [], [], []
    if not os.path.exists(SF_PATH):
        return X_w, X_b, Y

    eng = chess.engine.SimpleEngine.popen_uci(SF_PATH)
    limit = chess.engine.Limit(nodes=SF_NODES)

    for fen in chunk:
        board = chess.Board(fen)
        try:
            info = eng.analyse(board, limit)
            score = info["score"].relative.score(mate_score=2000)
            if score is None:
                continue
        except Exception:
            continue

        # Переводим оценку Stockfish в диапазон [-1, 1] через сигмоиду
        target = np.tanh(score / 400.0)

        feats_w, feats_b = [], []
        for sq, piece in board.piece_map().items():
            sq_cpp = sq ^ 56
            pw = PIECE_TO_IDX[(piece.piece_type, piece.color)]
            pb = PIECE_TO_IDX[(piece.piece_type, not piece.color)]
            feats_w.append(pw * 64 + sq_cpp)
            feats_b.append(pb * 64 + (sq_cpp ^ 56))

        if board.turn == chess.WHITE:
            X_w.append(feats_w)
            X_b.append(feats_b)
        else:
            X_w.append(feats_b)
            X_b.append(feats_w)
        Y.append(target)

    eng.quit()
    return X_w, X_b, Y

def train_and_export(X_w, X_b, Y):
    n = len(Y)
    if n == 0:
        print("[-] Нет размеченных позиций.")
        return

    print(f"\n[3/4] Обучаю NNUE на {n:,} позициях (дистилляция Stockfish, {EPOCHS} эпох)...")
    rng = np.random.default_rng(42)
    W1 = rng.normal(0, 0.05, (INPUT_SIZE, HIDDEN_SIZE)).astype(np.float32)
    B1 = np.zeros(HIDDEN_SIZE, dtype=np.float32)
    W2 = rng.normal(0, 0.05, (HIDDEN_SIZE * 2,)).astype(np.float32)
    B2 = np.float32(0.0)

    indices = np.arange(n)
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        rng.shuffle(indices)
        total_loss = 0.0
        batches = max(1, n // BATCH_SIZE)

        for start in range(0, batches * BATCH_SIZE, BATCH_SIZE):
            b_idx = indices[start:start + BATCH_SIZE]
            in_us = np.zeros((len(b_idx), INPUT_SIZE), dtype=np.float32)
            in_them = np.zeros((len(b_idx), INPUT_SIZE), dtype=np.float32)
            for i, idx in enumerate(b_idx):
                in_us[i, X_w[idx]] = 1.0
                in_them[i, X_b[idx]] = 1.0

            y_true = Y[b_idx]
            h_us_raw = in_us @ W1 + B1
            h_them_raw = in_them @ W1 + B1
            h_us = np.clip(h_us_raw, 0.0, 1.0)
            h_them = np.clip(h_them_raw, 0.0, 1.0)

            h_cat = np.concatenate([h_us, h_them], axis=1)
            pred = np.tanh(h_cat @ W2 + B2)

            diff = pred - y_true
            total_loss += np.mean(diff ** 2)

            d_out = (2.0 * diff * (1.0 - pred ** 2)) / len(b_idx)
            d_W2 = h_cat.T @ d_out
            d_B2 = np.sum(d_out)

            d_h_cat = np.outer(d_out, W2)
            d_h_us = d_h_cat[:, :HIDDEN_SIZE] * ((h_us_raw > 0.0) & (h_us_raw < 1.0))
            d_h_them = d_h_cat[:, HIDDEN_SIZE:] * ((h_them_raw > 0.0) & (h_them_raw < 1.0))

            d_W1 = in_us.T @ d_h_us + in_them.T @ d_h_them
            d_B1 = np.sum(d_h_us + d_h_them, axis=0)

            W1 -= LR * d_W1
            B1 -= LR * d_B1
            W2 -= LR * d_W2
            B2 -= LR * d_B2

        if epoch % 5 == 0 or epoch == 1:
            print(f"    Эпоха {epoch}/{EPOCHS} | Ошибка (Loss): {total_loss / batches:.5f} | Время: {time.time() - t0:.1f}с")

    print(f"\n[4/4] Сохраняю дистиллированные веса в {OUT_NNUE}...")
    W1_q = np.clip(np.round(W1 * 127.0), -32000, 32000).astype(np.int16)
    B1_q = np.clip(np.round(B1 * 127.0), -32000, 32000).astype(np.int16)
    W2_q = np.clip(np.round(W2 * 400.0), -32000, 32000).astype(np.int16)
    B2_q = np.int32(np.round(B2 * 400.0 * 64.0))

    with open(OUT_NNUE, "wb") as f:
        f.write(W1_q.tobytes())
        f.write(B1_q.tobytes())
        f.write(W2_q.tobytes())
        f.write(struct.pack("<i", B2_q))
    print(f"[ГОТОВО!] Файл '{OUT_NNUE}' обучен по оценкам Stockfish на {n:,} позициях!")

if __name__ == "__main__":
    all_fens = collect_fens()
    if all_fens:
        print("[2/4] Размечаю позиции через Stockfish в 2 потока...")
        mid = len(all_fens) // 2
        with ThreadPoolExecutor(max_workers=2) as ex:
            r1 = ex.submit(label_chunk, all_fens[:mid])
            r2 = ex.submit(label_chunk, all_fens[mid:])
            xw1, xb1, y1 = r1.result()
            xw2, xb2, y2 = r2.result()
        train_and_export(xw1 + xw2, xb1 + xb2, np.array(y1 + y2, dtype=np.float32))
