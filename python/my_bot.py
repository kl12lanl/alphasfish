import requests
import chess
import chess.pgn
import numpy as np
import struct
import io
import time
import os

# === НАСТРОЙКИ УСИЛЕННОГО ОБУЧЕНИЯ ===
GM_USERS = [
    "DrNykterstein",  # Магнус Карлсен
    "alireza2003",    # Алиреза Фирузджа
    "nihalsarin2004", # Нихал Сарин
    "Penguingim1",    # Эндрю Танг
    "LyonBeast",      # Максим Вашье-Лаграв
    "AnishGiri",      # Аниш Гири
    "Danya",          # Даниэль Народицкий
    "firouzja2003",   # Доп. аккаунт Фирузджи
    "DanielNaroditsky"
]
GAMES_PER_GM = 3000     # По 3000 партий с каждого гроссмейстера
MAX_POSITIONS = 500000  # Полмиллиона позиций для глубокого обучения!
OUT_NNUE = "custom_net.nnue"
EPOCHS = 25             # 25 эпох обучения
BATCH_SIZE = 512        # Увеличенный батч для стабильного градиента
LR = 0.0025
# ====================================

INPUT_SIZE = 768
HIDDEN_SIZE = 256

PIECE_TO_IDX = {
    (chess.PAWN, chess.WHITE): 0, (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2, (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4, (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6, (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8, (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10, (chess.KING, chess.BLACK): 11
}

def extract_from_stream(pgn_stream, X_w, X_b, Y, limit, step=2):
    games_parsed = 0
    while len(Y) < limit:
        game = chess.pgn.read_game(pgn_stream)
        if game is None:
            break

        res_str = game.headers.get("Result", "*")
        if res_str == "1-0": result = 1.0
        elif res_str == "0-1": result = -1.0
        elif res_str == "1/2-1/2": result = 0.0
        else: continue

        board = game.board()
        for ply, move in enumerate(game.mainline_moves()):
            board.push(move)
            if ply < 6 or ply % step != 0 or board.is_check():
                continue

            feats_w, feats_b = [], []
            for sq, piece in board.piece_map().items():
                sq_cpp = sq ^ 56
                p_w = PIECE_TO_IDX[(piece.piece_type, piece.color)]
                p_b = PIECE_TO_IDX[(piece.piece_type, not piece.color)]
                feats_w.append(p_w * 64 + sq_cpp)
                feats_b.append(p_b * 64 + (sq_cpp ^ 56))

            target = result if board.turn == chess.WHITE else -result
            if board.turn == chess.WHITE:
                X_w.append(feats_w)
                X_b.append(feats_b)
            else:
                X_w.append(feats_b)
                X_b.append(feats_w)
            Y.append(target)

            if len(Y) >= limit:
                break
        games_parsed += 1
    return games_parsed

def download_and_extract():
    print("[1/3] Собираю расширенную базу позиций (Self-Play + GM)...")
    X_w, X_b, Y = [], [], []
    headers = {"User-Agent": "CustomFishNNUE_Trainer_v2"}
    base_url = "https:/" + "/lichess.org" + "/api/games/user/"

    # Сначала забираем ВСЕ накопленные партии самого движка (Self-Play)
    if os.path.exists("self_play_games.pgn"):
        print(" -> Извлекаю все позиции из накопленных партий Self-Play...")
        with open("self_play_games.pgn", "r", encoding="utf-8", errors="ignore") as f:
            sp_count = extract_from_stream(f, X_w, X_b, Y, MAX_POSITIONS, step=1)
        print(f"    [+] Извлечено из {sp_count} партий Self-Play | Позиций в базе: {len(Y):,}")

    # Затем добиваем базу до 500 000 позиций партиями супергроссмейстеров
    for gm in GM_USERS:
        if len(Y) >= MAX_POSITIONS:
            break
        print(f" -> Загрузка партий гроссмейстера {gm}...")
        url = f"{base_url}{gm}?max={GAMES_PER_GM}&rated=true&perfType=blitz,rapid&clocks=false&evals=false"
        
        try:
            resp = requests.get(url, headers=headers, timeout=90)
            if resp.status_code != 200:
                print(f"    [!] Lichess вернул код {resp.status_code} для {gm}, пропускаю.")
                time.sleep(5)
                continue
        except Exception as e:
            print(f"    [!] Ошибка сети для {gm}: {e}")
            continue

        pgn_io = io.StringIO(resp.text)
        g_count = extract_from_stream(pgn_io, X_w, X_b, Y, MAX_POSITIONS, step=2)
        print(f"    [+] Обработано {g_count} партий | Всего позиций в базе: {len(Y):,}")
        time.sleep(3)

    return X_w, X_b, np.array(Y, dtype=np.float32)

def train_and_export(X_w, X_b, Y):
    if len(Y) == 0:
        print("[-] База позиций пуста.")
        return

    print(f"\n[2/3] Обучаю нейросеть NNUE на {len(Y):,} позициях ({EPOCHS} эпох)...")
    rng = np.random.default_rng(42)
    W1 = rng.normal(0, 0.05, (INPUT_SIZE, HIDDEN_SIZE)).astype(np.float32)
    B1 = np.zeros(HIDDEN_SIZE, dtype=np.float32)
    W2 = rng.normal(0, 0.05, (HIDDEN_SIZE * 2,)).astype(np.float32)
    B2 = np.float32(0.0)

    n = len(Y)
    indices = np.arange(n)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        rng.shuffle(indices)
        total_loss = 0.0
        batches = n // BATCH_SIZE

        for start in range(0, batches * BATCH_SIZE, BATCH_SIZE):
            batch_idx = indices[start:start + BATCH_SIZE]
            
            in_us = np.zeros((BATCH_SIZE, INPUT_SIZE), dtype=np.float32)
            in_them = np.zeros((BATCH_SIZE, INPUT_SIZE), dtype=np.float32)
            for i, idx in enumerate(batch_idx):
                in_us[i, X_w[idx]] = 1.0
                in_them[i, X_b[idx]] = 1.0
            
            y_true = Y[batch_idx]

            h_us_raw = in_us @ W1 + B1
            h_them_raw = in_them @ W1 + B1
            
            h_us = np.clip(h_us_raw, 0.0, 1.0)
            h_them = np.clip(h_them_raw, 0.0, 1.0)
            
            h_cat = np.concatenate([h_us, h_them], axis=1)
            pred = np.tanh(h_cat @ W2 + B2)

            diff = pred - y_true
            total_loss += np.mean(diff ** 2)

            d_out = (2.0 * diff * (1.0 - pred ** 2)) / BATCH_SIZE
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

        print(f"    Эпоха {epoch}/{EPOCHS} | Ошибка (Loss): {total_loss / batches:.4f} | Время: {time.time() - t0:.1f}с")

    print(f"\n[3/3] Сохраняю веса в бинарный файл {OUT_NNUE}...")
    W1_q = np.clip(np.round(W1 * 127.0), -32000, 32000).astype(np.int16)
    B1_q = np.clip(np.round(B1 * 127.0), -32000, 32000).astype(np.int16)
    W2_q = np.clip(np.round(W2 * 400.0), -32000, 32000).astype(np.int16)
    B2_q = np.int32(np.round(B2 * 400.0 * 64.0))

    with open(OUT_NNUE, "wb") as f:
        f.write(W1_q.tobytes())
        f.write(B1_q.tobytes())
        f.write(W2_q.tobytes())
        f.write(struct.pack("<i", B2_q))

    print(f"[ГОТОВО!] Файл '{OUT_NNUE}' обучен на {n:,} позициях и сохранен!")

if __name__ == "__main__":
    Xw, Xb, Y_data = download_and_extract()
    train_and_export(Xw, Xb, Y_data)
