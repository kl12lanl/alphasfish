import requests
import chess
import chess.pgn
import numpy as np
import struct
import io
import time

# === НАСТРОЙКИ ===
GM_USERS = [
    "DrNykterstein",  # Магнус Карлсен
    "Hikaru",         # Хикару Накамура
    "alireza2003",    # Алиреза Фирузджа
    "Danya",          # Даниэль Народицкий
    "nihalsarin2004", # Нихал Сарин
    "Penguingim1",    # Эндрю Танг
    "LyonBeast",      # Максим Вашье-Лаграв
    "AnishGiri"       # Аниш Гири
]
GAMES_PER_GM = 1500     # По 1500 партий с каждого (итого до 12 000 партий)
MAX_POSITIONS = 150000  # Сколько позиций собрать для обучения
OUT_NNUE = "custom_net.nnue"
EPOCHS = 15
BATCH_SIZE = 256
LR = 0.002
# =================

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

def download_and_extract():
    print("[1/3] Скачиваю партии супергроссмейстеров с Lichess API...")
    X_w, X_b, Y = [], [], []
    headers = {"User-Agent": "CustomFishNNUE/1.0 (://github.com)"}

    for gm in GM_USERS:
        if len(Y) >= MAX_POSITIONS:
            break
        print(f" -> Загрузка партий гроссмейстера {gm}...")
        url = f"https://lichess.org{gm}?max={GAMES_PER_GM}&rated=true&perfType=blitz,rapid&clocks=false&evals=false"
        
        try:
            resp = requests.get(url, headers=headers, timeout=60)
            if resp.status_code != 200:
                print(f"    [!] Lichess вернул код {resp.status_code} для {gm}, пропускаю.")
                time.sleep(5)
                continue
        except Exception as e:
            print(f"    [!] Ошибка сети для {gm}: {e}")
            continue

        pgn_io = io.StringIO(resp.text)
        games_parsed = 0

        while len(Y) < MAX_POSITIONS:
            game = chess.pgn.read_game(pgn_io)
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
                if ply < 8 or ply % 3 != 0 or board.is_check():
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

                if len(Y) >= MAX_POSITIONS:
                    break
            games_parsed += 1

        print(f"    [+] Обработано {games_parsed} партий | Всего позиций в базе: {len(Y):,}")
        time.sleep(3) # Пауза 3 секунды, чтобы не превысить лимиты API Lichess

    return X_w, X_b, np.array(Y, dtype=np.float32)

def train_and_export(X_w, X_b, Y):
    if len(Y) == 0:
        print("[-] Не удалось собрать позиции. Проверь доступность Lichess API.")
        return

    print(f"\n[2/3] Обучаю нейросеть NNUE на {len(Y):,} позициях...")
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

        for start in range(0, n - BATCH_SIZE, BATCH_SIZE):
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

        print(f"    Эпоха {epoch}/{EPOCHS} | Ошибка (Loss): {total_loss / (n // BATCH_SIZE):.4f} | Время: {time.time() - t0:.1f}с")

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

    print(f"[ГОТОВО!] Файл '{OUT_NNUE}' создан!")

if __name__ == "__main__":
    Xw, Xb, Y_data = download_and_extract()
    train_and_export(Xw, Xb, Y_data)
