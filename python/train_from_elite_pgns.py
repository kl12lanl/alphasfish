import os
import glob
import struct
import subprocess
import numpy as np
import chess
import chess.pgn

HIDDEN_SIZE = 256
QA = 127
QB = 64
SCALE = 400.0

def extract_and_relabel_pgns(engine_bin="./alphafish_bin", max_positions=60000):
    files = [
        p for p in glob.glob("*.pgn") + glob.glob("**/*.pgn", recursive=True)
        if os.path.basename(p) != "self_play_games.pgn" and os.path.getsize(p) > 0
    ]
    if not files:
        print("[NNUE TRAINER] Элитные PGN-файлы не найдены.")
        return []

    proc = subprocess.Popen(
        [engine_bin],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    proc.stdin.write("uci\nsetoption name Hash value 128\nsetoption name OwnBook value false\nisready\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line or line.strip() == "readyok":
            break

    samples = []
    for path in files:
        print(f"[NNUE TRAINER] Извлекаем позиции из {path}...")
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            while len(samples) < max_positions:
                try:
                    game = chess.pgn.read_game(f)
                except Exception:
                    continue
                if game is None:
                    break
                res = game.headers.get("Result", "*")
                if res not in ("1-0", "0-1", "1/2-1/2"):
                    continue

                board = game.board()
                for ply, mv in enumerate(game.mainline_moves()):
                    is_cap = board.is_capture(mv)
                    board.push(mv)
                    if ply < 14 or ply > 110 or is_cap or board.is_check():
                        continue
                    if ply % 3 != 0:
                        continue

                    fen = board.fen()
                    proc.stdin.write(f"position fen {fen}\ngo nodes 6000\n")
                    proc.stdin.flush()

                    cp_score = 0
                    while True:
                        out = proc.stdout.readline()
                        if not out:
                            break
                        out = out.strip()
                        if "score cp " in out:
                            parts = out.split()
                            idx = parts.index("cp")
                            cp_score = int(parts[idx + 1])
                        elif out.startswith("bestmove "):
                            break

                    if abs(cp_score) < 2200:
                        samples.append((board.copy(), cp_score))
                    if len(samples) >= max_positions:
                        break
                    if len(samples) % 2500 == 0 and len(samples) > 0:
                        print(f"  -> Размечено позиций на глубине 6k узлов: {len(samples)}/{max_positions}")

    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.wait()
    return samples

if __name__ == "__main__":
    print("[NNUE TRAINER] Готов к переразметке элитных партий Askolsky6_Artemy_201 + RaspFish.")
