import chess
import chess.pgn
import subprocess
import random
import os
from concurrent.futures import ThreadPoolExecutor

GAMES_PER_WORKER = 200
OUT_PGN = "self_play_games.pgn"

def run_worker(worker_name, exe_path):
    if not os.path.exists(exe_path):
        print(f"[{worker_name}] Файл {exe_path} не найден, пропускаю поток.")
        return []

    proc = subprocess.Popen([exe_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    games_pgn = []

    for game_num in range(1, GAMES_PER_WORKER + 1):
        proc.stdin.write("ucinewgame\n")
        proc.stdin.flush()

        board = chess.Board()
        for _ in range(4):
            legal = list(board.legal_moves)
            if not legal:
                break
            board.push(random.choice(legal))

        moves_history = [m.uci() for m in board.move_stack]

        while not board.is_game_over() and len(moves_history) < 180:
            cmd = f"position startpos moves {' '.join(moves_history)}\ngo\n" if moves_history else "position startpos\ngo\n"
            proc.stdin.write(cmd)
            proc.stdin.flush()

            best_move = None
            while True:
                line = proc.stdout.readline().strip()
                if line.startswith("bestmove"):
                    best_move = line.split()[1]
                    break

            if not best_move or best_move == "0000":
                break
            board.push_uci(best_move)
            moves_history.append(best_move)

        res = board.result()
        if game_num % 20 == 0 or game_num == 1:
            print(f"[{worker_name} {game_num}/{GAMES_PER_WORKER}] Ходов: {len(moves_history)} | Итог: {res}")

        if res != "*":
            game = chess.pgn.Game.from_board(board)
            game.headers["Event"] = f"Self-Play {worker_name}"
            game.headers["White"] = worker_name
            game.headers["Black"] = worker_name
            game.headers["Result"] = res
            games_pgn.append(str(game) + "\n\n")

    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.terminate()
    print(f"[{worker_name}] Завершено! Собрано результативных партий: {len(games_pgn)}")
    return games_pgn

if __name__ == "__main__":
    print("[*] Запускаю параллельный Self-Play (Rust + C++) на 2 ядрах...")
    with ThreadPoolExecutor(max_workers=2) as executor:
        fut_rust = executor.submit(run_worker, "CustomFishRust", "./engine_rust")
        fut_cpp = executor.submit(run_worker, "CustomFishCpp", "./engine_cpp")

        all_games = fut_rust.result() + fut_cpp.result()

    with open(OUT_PGN, "a", encoding="utf-8") as f:
        for g in all_games:
            f.write(g)

    with open(OUT_PGN, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    games_list = content.strip().split("\n\n[Event ")
    if len(games_list) > 15000:
        kept = games_list[-15000:]
        rebuilt = "[Event " + "\n\n[Event ".join(kept) + "\n\n"
        with open(OUT_PGN, "w", encoding="utf-8") as f:
            f.write(rebuilt)
        print("[Очистка] База обрезана до 15 000 самых свежих партий!")

    print(f"[ГОТОВО!] Добавлено {len(all_games)} новых партий в {OUT_PGN}")
