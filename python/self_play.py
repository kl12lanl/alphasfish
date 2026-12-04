import chess
import chess.pgn
import subprocess
import random
import os

ENGINE_EXE = "./engine" if os.path.exists("./engine") else "engine.exe"
GAMES_COUNT = 200
OUT_PGN = "self_play_games.pgn"

def play_self_game(game_num, proc):
    proc.stdin.write("ucinewgame\n")
    proc.stdin.flush()

    board = chess.Board()
    # 4 случайных первых полухода для разнообразия дебютов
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
    print(f"[Self-Play {game_num}/{GAMES_COUNT}] Ходов: {len(moves_history)} | Итог: {res}")

    # Не сохраняем оборванные партии без результата ('*')
    if res == "*":
        return ""

    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = "Self-Play RL"
    game.headers["White"] = "CustomFishRustNNUE"
    game.headers["Black"] = "CustomFishRustNNUE"
    game.headers["Result"] = res
    return str(game) + "\n\n"

if __name__ == "__main__":
    proc = subprocess.Popen([ENGINE_EXE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    # Режим "a" (append) дописывает новые партии к старым поколениям
    with open(OUT_PGN, "a", encoding="utf-8") as f:
        for i in range(1, GAMES_COUNT + 1):
            pgn_str = play_self_game(i, proc)
            if pgn_str:
                f.write(pgn_str)
    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.terminate()
    print(f"[ГОТОВО!] Новое поколение партий добавлено в {OUT_PGN}")
