import chess
import subprocess
import random

ENGINE_EXE = "./engine"
GAMES_COUNT = 200  # Сколько партий движок сыграет сам с собой за один запуск
OUT_PGN = "self_play_games.pgn"

def play_self_game(game_num):
    board = chess.Board()
    # Первые 4 полухода делаем случайными (из легальных), чтобы партии не повторялись
    for _ in range(4):
        legal = list(board.legal_moves)
        if not legal: break
        board.push(random.choice(legal))

    moves_history = [m.uci() for m in board.move_stack]

    while not board.is_game_over() and len(moves_history) < 160:
        proc = subprocess.Popen([ENGINE_EXE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        cmd = f"position startpos moves {' '.join(moves_history)}\ngo\n"
        proc.stdin.write(cmd)
        proc.stdin.flush()

        best_move = None
        while True:
            line = proc.stdout.readline().strip()
            if line.startswith("bestmove"):
                best_move = line.split()[1]
                break
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        proc.terminate()

        if not best_move or best_move == "0000":
            break
        board.push_uci(best_move)
        moves_history.append(best_move)

    res = board.result()
    print(f"[Self-Play {game_num}/{GAMES_COUNT}] Ходов: {len(moves_history)} | Результат: {res}")
    return f'[Event "Self-Play"]\n[Result "{res}"]\n\n' + " ".join(moves_history) + f" {res}\n\n"

if __name__ == "__main__":
    with open(OUT_PGN, "w", encoding="utf-8") as f:
        for i in range(1, GAMES_COUNT + 1):
            f.write(play_self_game(i))
    print(f"[ГОТОВО!] Партии самого с собой сохранены в {OUT_PGN}")
