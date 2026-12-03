import chess
import chess.polyglot
import requests
import json
import threading
import subprocess

# === НАСТРОЙКИ ===
TOKEN = "lip_вставь_сюда_свой_токен"
BOOK_PATH = "custom_book.bin"
ENGINE_EXE = "engine.exe"
# =================

HEADERS = {"Authorization": f"Bearer {TOKEN}"}
API_URL = "https://lichess.org"  # Обязательно с /api на конце!

def get_best_move_hybrid(board, moves_list):
    # 1. Сначала проверяем дебютную книгу на Python
    try:
        with chess.polyglot.open_reader(BOOK_PATH) as reader:
            move = reader.weighted_choice(board).move
            print("[Книга дебютов] Мгновенный ход из теории")
            return move.uci()
    except (FileNotFoundError, IndexError):
        pass

    # 2. Если книги нет — запускаем C++ движок (4 млн узлов)
    proc = subprocess.Popen(
        [ENGINE_EXE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True
    )
    moves_str = " ".join(moves_list)
    cmd = f"position startpos moves {moves_str}\ngo\n" if moves_str else "position startpos\ngo\n"
    
    proc.stdin.write(cmd)
    proc.stdin.flush()

    best_move = None
    while True:
        line = proc.stdout.readline().strip()
        if line.startswith("info"):
            print(f"[C++ Движок] {line}")
        elif line.startswith("bestmove"):
            best_move = line.split()[1]
            break

    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.terminate()
    return best_move

# --- СЕТЕВАЯ ЧАСТЬ LICHESS ---
def upgrade_to_bot():
    res = requests.post(f"{API_URL}/bot/account/upgrade", headers=HEADERS)
    if res.status_code == 200:
        print("[+] Аккаунт переведен в статус BOT!")

def play_game(game_id, bot_id):
    print(f"[*] Старт партии: {game_id}")
    stream = requests.get(f"{API_URL}/bot/game/stream/{game_id}", headers=HEADERS, stream=True)
    board = chess.Board()
    bot_color = None

    for line in stream.iter_lines():
        if not line: continue
        data = json.loads(line.decode('utf-8'))
        
        if data['type'] == 'gameFull':
            bot_color = chess.WHITE if data['white'].get('id') == bot_id else chess.BLACK
            moves = data['state']['moves'].split()
        elif data['type'] == 'gameState':
            moves = data['moves'].split()
        else:
            continue

        board.reset()
        for m in moves:
            board.push_uci(m)

        if not board.is_game_over() and board.turn == bot_color:
            move_uci = get_best_move_hybrid(board, moves)
            if move_uci:
                requests.post(f"{API_URL}/bot/game/{game_id}/move/{move_uci}", headers=HEADERS)
                print(f"[{game_id}] Сделан ход: {move_uci}")

def run_bot():
    me = requests.get(f"{API_URL}/account", headers=HEADERS).json()
    if 'id' not in me:
        print("[-] Ошибка авторизации! Проверь токен.")
        return

    bot_id = me['id']
    if me.get('title') != 'BOT':
        upgrade_to_bot()
    print(f"[+] Гибридный бот {me['username']} (C++ + Python) запущен!")

    stream = requests.get(f"{API_URL}/stream/event", headers=HEADERS, stream=True)
    for line in stream.iter_lines():
        if not line: continue
        event = json.loads(line.decode('utf-8'))
        
        if event['type'] == 'challenge':
            ch_id = event['challenge']['id']
            if event['challenge']['variant']['key'] == 'standard':
                requests.post(f"{API_URL}/challenge/{ch_id}/accept", headers=HEADERS)
                print(f"[+] Принят вызов {ch_id}")
            else:
                requests.post(f"{API_URL}/challenge/{ch_id}/decline", headers=HEADERS)
                
        elif event['type'] == 'gameStart':
            game_id = event['game']['id']
            threading.Thread(target=play_game, args=(game_id, bot_id)).start()

if __name__ == "__main__":
    run_bot()
