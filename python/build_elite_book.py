import os
import glob
import struct
import chess
import chess.pgn
import chess.polyglot
from collections import defaultdict

TARGET_BOTS = {
    "askolsky6_artemy_201",
    "raspfish",
    "darkonbot",
    "torombot",
    "reality_bot",
    "causasui-bot",
}

MAX_BOOK_PLIES = 22
MIN_GAMES_TO_INCLUDE = 2


def parse_pgn_files(pgn_patterns, out_book="book.bin"):
    # weights[zobrist_key][move_uci] = accumulated_weight
    book_stats = defaultdict(lambda: defaultdict(int))
    games_processed = 0
    games_accepted = 0

    files = []
    for pat in pgn_patterns:
        files.extend(glob.glob(pat, recursive=True))
    files = sorted(set(files))

    if not files:
        print("[BOOK BUILDER] PGN-файлы не найдены, создаём базовую книгу из эталонных дебютов.")
        create_fallback_book(out_book)
        return

    print(f"[BOOK BUILDER] Найдено PGN-файлов: {len(files)}")

    for path in files:
        if os.path.basename(path) == "self_play_games.pgn":
            # Пропускаем сырой self-play, берём только элитные турнирные PGN
            continue
        print(f"  -> Читаем {path}...")
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            while True:
                try:
                    game = chess.pgn.read_game(f)
                except Exception:
                    continue
                if game is None:
                    break

                games_processed += 1
                white = game.headers.get("White", "").strip().lower()
                black = game.headers.get("Black", "").strip().lower()
                result = game.headers.get("Result", "*").strip()
                term = game.headers.get("Termination", "").strip().lower()

                if result not in ("1-0", "0-1", "1/2-1/2"):
                    continue

                # Определяем, играл ли один из наших целевых 3000+ ботов и не проиграл ли он
                white_is_target = white in TARGET_BOTS
                black_is_target = black in TARGET_BOTS

                use_white = False
                use_black = False
                weight_w = 1
                weight_b = 1

                if white_is_target:
                    if result == "1-0" and "time forfeit" not in term:
                        use_white = True
                        weight_w = 4
                    elif result == "1/2-1/2":
                        use_white = True
                        weight_w = 2

                if black_is_target:
                    if result == "0-1" and "time forfeit" not in term:
                        use_black = True
                        weight_b = 4
                    elif result == "1/2-1/2":
                        use_black = True
                        weight_b = 2

                # Если ни один из целевых ников не совпал, берём все партии с рейтингом 2900+
                if not white_is_target and not black_is_target:
                    try:
                        w_elo = int(game.headers.get("WhiteElo", "0"))
                        b_elo = int(game.headers.get("BlackElo", "0"))
                        if w_elo >= 2900 and result in ("1-0", "1/2-1/2"):
                            use_white = True
                            weight_w = 2 if result == "1-0" else 1
                        if b_elo >= 2900 and result in ("0-1", "1/2-1/2"):
                            use_black = True
                            weight_b = 2 if result == "0-1" else 1
                    except ValueError:
                        pass

                if not use_white and not use_black:
                    continue

                games_accepted += 1
                board = game.board()
                ply = 0

                for move in game.mainline_moves():
                    if ply >= MAX_BOOK_PLIES:
                        break
                    is_white_turn = (board.turn == chess.WHITE)
                    if (is_white_turn and use_white) or (not is_white_turn and use_black):
                        z_key = chess.polyglot.zobrist_hash(board)
                        w_add = weight_w if is_white_turn else weight_b
                        book_stats[z_key][move] += w_add
                    board.push(move)
                    ply += 1

    print(f"[BOOK BUILDER] Обработано партий: {games_processed} | Отобрано элитных: {games_accepted}")
    write_polyglot_bin(book_stats, out_book)


def encode_polyglot_move(move: chess.Move) -> int:
    to_sq = move.to_square
    from_sq = move.from_square
    promo = 0
    if move.promotion:
        promo_map = {
            chess.KNIGHT: 1,
            chess.BISHOP: 2,
            chess.ROOK: 3,
            chess.QUEEN: 4,
        }
        promo = promo_map.get(move.promotion, 0)

    # Коррекция рокировки под стандарт Polyglot (король бьёт свою ладью)
    if from_sq == chess.E1 and to_sq == chess.G1:
        to_sq = chess.H1
    elif from_sq == chess.E1 and to_sq == chess.C1:
        to_sq = chess.A1
    elif from_sq == chess.E8 and to_sq == chess.G8:
        to_sq = chess.H8
    elif from_sq == chess.E8 and to_sq == chess.C8:
        to_sq = chess.A8

    return (
        (to_sq & 7)
        | (((to_sq >> 3) & 7) << 3)
        | ((from_sq & 7) << 6)
        | (((from_sq >> 3) & 7) << 9)
        | ((promo & 7) << 12)
    )


def write_polyglot_bin(book_stats, out_book):
    entries = []
    for z_key, moves_dict in book_stats.items():
        max_w = max(moves_dict.values())
        if max_w < MIN_GAMES_TO_INCLUDE and len(book_stats) > 100:
            continue
        for move, raw_w in moves_dict.items():
            scaled_w = min(65535, max(1, int((raw_w / max_w) * 1000)))
            raw_mv = encode_polyglot_move(move)
            entries.append((z_key, raw_mv, scaled_w, 0))

    entries.sort(key=lambda x: (x[0], -x[2]))

    with open(out_book, "wb") as out_f:
        for z_key, raw_mv, weight, learn in entries:
            out_f.write(struct.pack(">QHHI", z_key, raw_mv, weight, learn))

    print(f"[BOOK BUILDER] Успешно записано {len(entries)} позиций в {out_book} ({os.path.getsize(out_book)} байт)")


def create_fallback_book(out_book):
    lines = [
        ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6", "e1g1", "f6e4"],
        ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6"],
        ["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "d7d5", "b1c3", "f8b4"],
        ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6", "g2g3", "f8b4"],
    ]
    stats = defaultdict(lambda: defaultdict(int))
    for line in lines:
        b = chess.Board()
        for uci in line:
            mv = chess.Move.from_uci(uci)
            stats[chess.polyglot.zobrist_hash(b)][mv] += 10
            b.push(mv)
    write_polyglot_bin(stats, out_book)


if __name__ == "__main__":
    parse_pgn_files(["*.pgn", "**/*.pgn"], out_book="book.bin")
