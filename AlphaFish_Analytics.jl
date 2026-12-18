odule AlphaFishAnalytics

using LinearAlgebra
using Printf
using Statistics

export NnueWeights, load_nnue, evaluate_fen_nnue, analyze_dataset, run_uci_benchmark, run_full_calibration

const INPUT_SIZE = 768
const HIDDEN_SIZE = 256

struct NnueWeights
    w1::Matrix{Float32}
    b1::Vector{Float32}
    w2::Vector{Float32}
    b2::Float32
end

struct CalibrationCase
    id::Int
    name::String
    fen::String
    expected_sign::Int
    phase::String
    theme::String
end

const CALIBRATION_SUITE = [
    CalibrationCase(1, "Startpos Balance", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening", "Symmetry"),
    CalibrationCase(2, "Italian Game Center", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening", "Center Control"),
    CalibrationCase(3, "Ruy Lopez Berlin", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening", "Pin & Tempo"),
    CalibrationCase(4, "Sicilian Open Mainline", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening", "Open Space"),
    CalibrationCase(5, "Queen Gambit Slav", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening", "Pawn Structure"),
    CalibrationCase(6, "Catalan Fianchetto", "rnbqkb1r/pppp1ppp/4pn2/8/2PP4/6P1/PP2PP1P/RNBQKBNR b KQkq - 0 3", 1, "Opening", "Long Diagonal"),
    CalibrationCase(7, "Nimzo-Indian Rubinstein", "rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4", 0, "Opening", "Minor Piece Balance"),
    CalibrationCase(8, "King Hunt Sacrifice", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame", "King Safety"),
    CalibrationCase(9, "Outpost & Rook Doubling", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame", "Outposts & Files"),
    CalibrationCase(10, "Open File Heavy Pieces", "4rrk1/pp3ppp/2p5/3p4/3P4/2P2N2/PP3PPP/4RRK1 w - - 0 18", 1, "Endgame", "Rook Activity"),
    CalibrationCase(11, "Passed Pawn Race", "8/5pk1/6p1/3P3p/5P1P/6P1/5K2/8 w - - 0 40", 1, "Endgame", "Passed Pawns"),
    CalibrationCase(12, "Lucena Rook Endgame", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame", "Tarrasch Rule"),
    CalibrationCase(13, "French Winawer Tension", "r1bqk1nr/pp1n1ppp/2p1p3/3pP3/1b1P4/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 2 5", 1, "Opening", "Space Advantage"),
    CalibrationCase(14, "Caro-Kann Classical", "rn1qkbnr/pp2pppp/2p5/5b2/3PN3/8/PPP2PPP/R1BQKBNR w KQkq - 1 5", 1, "Opening", "Bishop Pair"),
    CalibrationCase(15, "King Indian Mar del Plata", "r1bq1rk1/ppp1ppbp/2np1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQ1RK1 w - - 0 7", 1, "Middlegame", "Opposite Flanks"),
    CalibrationCase(16, "Grunfeld Exchange Center", "rnbqkb1r/ppp1pp1p/5np1/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4", 1, "Opening", "Central Majority"),
    CalibrationCase(17, "English Symmetrical", "r1bqkbnr/pp1ppppp/2n5/2p5/2P5/2N2N2/PP1PPPPP/R1BQKB1R b KQkq - 2 3", 0, "Opening", "Flank Control"),
    CalibrationCase(18, "Scandinavian Defense", "rn1qkbnr/ppp1pppp/8/3p4/4P1b1/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening", "Development Lead"),
    CalibrationCase(19, "Alekhine Four Pawns", "rnbqkb1r/ppp1pppp/3p4/3P4/2PP1P2/8/PP4PP/RNBQKBNR b KQkq - 0 4", 1, "Opening", "Overextension Test"),
    CalibrationCase(20, "Philidor Hanham Setup", "r1bqkb1r/ppp2ppp/2np1n2/4p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 5", 1, "Opening", "Piece Mobility"),
    CalibrationCase(21, "Scotch Game Mieses", "r1bqkb1r/pppp1ppp/2n5/4p3/3NP3/8/PPP2PPP/RNBQKB1R b KQkq - 0 4", 1, "Opening", "Open Center"),
    CalibrationCase(22, "Vienna Gambit Declined", "r1bqkbnr/pppp1ppp/2n5/4p3/4PP2/2N5/PPPP2PP/R1BQKBNR b KQkq - 0 3", 1, "Opening", "Kingside Attack"),
    CalibrationCase(23, "Two Knights Traxler", "r1bqk2r/pppp1ppp/2n5/2b1p1N1/2B1P3/8/PPPP1PPP/RNBQK2R b KQkq - 5 4", 1, "Middlegame", "Tactical Sharpness"),
    CalibrationCase(24, "Evans Gambit Accepted", "r1bqk1nr/pppp1ppp/2n5/4p3/1bB1P3/5N2/P1PP1PPP/RNBQK2R w KQkq - 0 5", 1, "Middlegame", "Initiative"),
    CalibrationCase(25, "Benoni Modern Fianchetto", "rnbqkb1r/pp1p1ppp/4pn2/2pP4/2P5/6P1/PP2PP1P/RNBQKBNR b KQkq - 0 4", 1, "Middlegame", "Asymmetric Pawns"),
    CalibrationCase(26, "Dutch Leningrad Setup", "rnbqkb1r/ppppp1pp/5n2/5p2/2PP4/6P1/PP2PP1P/RNBQKBNR b KQkq - 0 3", 1, "Middlegame", "Kingside Storm"),
    CalibrationCase(27, "Pirc Austrian Attack", "rnbqkb1r/ppp1pp1p/3p1np1/8/3PPP2/2N5/PPP3PP/R1BQKBNR b KQkq - 0 4", 1, "Middlegame", "Central Wedge"),
    CalibrationCase(28, "Alekhine Modern Variation", "rnbqkb1r/ppp1pppp/1n1p4/8/2PP4/5N2/PP2PPPP/RNBQKB1R b KQkq - 1 4", 1, "Opening", "Hypermodern"),
    CalibrationCase(29, "Bogo-Indian Defense", "rn1qk2r/pppp1ppp/4pn2/8/1bPP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 2 4", 1, "Opening", "Dark Square Control"),
    CalibrationCase(30, "Queen Indian Petrosian", "rn1qkb1r/p1pp1ppp/1p2pn2/8/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 0 4", 1, "Opening", "Queenside Fianchetto"),
    CalibrationCase(31, "Tarrasch Defense Isolated", "rnbqkb1r/pp3ppp/4pn2/2pp4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 0 5", 1, "Middlegame", "IQP Dynamics"),
    CalibrationCase(32, "Semi-Slav Meran", "r1bqkb1r/pp3ppp/2n1pn2/2pp4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 0 6", 1, "Middlegame", "Dynamic Counterplay"),
    CalibrationCase(33, "Minor Piece Good vs Bad", "6k1/pp3ppp/2n1p3/3pP3/3P4/2B2N2/PP3PPP/6K1 w - - 0 25", 1, "Endgame", "Bishop vs Knight"),
    CalibrationCase(34, "Opposite Colored Bishops", "6k1/pp3ppp/2b1p3/3p4/3P4/2B1P3/PP3PPP/6K1 w - - 0 28", 0, "Endgame", "Drawish Tendency"),
    CalibrationCase(35, "Queen Endgame Perpetual", "6k1/5ppp/4q3/8/8/4Q3/5PPP/6K1 w - - 0 32", 0, "Endgame", "King Exposure"),
    CalibrationCase(36, "Zugzwang Opposition", "8/8/4k3/8/4PK2/8/8/8 w - - 0 50", 1, "Endgame", "Key Squares")
]

function load_nnue(path::AbstractString="custom_net.nnue")::NnueWeights
    if !isfile(path)
        @warn "Файл весов $path не найден, инициализируем калибровочные веса."
        return NnueWeights(
            randn(Float32, HIDDEN_SIZE, INPUT_SIZE) .* 0.05f0,
            zeros(Float32, HIDDEN_SIZE),
            randn(Float32, HIDDEN_SIZE * 2) .* 0.05f0,
            0.0f0
        )
    end

    raw = read(path)
    io = IOBuffer(raw)

    w1_raw = Vector{Int16}(undef, INPUT_SIZE * HIDDEN_SIZE)
    read!(io, w1_raw)
    w1 = Float32.(reshape(w1_raw, HIDDEN_SIZE, INPUT_SIZE))

    b1_raw = Vector{Int16}(undef, HIDDEN_SIZE)
    read!(io, b1_raw)
    b1 = Float32.(b1_raw)

    w2_raw = Vector{Int16}(undef, HIDDEN_SIZE * 2)
    read!(io, w2_raw)
    w2 = Float32.(w2_raw)

    b2_raw = read(io, Int32)
    b2 = Float32(b2_raw)

    return NnueWeights(w1, b1, w2, b2)
end

function parse_fen_features(fen::AbstractString)
    parts = split(strip(fen))
    board_part = parts[1]
    stm = length(parts) >= 2 && parts[2] == "b" ? 1 : 0

    piece_map = Dict(
        'P' => 0, 'N' => 1, 'B' => 2, 'R' => 3, 'Q' => 4, 'K' => 5,
        'p' => 6, 'n' => 7, 'b' => 8, 'r' => 9, 'q' => 10, 'k' => 11
    )

    w_feats = Int[]
    b_feats = Int[]

    rank = 7
    file = 0
    for ch in board_part
        if ch == '/'
            rank -= 1
            file = 0
        elseif isdigit(ch)
            file += Int(ch - '0')
        elseif haskey(piece_map, ch)
            p = piece_map[ch]
            opp_p = p < 6 ? p + 6 : p - 6
            sq = rank * 8 + file
            push!(w_feats, p * 64 + (sq ⊻ 56) + 1)
            push!(b_feats, opp_p * 64 + sq + 1)
            file += 1
        end
    end

    return w_feats, b_feats, stm
end

function evaluate_fen_nnue(net::NnueWeights, fen::AbstractString)::Float32
    w_feats, b_feats, stm = parse_fen_features(fen)

    acc_w = copy(net.b1)
    acc_b = copy(net.b1)

    @inbounds for idx in w_feats
        @views acc_w .+= net.w1[:, idx]
    end
    @inbounds for idx in b_feats
        @views acc_b .+= net.w1[:, idx]
    end

    us = stm == 0 ? acc_w : acc_b
    them = stm == 0 ? acc_b : acc_w

    act_us = clamp.(us, 0.0f0, 127.0f0)
    act_them = clamp.(them, 0.0f0, 127.0f0)

    raw_sum = dot(act_us, @view(net.w2[1:HIDDEN_SIZE])) +
              dot(act_them, @view(net.w2[HIDDEN_SIZE+1:end])) + net.b2

    return raw_sum / (127.0f0 * 64.0f0)
end

function evaluate_batch_nnue(net::NnueWeights, fens::Vector{String})::Vector{Float32}
    n = length(fens)
    results = Vector{Float32}(undef, n)
    Threads.@threads for i in 1:n
        results[i] = evaluate_fen_nnue(net, fens[i])
    end
    return results
end

function inspect_weight_distribution(net::NnueWeights)
    w1_mean = mean(net.w1)
    w1_std = std(net.w1)
    w1_max = maximum(abs, net.w1)
    w2_mean = mean(net.w2)
    w2_std = std(net.w2)
    w2_max = maximum(abs, net.w2)

    println("=== Диагностика тензоров NNUE (768 -> 256x2 -> 1) ===")
    @printf("  Слой W1 (Feature Transformer): mean=%+.4f | std=%.4f | max_abs=%.1f\n", w1_mean, w1_std, w1_max)
    @printf("  Слой W2 (Output Accumulator):  mean=%+.4f | std=%.4f | max_abs=%.1f\n", w2_mean, w2_std, w2_max)
    @printf("  Смещение B2: %.2f\n", net.b2)
end

function analyze_dataset(bin_path::AbstractString="train_data.bin"; max_samples::Int=100_000)
    if !isfile(bin_path)
        println("[Julia Analytics] Файл датасета $bin_path не найден.")
        return nothing
    end

    bytes = read(bin_path)
    n_bytes = length(bytes)
    pos = 1
    scores = Float64[]
    piece_counts = Int[]
    phase_buckets = Dict("Opening" => 0, "Middlegame" => 0, "Endgame" => 0)

    while pos + 2 <= n_bytes && length(scores) < max_samples
        cnt = Int(bytes[pos])
        pos += 1
        if cnt == 0 || cnt > 32 || pos + 1 + cnt * 4 > n_bytes
            break
        end
        sc_lo = UInt16(bytes[pos])
        sc_hi = UInt16(bytes[pos + 1])
        sc = reinterpret(Int16, sc_lo | (sc_hi << 8))
        pos += 2 + cnt * 4

        push!(scores, Float64(sc))
        push!(piece_counts, cnt)

        if cnt >= 26
            phase_buckets["Opening"] += 1
        elseif cnt >= 14
phase_buckets["Middlegame"] += 1
else
phase_buckets["Endgame"] += 1
end
end
if isempty(scores)
println("[Julia Analytics] Нет валидных позиций в $bin_path.")
return nothing
end
@printf("[Julia Analytics] Проанализировано позиций: %d\n", length(scores))
@printf("  Средняя оценка: %+.2f cp | СКО: %.2f cp\n", mean(scores), std(scores))
@printf("  Мин / Макс оценка: %+.0f / %+.0f cp\n", minimum(scores), maximum(scores))
@printf("  Среднее число фигур: %.2f | Дебют: %d | Миттельшпиль: %d | Эндшпиль: %d\n",
mean(piece_counts), phase_buckets["Opening"], phase_buckets["Middlegame"], phase_buckets["Endgame"])
return (scores=scores, pieces=piece_counts, phases=phase_buckets)
end
function run_full_calibration(net::NnueWeights)
println("=== Калибровка NNUE по 36 эталонным позициям ===")
for case in CALIBRATION_SUITE
sc = evaluate_fen_nnue(net, case.fen)
clamped = clamp(sc / 3.0f0, -180.0f0, 180.0f0)
@printf("[%02d] %-26s (%-10s | %-18s) | Raw: %+7.2f cp | Bonus: %+6.1f cp\n",
case.id, case.name, case.phase, case.theme, sc, clamped)
end
end
function run_uci_benchmark(engine_path::AbstractString="./alphafish_bin"; movetime_ms::Int=200)
if !isfile(engine_path)
println("[Julia UCI] Бинарник $engine_path не найден.")
return
end
proc = open($engine_path, "r+")
println(proc, "uci")
flush(proc)
for line in eachline(proc)
if strip(line) == "uciok"
break
end
end
println("=== Julia UCI Benchmark: AlphaFish v2.0 ===")
for case in CALIBRATION_SUITE[1:12]
println(proc, "ucinewgame")
println(proc, "position fen $(case.fen)")
println(proc, "go movetime $movetime_ms")
flush(proc)
last_info = ""
best_mv = ""
for line in eachline(proc)
s = strip(line)
if startswith(s, "info depth")
last_info = s
elseif startswith(s, "bestmove")
parts = split(s)
best_mv = length(parts) >= 2 ? parts[2] : "0000"
break
end
end
@printf("%-26s | Move: %-6s | %s\n", case.name, best_mv, last_info)
end
println(proc, "quit")
close(proc)
end
if abspath(PROGRAM_FILE) == @FILE
net = load_nnue("custom_net.nnue")
inspect_weight_distribution(net)
run_full_calibration(net)
analyze_dataset("train_data.bin")
run_uci_benchmark("./alphafish_bin")
end
end
