module AlphaFishAnalytics

using LinearAlgebra
using Printf
using Statistics

export NnueWeights, load_nnue, evaluate_fen_nnue, analyze_dataset, run_uci_benchmark

const INPUT_SIZE = 768
const HIDDEN_SIZE = 256

struct NnueWeights
    w1::Matrix{Float32}
    b1::Vector{Float32}
    w2::Vector{Float32}
    b2::Float32
end

function load_nnue(path::AbstractString="custom_net.nnue")::NnueWeights
    if !isfile(path)
        @warn "Файл весов $path не найден, инициализируем случайные калибровочные веса."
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

function analyze_dataset(bin_path::AbstractString="train_data.bin"; max_samples::Int=50_000)
    if !isfile(bin_path)
        println("[Julia Analytics] Файл датасета $bin_path не найден.")
        return nothing
    end

    bytes = read(bin_path)
    n_bytes = length(bytes)
    pos = 1
    scores = Float64[]
    piece_counts = Int[]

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
    end

    if isempty(scores)
        println("[Julia Analytics] Нет валидных позиций в $bin_path.")
        return nothing
    end

    @printf("[Julia Analytics] Проанализировано позиций: %d\n", length(scores))
    @printf("  Средняя оценка: %+.2f cp | СКО: %.2f cp\n", mean(scores), std(scores))
    @printf("  Мин / Макс оценка: %+.0f / %+.0f cp\n", minimum(scores), maximum(scores))
    @printf("  Среднее число фигур на доске: %.2f\n", mean(piece_counts))
    return (scores=scores, pieces=piece_counts)
end

function run_uci_benchmark(engine_path::AbstractString="./alphafish_bin"; movetime_ms::Int=200)
    if !isfile(engine_path)
        println("[Julia UCI] Бинарник $engine_path не найден.")
        return
    end

    suite = [
        ("Startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("Italian Game", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"),
        ("Tactical Attack", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1"),
        ("Rook Endgame", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35")
    ]

    proc = open(`$engine_path`, "r+")
    println(proc, "uci")
    flush(proc)

    for line in eachline(proc)
        if strip(line) == "uciok"
            break
        end
    end

    println("=== Julia UCI Benchmark: AlphaFish v2.0 ===")
    for (name, fen) in suite
        println(proc, "ucinewgame")
        println(proc, "position fen $fen")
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
        @printf("%-18s | Move: %-6s | %s\n", name, best_mv, last_info)
    end

    println(proc, "quit")
    close(proc)
end

if abspath(PROGRAM_FILE) == @__FILE__
    net = load_nnue("custom_net.nnue")
    sc = evaluate_fen_nnue(net, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    @printf("[Julia NNUE] Оценка стартовой позиции: %+.2f cp\n", sc)
    analyze_dataset("train_data.bin")
    run_uci_benchmark("./alphafish_bin")
end

end
