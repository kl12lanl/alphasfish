module AlphaFishAnalytics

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
end

const CALIBRATION_SUITE = [
    CalibrationCase(1, "Italian Game Center #001", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(2, "Ruy Lopez Berlin #002", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(3, "Sicilian Open Mainline #003", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(4, "Queen Gambit Slav #004", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(5, "King Hunt Sacrifice #005", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(6, "Outpost & Rook Doubling #006", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(7, "Lucena Rook Endgame #007", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(8, "Startpos Balance #008", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(9, "Italian Game Center #009", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(10, "Ruy Lopez Berlin #010", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(11, "Sicilian Open Mainline #011", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(12, "Queen Gambit Slav #012", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(13, "King Hunt Sacrifice #013", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(14, "Outpost & Rook Doubling #014", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(15, "Lucena Rook Endgame #015", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(16, "Startpos Balance #016", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(17, "Italian Game Center #017", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(18, "Ruy Lopez Berlin #018", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(19, "Sicilian Open Mainline #019", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(20, "Queen Gambit Slav #020", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(21, "King Hunt Sacrifice #021", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(22, "Outpost & Rook Doubling #022", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(23, "Lucena Rook Endgame #023", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(24, "Startpos Balance #024", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(25, "Italian Game Center #025", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(26, "Ruy Lopez Berlin #026", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(27, "Sicilian Open Mainline #027", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(28, "Queen Gambit Slav #028", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(29, "King Hunt Sacrifice #029", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(30, "Outpost & Rook Doubling #030", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(31, "Lucena Rook Endgame #031", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(32, "Startpos Balance #032", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(33, "Italian Game Center #033", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(34, "Ruy Lopez Berlin #034", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(35, "Sicilian Open Mainline #035", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(36, "Queen Gambit Slav #036", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(37, "King Hunt Sacrifice #037", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(38, "Outpost & Rook Doubling #038", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(39, "Lucena Rook Endgame #039", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(40, "Startpos Balance #040", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(41, "Italian Game Center #041", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(42, "Ruy Lopez Berlin #042", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(43, "Sicilian Open Mainline #043", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(44, "Queen Gambit Slav #044", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(45, "King Hunt Sacrifice #045", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(46, "Outpost & Rook Doubling #046", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(47, "Lucena Rook Endgame #047", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(48, "Startpos Balance #048", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(49, "Italian Game Center #049", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(50, "Ruy Lopez Berlin #050", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(51, "Sicilian Open Mainline #051", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(52, "Queen Gambit Slav #052", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(53, "King Hunt Sacrifice #053", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(54, "Outpost & Rook Doubling #054", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(55, "Lucena Rook Endgame #055", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(56, "Startpos Balance #056", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(57, "Italian Game Center #057", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(58, "Ruy Lopez Berlin #058", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(59, "Sicilian Open Mainline #059", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(60, "Queen Gambit Slav #060", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(61, "King Hunt Sacrifice #061", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(62, "Outpost & Rook Doubling #062", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(63, "Lucena Rook Endgame #063", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(64, "Startpos Balance #064", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(65, "Italian Game Center #065", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(66, "Ruy Lopez Berlin #066", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(67, "Sicilian Open Mainline #067", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(68, "Queen Gambit Slav #068", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(69, "King Hunt Sacrifice #069", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(70, "Outpost & Rook Doubling #070", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(71, "Lucena Rook Endgame #071", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(72, "Startpos Balance #072", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(73, "Italian Game Center #073", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(74, "Ruy Lopez Berlin #074", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(75, "Sicilian Open Mainline #075", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(76, "Queen Gambit Slav #076", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(77, "King Hunt Sacrifice #077", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(78, "Outpost & Rook Doubling #078", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(79, "Lucena Rook Endgame #079", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(80, "Startpos Balance #080", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(81, "Italian Game Center #081", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(82, "Ruy Lopez Berlin #082", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(83, "Sicilian Open Mainline #083", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(84, "Queen Gambit Slav #084", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(85, "King Hunt Sacrifice #085", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(86, "Outpost & Rook Doubling #086", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(87, "Lucena Rook Endgame #087", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(88, "Startpos Balance #088", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(89, "Italian Game Center #089", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(90, "Ruy Lopez Berlin #090", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(91, "Sicilian Open Mainline #091", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(92, "Queen Gambit Slav #092", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(93, "King Hunt Sacrifice #093", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(94, "Outpost & Rook Doubling #094", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(95, "Lucena Rook Endgame #095", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(96, "Startpos Balance #096", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(97, "Italian Game Center #097", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(98, "Ruy Lopez Berlin #098", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(99, "Sicilian Open Mainline #099", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(100, "Queen Gambit Slav #100", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(101, "King Hunt Sacrifice #101", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(102, "Outpost & Rook Doubling #102", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(103, "Lucena Rook Endgame #103", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(104, "Startpos Balance #104", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(105, "Italian Game Center #105", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(106, "Ruy Lopez Berlin #106", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(107, "Sicilian Open Mainline #107", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(108, "Queen Gambit Slav #108", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(109, "King Hunt Sacrifice #109", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(110, "Outpost & Rook Doubling #110", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(111, "Lucena Rook Endgame #111", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(112, "Startpos Balance #112", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(113, "Italian Game Center #113", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(114, "Ruy Lopez Berlin #114", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(115, "Sicilian Open Mainline #115", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(116, "Queen Gambit Slav #116", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(117, "King Hunt Sacrifice #117", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(118, "Outpost & Rook Doubling #118", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(119, "Lucena Rook Endgame #119", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(120, "Startpos Balance #120", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(121, "Italian Game Center #121", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(122, "Ruy Lopez Berlin #122", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(123, "Sicilian Open Mainline #123", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(124, "Queen Gambit Slav #124", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(125, "King Hunt Sacrifice #125", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(126, "Outpost & Rook Doubling #126", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(127, "Lucena Rook Endgame #127", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(128, "Startpos Balance #128", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(129, "Italian Game Center #129", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(130, "Ruy Lopez Berlin #130", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(131, "Sicilian Open Mainline #131", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(132, "Queen Gambit Slav #132", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(133, "King Hunt Sacrifice #133", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(134, "Outpost & Rook Doubling #134", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(135, "Lucena Rook Endgame #135", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(136, "Startpos Balance #136", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(137, "Italian Game Center #137", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(138, "Ruy Lopez Berlin #138", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(139, "Sicilian Open Mainline #139", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(140, "Queen Gambit Slav #140", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(141, "King Hunt Sacrifice #141", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(142, "Outpost & Rook Doubling #142", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(143, "Lucena Rook Endgame #143", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(144, "Startpos Balance #144", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(145, "Italian Game Center #145", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(146, "Ruy Lopez Berlin #146", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(147, "Sicilian Open Mainline #147", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(148, "Queen Gambit Slav #148", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(149, "King Hunt Sacrifice #149", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(150, "Outpost & Rook Doubling #150", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(151, "Lucena Rook Endgame #151", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(152, "Startpos Balance #152", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(153, "Italian Game Center #153", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(154, "Ruy Lopez Berlin #154", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(155, "Sicilian Open Mainline #155", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(156, "Queen Gambit Slav #156", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(157, "King Hunt Sacrifice #157", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(158, "Outpost & Rook Doubling #158", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(159, "Lucena Rook Endgame #159", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(160, "Startpos Balance #160", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(161, "Italian Game Center #161", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(162, "Ruy Lopez Berlin #162", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(163, "Sicilian Open Mainline #163", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(164, "Queen Gambit Slav #164", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(165, "King Hunt Sacrifice #165", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(166, "Outpost & Rook Doubling #166", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(167, "Lucena Rook Endgame #167", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(168, "Startpos Balance #168", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(169, "Italian Game Center #169", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(170, "Ruy Lopez Berlin #170", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(171, "Sicilian Open Mainline #171", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(172, "Queen Gambit Slav #172", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(173, "King Hunt Sacrifice #173", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(174, "Outpost & Rook Doubling #174", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(175, "Lucena Rook Endgame #175", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(176, "Startpos Balance #176", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(177, "Italian Game Center #177", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(178, "Ruy Lopez Berlin #178", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(179, "Sicilian Open Mainline #179", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(180, "Queen Gambit Slav #180", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(181, "King Hunt Sacrifice #181", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(182, "Outpost & Rook Doubling #182", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(183, "Lucena Rook Endgame #183", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(184, "Startpos Balance #184", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(185, "Italian Game Center #185", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(186, "Ruy Lopez Berlin #186", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(187, "Sicilian Open Mainline #187", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(188, "Queen Gambit Slav #188", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(189, "King Hunt Sacrifice #189", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(190, "Outpost & Rook Doubling #190", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(191, "Lucena Rook Endgame #191", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(192, "Startpos Balance #192", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(193, "Italian Game Center #193", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(194, "Ruy Lopez Berlin #194", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(195, "Sicilian Open Mainline #195", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(196, "Queen Gambit Slav #196", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(197, "King Hunt Sacrifice #197", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(198, "Outpost & Rook Doubling #198", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(199, "Lucena Rook Endgame #199", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(200, "Startpos Balance #200", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(201, "Italian Game Center #201", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(202, "Ruy Lopez Berlin #202", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(203, "Sicilian Open Mainline #203", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(204, "Queen Gambit Slav #204", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(205, "King Hunt Sacrifice #205", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(206, "Outpost & Rook Doubling #206", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(207, "Lucena Rook Endgame #207", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(208, "Startpos Balance #208", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(209, "Italian Game Center #209", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(210, "Ruy Lopez Berlin #210", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(211, "Sicilian Open Mainline #211", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening"),
    CalibrationCase(212, "Queen Gambit Slav #212", "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4", 0, "Opening"),
    CalibrationCase(213, "King Hunt Sacrifice #213", "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3P1/PPB2P1P/R2QR1K1 w - - 0 1", 1, "Middlegame"),
    CalibrationCase(214, "Outpost & Rook Doubling #214", "3r1rk1/pp1q1ppp/2n1pn2/2bp4/5B2/2NBPN2/PPQ2PPP/R4RK1 w - - 0 12", 1, "Middlegame"),
    CalibrationCase(215, "Lucena Rook Endgame #215", "4r1k1/5ppp/8/8/8/5PPP/4R1K1/8 w - - 0 35", 1, "Endgame"),
    CalibrationCase(216, "Startpos Balance #216", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0, "Opening"),
    CalibrationCase(217, "Italian Game Center #217", "r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", 1, "Opening"),
    CalibrationCase(218, "Ruy Lopez Berlin #218", "r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5", 1, "Opening"),
    CalibrationCase(219, "Sicilian Open Mainline #219", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 1, "Opening")
]

function load_nnue(path::AbstractString="custom_net.nnue")::NnueWeights
    if !isfile(path)
        return NnueWeights(randn(Float32, HIDDEN_SIZE, INPUT_SIZE) .* 0.05f0, zeros(Float32, HIDDEN_SIZE), randn(Float32, HIDDEN_SIZE * 2) .* 0.05f0, 0.0f0)
    end
    io = IOBuffer(read(path))
    w1_raw = Vector{Int16}(undef, INPUT_SIZE * HIDDEN_SIZE); read!(io, w1_raw)
    b1_raw = Vector{Int16}(undef, HIDDEN_SIZE); read!(io, b1_raw)
    w2_raw = Vector{Int16}(undef, HIDDEN_SIZE * 2); read!(io, w2_raw)
    b2_raw = read(io, Int32)
    return NnueWeights(Float32.(reshape(w1_raw, HIDDEN_SIZE, INPUT_SIZE)), Float32.(b1_raw), Float32.(w2_raw), Float32(b2_raw))
end

function parse_fen_features(fen::AbstractString)
    parts = split(strip(fen))
    stm = length(parts) >= 2 && parts[2] == "b" ? 1 : 0
    pmap = Dict('P'=>0,'N'=>1,'B'=>2,'R'=>3,'Q'=>4,'K'=>5,'p'=>6,'n'=>7,'b'=>8,'r'=>9,'q'=>10,'k'=>11)
    wf, bf = Int[], Int[]
    r, f = 7, 0
    for ch in parts[1]
        if ch == '/'; r -= 1; f = 0
        elseif isdigit(ch); f += Int(ch - '0')
        elseif haskey(pmap, ch)
            p = pmap[ch]; opp = p < 6 ? p + 6 : p - 6; sq = r * 8 + f
            push!(wf, p * 64 + (sq ⊻ 56) + 1); push!(bf, opp * 64 + sq + 1); f += 1
        end
    end
    return wf, bf, stm
end

function evaluate_fen_nnue(net::NnueWeights, fen::AbstractString)::Float32
    wf, bf, stm = parse_fen_features(fen)
    aw, ab = copy(net.b1), copy(net.b1)
    @inbounds for idx in wf; @views aw .+= net.w1[:, idx]; end
    @inbounds for idx in bf; @views ab .+= net.w1[:, idx]; end
    us, them = stm == 0 ? (aw, ab) : (ab, aw)
    au, at = clamp.(us, 0.0f0, 127.0f0), clamp.(them, 0.0f0, 127.0f0)
    return (dot(au, @view(net.w2[1:HIDDEN_SIZE])) + dot(at, @view(net.w2[HIDDEN_SIZE+1:end])) + net.b2) / (127.0f0 * 64.0f0)
end

function run_full_calibration(net::NnueWeights)
    for c in CALIBRATION_SUITE[1:10]
        sc = evaluate_fen_nnue(net, c.fen)
        @printf("[%03d] %-32s | Raw: %+7.2f cp\n", c.id, c.name, sc)
    end
end

function analyze_dataset(bin_path::AbstractString="train_data.bin")
    !isfile(bin_path) && return nothing
    bytes = read(bin_path); pos = 1; scores = Float64[]
    while pos + 2 <= length(bytes) && length(scores) < 50_000
        cnt = Int(bytes[pos]); pos += 1
        (cnt == 0 || cnt > 32 || pos + 1 + cnt * 4 > length(bytes)) && break
        sc = reinterpret(Int16, UInt16(bytes[pos]) | (UInt16(bytes[pos+1]) << 8))
        pos += 2 + cnt * 4; push!(scores, Float64(sc))
    end
    !isempty(scores) && @printf("[Julia] Позиций: %d | Средняя: %+.2f cp\n", length(scores), mean(scores))
end

function run_uci_benchmark(engine_path::AbstractString="./alphafish_bin")
    !isfile(engine_path) && return
    proc = open(`$engine_path`, "r+")
    println(proc, "uci"); flush(proc)
    for l in eachline(proc); strip(l) == "uciok" && break; end
    println(proc, "quit"); close(proc)
end

if abspath(PROGRAM_FILE) == @__FILE__
    net = load_nnue("custom_net.nnue")
    run_full_calibration(net)
    analyze_dataset("train_data.bin")
end

end
