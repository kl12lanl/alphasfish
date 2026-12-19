package main

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type Competitor struct {
	Name        string
	BinaryPath  string
	HashMB      int
	Threads     int
	OwnBook     bool
	Syzygy      bool
	InitialElo  float64
	Points      atomic.Uint64 // храним очки x2 (победа = 2, ничья = 1)
	Wins        atomic.Int32
	Draws       atomic.Int32
	Losses      atomic.Int32
	TotalNodes  atomic.Uint64
	TotalTimeMs atomic.Uint64
}

func (c *Competitor) Score() float64 {
	return float64(c.Points.Load()) / 2.0
}

func (c *Competitor) GamesPlayed() int {
	return int(c.Wins.Load() + c.Draws.Load() + c.Losses.Load())
}

type GameSchedule struct {
	GameNumber int
	Round      int
	White      *Competitor
	Black      *Competitor
	OpeningFEN string
	BaseTimeMs int
	IncTimeMs  int
}

type GameRecord struct {
	GameNumber int
	Round      int
	WhiteName  string
	BlackName  string
	Result     string
	Reason     string
	Moves      []string
	Plies      int
	DurationMs int64
}

type TournamentConfig struct {
	Name           string
	Concurrency    int
	Rounds         int
	BaseTimeMs     int
	IncTimeMs      int
	MaxPlies       int
	AdjudicateCP   int
	AdjudicateSpan int
	PGNOutputPath  string
	OpeningFENs    []string
}

type TournamentEngine struct {
	cfg         TournamentConfig
	competitors []*Competitor
	schedule    []GameSchedule
	records     []GameRecord
	recMu       sync.Mutex
	completed   atomic.Int32
}

func NewTournamentEngine(cfg TournamentConfig, competitors []*Competitor) *TournamentEngine {
	if cfg.Concurrency <= 0 {
		cfg.Concurrency = 2
	}
	if cfg.MaxPlies <= 0 {
		cfg.MaxPlies = 240
	}
	if cfg.AdjudicateCP <= 0 {
		cfg.AdjudicateCP = 900
	}
	if cfg.AdjudicateSpan <= 0 {
		cfg.AdjudicateSpan = 5
	}
	if len(cfg.OpeningFENs) == 0 {
		cfg.OpeningFENs = []string{
			"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
			"r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
			"r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
			"rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4",
		}
	}

	te := &TournamentEngine{
		cfg:         cfg,
		competitors: competitors,
	}
	te.buildDoubleRoundRobin()
	return te
}

func (te *TournamentEngine) buildDoubleRoundRobin() {
	n := len(te.competitors)
	gameNum := 1
	for r := 1; r <= te.cfg.Rounds; r++ {
		fen := te.cfg.OpeningFENs[(r-1)%len(te.cfg.OpeningFENs)]
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				te.schedule = append(te.schedule, GameSchedule{
					GameNumber: gameNum,
					Round:      r,
					White:      te.competitors[i],
					Black:      te.competitors[j],
					OpeningFEN: fen,
					BaseTimeMs: te.cfg.BaseTimeMs,
					IncTimeMs:  te.cfg.IncTimeMs,
				})
				gameNum++

				te.schedule = append(te.schedule, GameSchedule{
					GameNumber: gameNum,
					Round:      r,
					White:      te.competitors[j],
					Black:      te.competitors[i],
					OpeningFEN: fen,
					BaseTimeMs: te.cfg.BaseTimeMs,
					IncTimeMs:  te.cfg.IncTimeMs,
				})
				gameNum++
			}
		}
	}
}

func (te *TournamentEngine) Run(ctx context.Context) error {
	jobs := make(chan GameSchedule, len(te.schedule))
	for _, g := range te.schedule {
		jobs <- g
	}
	close(jobs)

	var wg sync.WaitGroup
	for w := 0; w < te.cfg.Concurrency; w++ {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			for game := range jobs {
				select {
				case <-ctx.Done():
					return
				default:
					rec := te.playSingleGame(ctx, workerID, game)
					te.recordResult(game, rec)
				}
			}
		}(w + 1)
	}

	wg.Wait()
	if te.cfg.PGNOutputPath != "" {
		return te.exportPGN(te.cfg.PGNOutputPath)
	}
	return nil
}

func (te *TournamentEngine) playSingleGame(ctx context.Context, workerID int, game GameSchedule) GameRecord {
	start := time.Now()
	rec := GameRecord{
		GameNumber: game.GameNumber,
		Round:      game.Round,
		WhiteName:  game.White.Name,
		BlackName:  game.Black.Name,
		Result:     "1/2-1/2",
		Reason:     "max plies reached",
	}

	wProc, errW := spawnManagedProcess(workerID*10+1, game.White.BinaryPath, game.White.HashMB)
	if errW != nil {
		rec.Result = "0-1"
		rec.Reason = fmt.Sprintf("white startup error: %v", errW)
		return rec
	}
	defer wProc.Terminate()

	bProc, errB := spawnManagedProcess(workerID*10+2, game.Black.BinaryPath, game.Black.HashMB)
	if errB != nil {
		rec.Result = "1-0"
		rec.Reason = fmt.Sprintf("black startup error: %v", errB)
		return rec
	}
	defer bProc.Terminate()

	wClock := game.BaseTimeMs
	bClock := game.BaseTimeMs
	moves := make([]string, 0, te.cfg.MaxPlies)
	highScoreStreak := 0
	drawScoreStreak := 0

	for ply := 0; ply < te.cfg.MaxPlies; ply++ {
		whiteTurn := (ply % 2) == 0
		var active *ManagedProcess
		var clockMs int
		if whiteTurn {
			active = wProc
			clockMs = wClock
		} else {
			active = bProc
			clockMs = bClock
		}

		allocMs := (clockMs / 25) + (game.IncTimeMs * 3 / 4)
		if allocMs < 25 {
			allocMs = 25
		}
		if allocMs > clockMs/2 && clockMs > 100 {
			allocMs = clockMs / 2
		}

		taskCtx, cancel := context.WithTimeout(ctx, time.Duration(allocMs*5+3000)*time.Millisecond)
		outcome := active.RunTask(taskCtx, SearchTask{
			TaskID:     uint64(game.GameNumber*1000 + ply),
			FEN:        game.OpeningFEN,
			Moves:      moves,
			MoveTimeMs: allocMs,
		})
		cancel()

		if outcome.Err != nil || outcome.BestMove == "" || outcome.BestMove == "0000" || outcome.BestMove == "(none)" {
			if whiteTurn {
				rec.Result = "0-1"
				rec.Reason = "white checkmated or no legal moves"
			} else {
				rec.Result = "1-0"
				rec.Reason = "black checkmated or no legal moves"
			}
			break
		}

		elapsed := int(outcome.ElapsedMs)
		if whiteTurn {
			wClock = wClock - elapsed + game.IncTimeMs
			game.White.TotalNodes.Add(outcome.Nodes)
			game.White.TotalTimeMs.Add(uint64(maxInt(elapsed, 1)))
			if wClock <= 0 {
				rec.Result = "0-1"
				rec.Reason = "white forfeited on time"
				break
			}
		} else {
			bClock = bClock - elapsed + game.IncTimeMs
			game.Black.TotalNodes.Add(outcome.Nodes)
			game.Black.TotalTimeMs.Add(uint64(maxInt(elapsed, 1)))
			if bClock <= 0 {
				rec.Result = "1-0"
				rec.Reason = "black forfeited on time"
				break
			}
		}

		moves = append(moves, outcome.BestMove)

		if outcome.MateIn != 0 {
			if (whiteTurn && outcome.MateIn > 0) || (!whiteTurn && outcome.MateIn < 0) {
				rec.Result = "1-0"
			} else {
				rec.Result = "0-1"
			}
			rec.Reason = fmt.Sprintf("forced mate in %d", absInt(outcome.MateIn))
			break
		}

		if absInt(outcome.ScoreCP) >= te.cfg.AdjudicateCP {
			highScoreStreak++
			if highScoreStreak >= te.cfg.AdjudicateSpan {
				if (whiteTurn && outcome.ScoreCP > 0) || (!whiteTurn && outcome.ScoreCP < 0) {
					rec.Result = "1-0"
				} else {
					rec.Result = "0-1"
				}
				rec.Reason = fmt.Sprintf("adjudicated by score (%+d cp)", outcome.ScoreCP)
				break
			}
		} else {
			highScoreStreak = 0
		}

		if ply >= 60 && absInt(outcome.ScoreCP) <= 8 {
			drawScoreStreak++
			if drawScoreStreak >= 12 {
				rec.Result = "1/2-1/2"
				rec.Reason = "adjudicated equal endgame"
				break
			}
		} else {
			drawScoreStreak = 0
		}
	}

	rec.Moves = moves
	rec.Plies = len(moves)
	rec.DurationMs = time.Since(start).Milliseconds()
	return rec
}

func (te *TournamentEngine) recordResult(game GameSchedule, rec GameRecord) {
	switch rec.Result {
	case "1-0":
		game.White.Points.Add(2)
		game.White.Wins.Add(1)
		game.Black.Losses.Add(1)
	case "0-1":
		game.Black.Points.Add(2)
		game.Black.Wins.Add(1)
		game.White.Losses.Add(1)
	default:
		game.White.Points.Add(1)
		game.Black.Points.Add(1)
		game.White.Draws.Add(1)
		game.Black.Draws.Add(1)
	}

	te.recMu.Lock()
	te.records = append(te.records, rec)
	te.recMu.Unlock()

	done := te.completed.Add(1)
	if done%5 == 0 || int(done) == len(te.schedule) {
		fmt.Printf("[AlphaFish Go Tourney] Прогресс: %d/%d | Последняя: %s vs %s -> %s (%s)\n",
			done, len(te.schedule), rec.WhiteName, rec.BlackName, rec.Result, rec.Reason)
	}
}

func (te *TournamentEngine) StandingsTable() string {
	list := append([]*Competitor(nil), te.competitors...)
	sort.Slice(list, func(i, j int) bool {
		return list[i].Score() > list[j].Score()
	})

	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("=== Итоговая таблица: %s ===\n", te.cfg.Name))
	sb.WriteString(fmt.Sprintf("%-4s | %-26s | %-6s | %-11s | %-10s\n", "Rank", "Engine", "Score", "+ / = / -", "Avg MNPS"))
	sb.WriteString(strings.Repeat("-", 68) + "\n")

	for idx, c := range list {
		ms := c.TotalTimeMs.Load()
		mnps := 0.0
		if ms > 0 {
			mnps = (float64(c.TotalNodes.Load()) / float64(ms)) / 1000.0
		}
		sb.WriteString(fmt.Sprintf("%-4d | %-26s | %5.1f  | +%d =%d -%d | %6.2f\n",
			idx+1, c.Name, c.Score(), c.Wins.Load(), c.Draws.Load(), c.Losses.Load(), mnps))
	}
	return sb.String()
}

func (te *TournamentEngine) exportPGN(path string) error {
	te.recMu.Lock()
	defer te.recMu.Unlock()

	sort.Slice(te.records, func(i, j int) bool {
		return te.records[i].GameNumber < te.records[j].GameNumber
	})

	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()

	dateStr := time.Now().Format("2006.01.02")
	for _, r := range te.records {
		_, _ = fmt.Fprintf(f, "[Event \"%s\"]\n", te.cfg.Name)
		_, _ = fmt.Fprintf(f, "[Site \"AlphaFish Go Concurrent Arbiter\"]\n")
		_, _ = fmt.Fprintf(f, "[Date \"%s\"]\n", dateStr)
		_, _ = fmt.Fprintf(f, "[Round \"%d.%d\"]\n", r.Round, r.GameNumber)
		_, _ = fmt.Fprintf(f, "[White \"%s\"]\n", r.WhiteName)
		_, _ = fmt.Fprintf(f, "[Black \"%s\"]\n", r.BlackName)
		_, _ = fmt.Fprintf(f, "[Result \"%s\"]\n", r.Result)
		_, _ = fmt.Fprintf(f, "[Termination \"%s\"]\n\n", r.Reason)

		for idx, mv := range r.Moves {
			if idx%2 == 0 {
				_, _ = fmt.Fprintf(f, "%d. %s ", (idx/2)+1, mv)
			} else {
				_, _ = fmt.Fprintf(f, "%s ", mv)
			}
		}
		_, _ = fmt.Fprintf(f, "%s\n\n", r.Result)
	}
	return nil
}

func GenerateRandomBalancedSuite(seed int64, count int) []string {
	rng := rand.New(rand.NewSource(seed))
	base := []string{
"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
"r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
"r1bq1rk1/pppp1ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5",
"r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
"rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 1 4",
"rnbqkb1r/pppp1ppp/4pn2/8/2PP4/6P1/PP2PP1P/RNBQKBNR b KQkq - 0 3",
}
out := make([]string, count)
for i := 0; i < count; i++ {
out[i] = base[rng.Intn(len(base))]
}
return out
}
func absInt(x int) int {
if x < 0 {
return -x
}
return x
}
