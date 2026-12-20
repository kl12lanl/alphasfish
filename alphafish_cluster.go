package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type EngineConfig struct {
	BinaryPath     string `json:"binary_path"`
	HashMB         int    `json:"hash_mb"`
	Threads        int    `json:"threads"`
	OwnBook        bool   `json:"own_book"`
	SyzygyEnabled  bool   `json:"syzygy_enabled"`
	MaxSearchDepth int    `json:"max_search_depth"`
}

type SearchResult struct {
	BestMove string `json:"best_move"`
	ScoreCP  int    `json:"score_cp"`
	Depth    int    `json:"depth"`
	Nodes    uint64 `json:"nodes"`
	NPS      uint64 `json:"nps"`
	DurationMs int64 `json:"duration_ms"`
}

type EngineWorker struct {
	ID     int
	Cfg    EngineConfig
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout *bufio.Scanner
	mu     sync.Mutex
	busy   atomic.Bool
}

func NewEngineWorker(id int, cfg EngineConfig) (*EngineWorker, error) {
	cmd := exec.Command(cfg.BinaryPath)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	outPipe, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}

	w := &EngineWorker{
		ID:     id,
		Cfg:    cfg,
		cmd:    cmd,
		stdin:  stdin,
		stdout: bufio.NewScanner(outPipe),
	}

	if err := w.initUCI(); err != nil {
		_ = cmd.Process.Kill()
		return nil, err
	}
	return w, nil
}

func (w *EngineWorker) initUCI() error {
	w.mu.Lock()
	defer w.mu.Unlock()

	fmt.Fprintln(w.stdin, "uci")
	for w.stdout.Scan() {
		if strings.TrimSpace(w.stdout.Text()) == "uciok" {
			break
		}
	}

	fmt.Fprintf(w.stdin, "setoption name Hash value %d\n", w.Cfg.HashMB)
	fmt.Fprintf(w.stdin, "setoption name Threads value %d\n", w.Cfg.Threads)
	fmt.Fprintf(w.stdin, "setoption name OwnBook value %v\n", w.Cfg.OwnBook)
	fmt.Fprintf(w.stdin, "setoption name SyzygyEnabled value %v\n", w.Cfg.SyzygyEnabled)
	fmt.Fprintln(w.stdin, "isready")

	for w.stdout.Scan() {
		if strings.TrimSpace(w.stdout.Text()) == "readyok" {
			return nil
		}
	}
	return fmt.Errorf("worker %d: engine failed to become ready", w.ID)
}

func (w *EngineWorker) EvaluatePosition(fen string, moves []string, movetimeMs int) (SearchResult, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	w.busy.Store(true)
	defer w.busy.Store(false)

	start := time.Now()
	if fen == "" || fen == "startpos" {
		if len(moves) > 0 {
			fmt.Fprintf(w.stdin, "position startpos moves %s\n", strings.Join(moves, " "))
		} else {
			fmt.Fprintln(w.stdin, "position startpos")
		}
	} else {
		if len(moves) > 0 {
			fmt.Fprintf(w.stdin, "position fen %s moves %s\n", fen, strings.Join(moves, " "))
		} else {
			fmt.Fprintf(w.stdin, "position fen %s\n", fen)
		}
	}

	if movetimeMs <= 0 {
		movetimeMs = 200
	}
	fmt.Fprintf(w.stdin, "go movetime %d\n", movetimeMs)

	res := SearchResult{BestMove: "0000"}
	for w.stdout.Scan() {
		line := strings.TrimSpace(w.stdout.Text())
		if strings.HasPrefix(line, "info ") {
			fields := strings.Fields(line)
			for i := 0; i < len(fields)-1; i++ {
				switch fields[i] {
				case "depth":
					fmt.Sscanf(fields[i+1], "%d", &res.Depth)
				case "cp":
					fmt.Sscanf(fields[i+1], "%d", &res.ScoreCP)
				case "nodes":
					fmt.Sscanf(fields[i+1], "%d", &res.Nodes)
				case "nps":
					fmt.Sscanf(fields[i+1], "%d", &res.NPS)
				}
			}
		} else if strings.HasPrefix(line, "bestmove ") {
			parts := strings.Fields(line)
			if len(parts) >= 2 {
				res.BestMove = parts[1]
			}
			break
		}
	}

	res.DurationMs = time.Since(start).Milliseconds()
	return res, nil
}

func (w *EngineWorker) Close() {
	w.mu.Lock()
	defer w.mu.Unlock()
	fmt.Fprintln(w.stdin, "quit")
	_ = w.cmd.Wait()
}

type EnginePool struct {
	workers []*EngineWorker
	nextIdx atomic.Uint64
	total   atomic.Uint64
}

func NewEnginePool(size int, cfg EngineConfig) (*EnginePool, error) {
	if size < 1 {
		size = 1
	}
	pool := &EnginePool{
		workers: make([]*EngineWorker, 0, size),
	}
	for i := 0; i < size; i++ {
		w, err := NewEngineWorker(i+1, cfg)
		if err != nil {
			pool.Shutdown()
			return nil, err
		}
		pool.workers = append(pool.workers, w)
	}
	return pool, nil
}

func (p *EnginePool) Acquire() *EngineWorker {
	n := uint64(len(p.workers))
	idx := p.nextIdx.Add(1) % n
	return p.workers[idx]
}

func (p *EnginePool) Analyze(fen string, moves []string, movetimeMs int) (SearchResult, error) {
	p.total.Add(1)
	w := p.Acquire()
	return w.EvaluatePosition(fen, moves, movetimeMs)
}

func (p *EnginePool) Shutdown() {
	for _, w := range p.workers {
		w.Close()
	}
}

type AnalyzeRequest struct {
	FEN        string   `json:"fen"`
	Moves      []string `json:"moves"`
	MoveTimeMs int      `json:"movetime_ms"`
}

func StartHTTPCluster(addr string, pool *EnginePool) *http.Server {
	mux := http.NewServeMux()

	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status":         "ok",
			"engine":         "AlphaFish v2.0.0 64-Bit NNUE",
			"workers":        len(pool.workers),
			"requests_total": pool.total.Load(),
		})
	})

	mux.HandleFunc("/analyze", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req AnalyzeRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		res, err := pool.Analyze(req.FEN, req.Moves, req.MoveTimeMs)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(res)
	})

	srv := &http.Server{
		Addr:              addr,
		Handler:           mux,
		ReadHeaderTimeout: 5 * time.Second,
	}

	go func() {
		_ = srv.ListenAndServe()
	}()
	return srv
}

func RunClusterCLI() {
	binPath := os.Getenv("ALPHAFISH_BIN")
	if binPath == "" {
		binPath = "./alphafish_bin"
	}

	cfg := EngineConfig{
		BinaryPath:     binPath,
		HashMB:         128,
		Threads:        1,
		OwnBook:        true,
		SyzygyEnabled:  true,
		MaxSearchDepth: 150,
	}

	if _, err := os.Stat(binPath); os.IsNotExist(err) {
		fmt.Printf("[AlphaFish Go Cluster] Бинарник %s не найден, режим проверки конфигурации.\n", binPath)
		return
	}

	pool, err := NewEnginePool(2, cfg)
	if err != nil {
		fmt.Printf("[AlphaFish Go Cluster] Ошибка инициализации пула: %v\n", err)
		os.Exit(1)
	}
	defer pool.Shutdown()

	srv := StartHTTPCluster(":8080", pool)
	defer func() {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
	}()

	res, err := pool.Analyze("startpos", nil, 250)
	if err == nil {
		fmt.Printf("[AlphaFish Go Cluster] Тест startpos -> ход: %s | оценка: %+d cp | глубина: %d | NPS: %d\n",
			res.BestMove, res.ScoreCP, res.Depth, res.NPS)
	}
}
