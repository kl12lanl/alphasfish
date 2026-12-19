package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type SearchTask struct {
	TaskID     uint64
	FEN        string
	Moves      []string
	MoveTimeMs int
	TargetDepth int
}

type SearchOutcome struct {
	TaskID     uint64
	WorkerID   int
	BestMove   string
	PonderMove string
	ScoreCP    int
	MateIn     int
	Depth      int
	SelDepth   int
	Nodes      uint64
	NPS        uint64
	TBHits     uint64
	HashFull   int
	PV         []string
	ElapsedMs  int64
	Err        error
}

type TelemetrySnapshot struct {
	CompletedTasks uint64
	FailedTasks    uint64
	TotalNodes     uint64
	TotalTBHits    uint64
	AverageNPS     uint64
	AverageDepth   float64
	ActiveWorkers  int32
}

type SMPTelemetry struct {
	completed  atomic.Uint64
	failed     atomic.Uint64
	totalNodes atomic.Uint64
	totalTB    atomic.Uint64
	totalDepth atomic.Uint64
	totalTime  atomic.Uint64
	active     atomic.Int32
}

func (t *SMPTelemetry) Record(o SearchOutcome) {
	if o.Err != nil {
		t.failed.Add(1)
		return
	}
	t.completed.Add(1)
	t.totalNodes.Add(o.Nodes)
	t.totalTB.Add(o.TBHits)
	t.totalDepth.Add(uint64(o.Depth))
	if o.ElapsedMs > 0 {
		t.totalTime.Add(uint64(o.ElapsedMs))
	}
}

func (t *SMPTelemetry) Snapshot() TelemetrySnapshot {
	comp := t.completed.Load()
	nodes := t.totalNodes.Load()
	ms := t.totalTime.Load()
	var avgNPS uint64
	if ms > 0 {
		avgNPS = (nodes * 1000) / ms
	}
	var avgD float64
	if comp > 0 {
		avgD = float64(t.totalDepth.Load()) / float64(comp)
	}
	return TelemetrySnapshot{
		CompletedTasks: comp,
		FailedTasks:    t.failed.Load(),
		TotalNodes:     nodes,
		TotalTBHits:    t.totalTB.Load(),
		AverageNPS:     avgNPS,
		AverageDepth:   avgD,
		ActiveWorkers:  t.active.Load(),
	}
}

type ManagedProcess struct {
	id     int
	bin    string
	hashMB int
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout *bufio.Scanner
	mu     sync.Mutex
}

func spawnManagedProcess(id int, binPath string, hashMB int) (*ManagedProcess, error) {
	cmd := exec.Command(binPath)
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

	mp := &ManagedProcess{
		id:     id,
		bin:    binPath,
		hashMB: hashMB,
		cmd:    cmd,
		stdin:  stdin,
		stdout: bufio.NewScanner(outPipe),
	}
	buf := make([]byte, 0, 256*1024)
	mp.stdout.Buffer(buf, 2*1024*1024)

	if err := mp.handshake(); err != nil {
		_ = cmd.Process.Kill()
		return nil, err
	}
	return mp, nil
}

func (mp *ManagedProcess) handshake() error {
	mp.mu.Lock()
	defer mp.mu.Unlock()

	fmt.Fprintln(mp.stdin, "uci")
	ok := false
	for mp.stdout.Scan() {
		if strings.TrimSpace(mp.stdout.Text()) == "uciok" {
			ok = true
			break
		}
	}
	if !ok {
		return errors.New("uci handshake failed")
	}

	fmt.Fprintf(mp.stdin, "setoption name Hash value %d\n", mp.hashMB)
	fmt.Fprintln(mp.stdin, "setoption name Threads value 1")
	fmt.Fprintln(mp.stdin, "setoption name OwnBook value true")
	fmt.Fprintln(mp.stdin, "setoption name SyzygyEnabled value true")
	fmt.Fprintln(mp.stdin, "isready")

	for mp.stdout.Scan() {
		if strings.TrimSpace(mp.stdout.Text()) == "readyok" {
			return nil
		}
	}
	return errors.New("engine did not respond with readyok")
}

func (mp *ManagedProcess) RunTask(ctx context.Context, task SearchTask) SearchOutcome {
	mp.mu.Lock()
	defer mp.mu.Unlock()

	out := SearchOutcome{
		TaskID:   task.TaskID,
		WorkerID: mp.id,
		BestMove: "0000",
	}

	start := time.Now()
	fmt.Fprintln(mp.stdin, "ucinewgame")
	if task.FEN == "" || task.FEN == "startpos" {
		if len(task.Moves) > 0 {
			fmt.Fprintf(mp.stdin, "position startpos moves %s\n", strings.Join(task.Moves, " "))
		} else {
			fmt.Fprintln(mp.stdin, "position startpos")
		}
	} else {
		if len(task.Moves) > 0 {
			fmt.Fprintf(mp.stdin, "position fen %s moves %s\n", task.FEN, strings.Join(task.Moves, " "))
		} else {
			fmt.Fprintf(mp.stdin, "position fen %s\n", task.FEN)
		}
	}

	if task.TargetDepth > 0 {
		fmt.Fprintf(mp.stdin, "go depth %d\n", task.TargetDepth)
	} else {
		mt := task.MoveTimeMs
		if mt <= 0 {
			mt = 150
		}
		fmt.Fprintf(mp.stdin, "go movetime %d\n", mt)
	}

	doneCh := make(chan struct{})
	go func() {
		select {
		case <-ctx.Done():
			mp.mu.Lock()
			_, _ = fmt.Fprintln(mp.stdin, "stop")
			mp.mu.Unlock()
		case <-doneCh:
		}
	}()

	for mp.stdout.Scan() {
		line := strings.TrimSpace(mp.stdout.Text())
		if strings.HasPrefix(line, "info ") {
			parseInfoLine(line, &out)
		} else if strings.HasPrefix(line, "bestmove ") {
			parts := strings.Fields(line)
			if len(parts) >= 2 {
				out.BestMove = parts[1]
			}
			if len(parts) >= 4 && parts[2] == "ponder" {
				out.PonderMove = parts[3]
			}
			break
		}
	}
	close(doneCh)

	out.ElapsedMs = time.Since(start).Milliseconds()
	if out.BestMove == "0000" && ctx.Err() != nil {
		out.Err = ctx.Err()
	}
	return out
}

func parseInfoLine(line string, out *SearchOutcome) {
	fields := strings.Fields(line)
	for i := 0; i < len(fields); i++ {
		switch fields[i] {
		case "depth":
			if i+1 < len(fields) {
				out.Depth, _ = strconv.Atoi(fields[i+1])
				i++
			}
		case "seldepth":
			if i+1 < len(fields) {
				out.SelDepth, _ = strconv.Atoi(fields[i+1])
				i++
			}
		case "score":
			if i+2 < len(fields) {
				if fields[i+1] == "cp" {
					out.ScoreCP, _ = strconv.Atoi(fields[i+2])
					out.MateIn = 0
				} else if fields[i+1] == "mate" {
					out.MateIn, _ = strconv.Atoi(fields[i+2])
				}
				i += 2
			}
		case "nodes":
			if i+1 < len(fields) {
				out.Nodes, _ = strconv.ParseUint(fields[i+1], 10, 64)
				i++
			}
		case "nps":
			if i+1 < len(fields) {
				out.NPS, _ = strconv.ParseUint(fields[i+1], 10, 64)
				i++
			}
		case "tbhits":
			if i+1 < len(fields) {
				out.TBHits, _ = strconv.ParseUint(fields[i+1], 10, 64)
				i++
			}
		case "hashfull":
			if i+1 < len(fields) {
				out.HashFull, _ = strconv.Atoi(fields[i+1])
				i++
			}
		case "pv":
			if i+1 < len(fields) {
				out.PV = append([]string(nil), fields[i+1:]...)
				i = len(fields)
			}
		}
	}
}

func (mp *ManagedProcess) Terminate() {
	mp.mu.Lock()
	defer mp.mu.Unlock()
	fmt.Fprintln(mp.stdin, "quit")
	_ = mp.cmd.Wait()
}

type SMPCoordinator struct {
	workers   []*ManagedProcess
	tasks     chan SearchTask
	results   chan SearchOutcome
	telemetry SMPTelemetry
	wg        sync.WaitGroup
}

func NewSMPCoordinator(binPath string, workerCount int, hashPerWorkerMB int) (*SMPCoordinator, error) {
	if workerCount <= 0 {
		workerCount = runtime.NumCPU()
	}
	coord := &SMPCoordinator{
		workers: make([]*ManagedProcess, 0, workerCount),
		tasks:   make(chan SearchTask, workerCount*8),
		results: make(chan SearchOutcome, workerCount*8),
	}

	for i := 0; i < workerCount; i++ {
		w, err := spawnManagedProcess(i+1, binPath, hashPerWorkerMB)
		if err != nil {
			coord.Stop()
			return nil, err
		}
		coord.workers = append(coord.workers, w)
	}

	for _, w := range coord.workers {
		coord.wg.Add(1)
		go coord.workerLoop(w)
	}
	return coord, nil
}

func (c *SMPCoordinator) workerLoop(w *ManagedProcess) {
	defer c.wg.Done()
	for task := range c.tasks {
		c.telemetry.active.Add(1)
		ctx, cancel := context.WithTimeout(context.Background(), time.Duration(maxInt(task.MoveTimeMs*4, 5000))*time.Millisecond)
		res := w.RunTask(ctx, task)
		cancel()
		c.telemetry.active.Add(-1)
		c.telemetry.Record(res)
		c.results <- res
	}
}

func (c *SMPCoordinator) Submit(task SearchTask) {
	c.tasks <- task
}

func (c *SMPCoordinator) Results() <-chan SearchOutcome {
	return c.results
}

func (c *SMPCoordinator) Stats() TelemetrySnapshot {
	return c.telemetry.Snapshot()
}

func (c *SMPCoordinator) Stop() {
	close(c.tasks)
	c.wg.Wait()
	for _, w := range c.workers {
		w.Terminate()
	}
	close(c.results)
}

type EloResult struct {
	Wins       int
	Draws      int
	Losses     int
	ScoreRatio float64
	EloDiff    float64
	ErrorMargin float64
	LLR        float64
}

func CalculateEloAndSPRT(wins, draws, losses int, elo0, elo1 float64) EloResult {
	total := float64(wins + draws + losses)
	if total == 0 {
		return EloResult{}
	}
	score := (float64(wins) + 0.5*float64(draws)) / total
	clamped := math.Min(math.Max(score, 0.001), 0.999)
	eloDiff := -400.0 * math.Log10(1.0/clamped-1.0)

	wP := float64(wins) / total
	dP := float64(draws) / total
	lP := float64(losses) / total

	variance := wP*math.Pow(1.0-score, 2) + dP*math.Pow(0.5-score, 2) + lP*math.Pow(0.0-score, 2)
	stdDev := math.Sqrt(variance / total)
	minS := math.Max(score-1.96*stdDev, 0.001)
	maxS := math.Min(score+1.96*stdDev, 0.999)
	errMargin := 0.5 * ((-400.0 * math.Log10(1.0/maxS-1.0)) - (-400.0 * math.Log10(1.0/minS-1.0)))

	s0 := 1.0 / (1.0 + math.Pow(10.0, -elo0/400.0))
	s1 := 1.0 / (1.0 + math.Pow(10.0, -elo1/400.0))
	llr := total * (score*math.Log(s1/s0) + (1.0-score)*math.Log((1.0-s1)/(1.0-s0)))

	return EloResult{
		Wins:        wins,
		Draws:       draws,
		Losses:      losses,
		ScoreRatio:  score,
		EloDiff:     eloDiff,
		ErrorMargin: errMargin,
		LLR:         llr,
	}
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
