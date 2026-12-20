import java.io.*;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.*;
import java.util.concurrent.*;

public class AlphaFishGUI {

    public static class EngineOptions {
        public String binaryPath = "./alphafish_bin";
        public int hashMb = 128;
        public int threads = 1;
        public boolean ownBook = true;
        public boolean syzygyEnabled = true;
        public int maxSearchDepth = 150;
    }

    public static class SearchMetrics {
        public String bestMove = "0000";
        public String ponderMove = "";
        public int scoreCp = 0;
        public int mateIn = 0;
        public int depth = 0;
        public long nodes = 0;
        public long nps = 0;
        public long tbHits = 0;
        public List<String> pv = new ArrayList<>();

        @Override
        public String toString() {
            String evalStr = (mateIn != 0) ? ("M" + mateIn) : String.format("%+d cp", scoreCp);
            return String.format("Move: %s | Eval: %s | Depth: %d | Nodes: %d | NPS: %d | PV: %s",
                    bestMove, evalStr, depth, nodes, nps, String.join(" ", pv));
        }
    }

    private final EngineOptions options;
    private Process process;
    private BufferedWriter stdin;
    private BufferedReader stdout;

    public AlphaFishGUI(EngineOptions options) {
        this.options = options;
    }

    public synchronized void start() throws IOException {
        ProcessBuilder pb = new ProcessBuilder(options.binaryPath);
        pb.redirectErrorStream(true);
        this.process = pb.start();
        this.stdin = new BufferedWriter(new OutputStreamWriter(process.getOutputStream(), StandardCharsets.UTF_8));
        this.stdout = new BufferedReader(new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8));

        sendCommand("uci");
        waitForToken("uciok");

        sendCommand("setoption name Hash value " + options.hashMb);
        sendCommand("setoption name Threads value " + options.threads);
        sendCommand("setoption name OwnBook value " + options.ownBook);
        sendCommand("setoption name SyzygyEnabled value " + options.syzygyEnabled);
        sendCommand("isready");
        waitForToken("readyok");
    }

    public synchronized void sendCommand(String cmd) throws IOException {
        stdin.write(cmd);
        stdin.newLine();
        stdin.flush();
    }

    private void waitForToken(String expected) throws IOException {
        String line;
        while ((line = stdout.readLine()) != null) {
            if (line.trim().equals(expected)) {
                return;
            }
        }
        throw new EOFException("Engine closed stream before sending: " + expected);
    }

    public synchronized SearchMetrics analyzePosition(String fen, List<String> moves, int moveTimeMs) throws IOException {
        sendCommand("ucinewgame");
        StringBuilder posCmd = new StringBuilder("position ");
        if (fen == null || fen.isEmpty() || fen.equals("startpos")) {
            posCmd.append("startpos");
        } else {
            posCmd.append("fen ").append(fen);
        }
        if (moves != null && !moves.isEmpty()) {
            posCmd.append(" moves ").append(String.join(" ", moves));
        }
        sendCommand(posCmd.toString());
        sendCommand("go movetime " + Math.max(moveTimeMs, 10));

        SearchMetrics metrics = new SearchMetrics();
        String line;
        while ((line = stdout.readLine()) != null) {
            String trimmed = line.trim();
            if (trimmed.startsWith("info ")) {
                parseInfoLine(trimmed, metrics);
            } else if (trimmed.startsWith("bestmove ")) {
                String[] parts = trimmed.split("\\s+");
                if (parts.length >= 2) {
                    metrics.bestMove = parts[1];
                }
                if (parts.length >= 4 && parts[2].equals("ponder")) {
                    metrics.ponderMove = parts[3];
                }
                break;
            }
        }
        return metrics;
    }

    private void parseInfoLine(String line, SearchMetrics m) {
        String[] tokens = line.split("\\s+");
        for (int i = 1; i < tokens.length; i++) {
            switch (tokens[i]) {
                case "depth":
                    if (i + 1 < tokens.length) m.depth = Integer.parseInt(tokens[++i]);
                    break;
                case "score":
                    if (i + 2 < tokens.length) {
                        String type = tokens[++i];
                        int val = Integer.parseInt(tokens[++i]);
                        if (type.equals("cp")) {
                            m.scoreCp = val;
                            m.mateIn = 0;
                        } else if (type.equals("mate")) {
                            m.mateIn = val;
                        }
                    }
                    break;
                case "nodes":
                    if (i + 1 < tokens.length) m.nodes = Long.parseLong(tokens[++i]);
                    break;
                case "nps":
                    if (i + 1 < tokens.length) m.nps = Long.parseLong(tokens[++i]);
                    break;
                case "tbhits":
                    if (i + 1 < tokens.length) m.tbHits = Long.parseLong(tokens[++i]);
                    break;
                case "pv":
                    m.pv.clear();
                    for (int j = i + 1; j < tokens.length; j++) {
                        m.pv.add(tokens[j]);
                    }
                    return;
            }
        }
    }

    public synchronized void stop() {
        try {
            if (stdin != null) {
                sendCommand("quit");
            }
            if (process != null) {
                process.waitFor(2, TimeUnit.SECONDS);
                process.destroyForcibly();
            }
        } catch (Exception ignored) {
        }
    }

    public static void main(String[] args) {
        EngineOptions opts = new EngineOptions();
        if (args.length > 0) {
            opts.binaryPath = args[0];
        }

        File bin = new File(opts.binaryPath);
        if (!bin.exists()) {
            System.out.println("[AlphaFish Java UCI Bridge] Binary not found at: " + opts.binaryPath + " (ready for UCI GUI)");
            return;
        }

        AlphaFishGUI bridge = new AlphaFishGUI(opts);
        try {
            System.out.println("[AlphaFish Java UCI Bridge] Starting session at " + Instant.now());
            bridge.start();
            SearchMetrics res = bridge.analyzePosition("startpos", Collections.emptyList(), 250);
            System.out.println("[AlphaFish Java UCI Bridge] " + res);
        } catch (Exception e) {
            System.err.println("[AlphaFish Java UCI Bridge] Error: " + e.getMessage());
        } finally {
            bridge.stop();
        }
    }
}
