use crate::eval::NnueNet;
use crate::movegen::MoveList;
use crate::pos::{Move, Position};
use crate::search::{AtomicTT, Searcher};
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;
struct Rng(u64);
impl Rng {
#[inline(always)]
fn next(&mut self) -> u64 {
self.0 ^= self.0 << 13;
self.0 ^= self.0 >> 7;
self.0 ^= self.0 << 17;
self.0
}
}
#[inline(always)]
fn pack_position(pos: &Position, score_stm: i32, out: &mut Vec) {
let mut fw = [0u16; 32];
let mut fb = [0u16; 32];
let mut cnt = 0usize;
for p in 0..12usize {
let mut bb = pos.pieces[p];
let opp = if p < 6 { p + 6 } else { p - 6 };
while !bb.is_empty() && cnt < 32 {
let sq = bb.pop_lsb() as u16;
fw[cnt] = (p as u16) * 64 + (sq ^ 56);
fb[cnt] = (opp as u16) * 64 + sq;
cnt += 1;
}
}
let (us, them) = if pos.side == 0 { (&fw, &fb) } else { (&fb, &fw) };
out.push(cnt as u8);
out.extend_from_slice(&(score_stm.clamp(-3000, 3000) as i16).to_le_bytes());
for i in 0..cnt {
out.extend_from_slice(&us[i].to_le_bytes());
out.extend_from_slice(&them[i].to_le_bytes());
}
}
fn play_binary_game(
net: &NnueNet,
tt: &AtomicTT,
corr_hist: &mut Vec,
rng: &mut Rng,
max_nodes: u64,
buf: &mut Vec,
) -> usize {
let mut pos = Position::startpos();
let empty_hist = [[0i32; 64]; 12];
let mut list = MoveList::new();
let mut legal = [Move::NULL; 256];
let stop_flag = AtomicBool::new(false);
for _ in 0..6 {
list.len = 0;
pos.generate_moves(&mut list, false, Move::NULL, Move::NULL, Move::NULL, ∅_hist);
let mut l_cnt = 0;
for i in 0..list.len {
let m = list.list[i].mv;
let u = pos.make_move(m);
if !pos.in_check(pos.side ^ 1) {
legal[l_cnt] = m;
l_cnt += 1;
}
pos.unmake_move(m, u);
}
if l_cnt == 0 { return 0; }
pos.make_move(legal[(rng.next() as usize) % l_cnt]);
}
let mut samples = 0;
let mut win_streak = 0;
let mut draw_streak = 0;
for ply in 0..140 {
if pos.is_repetition() { break; }
let mut searcher = Searcher {
pos: &mut pos,
net,
tt,
killers: [[Move::NULL; 2]; 64],
history: [[0; 64]; 12],
countermoves: [[Move::NULL; 64]; 12],
corr_hist: std::mem::take(corr_hist),
eval_stack: [0; 64],
nodes: 0,
max_nodes,
start_time: Instant::now(),
time_limit_ms: 200,
stop: false,
global_stop: &stop_flag,
is_main: true,
};
let (best_mv, score, _) = searcher.search_root(6, 0);
*corr_hist = searcher.corr_hist;
if best_mv == Move::NULL { break; }
if score.abs() > 900 {
win_streak += 1;
if win_streak >= 4 { break; }
} else {
win_streak = 0;
}
if ply >= 40 && score.abs() <= 10 {
draw_streak += 1;
if draw_streak >= 8 { break; }
} else {
draw_streak = 0;
}
if ply >= 2 && !pos.in_check(pos.side) && score.abs() < 2500 {
pack_position(&pos, score, buf);
samples += 1;
}
pos.make_move(best_mv);
}
samples
}
pub fn run_native_selfplay(total_games: usize, threads: usize, out_bin: &str) {
let t0 = Instant::now();
let actual_threads = std::thread::available_parallelism()
.map(|n| n.get())
.unwrap_or(threads)
.max(threads);
let per_thread = total_games / actual_threads;
let counter = Arc::new(AtomicUsize::new(0));
let mut handles = Vec::new();
println!("[Turbo 64-bit Self-Play] Генерирую {} партий в {} потоках...", total_games, actual_threads);
for tid in 0..actual_threads {
let cnt = Arc::clone(&counter);
handles.push(thread::spawn(move || {
let net = NnueNet::load("custom_net.nnue");
let tt = AtomicTT::new(1 << 15);
let mut corr_hist = vec![0i32; 16384];
let mut rng = Rng(0x9E3779B97F4A7C15u64 ^ ((tid as u64 + 1) * 7919));
let mut local_buf = Vec::with_capacity(per_thread * 2000);
let mut total_pos = 0;
for g in 0..per_thread {
if (g & 63) == 0 {
tt.clear();
corr_hist.fill(0);
}
total_pos += play_binary_game(&net, &tt, &mut corr_hist, &mut rng, 1200, &mut local_buf);
let done = cnt.fetch_add(1, Ordering::Relaxed) + 1;
if done % 2500 == 0 {
println!("  [Прогресс] Партий: {}/{} | Скорость: {:.1} партий/сек", done, total_games, done as f64 / t0.elapsed().as_secs_f64());
}
}
(local_buf, total_pos)
}));
}
let file = OpenOptions::new().create(true).truncate(true).write(true).open(out_bin).unwrap();
let mut writer = BufWriter::new(file);
let mut all_pos = 0;
for h in handles {
let (buf, pos) = h.join().unwrap();
writer.write_all(&buf).unwrap();
all_pos += pos;
}
writer.flush().unwrap();
println!("[ГОТОВО!] {} партий ({} позиций) за {:.1} сек!", total_games, all_pos, t0.elapsed().as_secs_f64());
}
```

7. src/book.rs (без предупреждения об импорте BLACK)

```rust
use crate::pos::{Position, WHITE};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};
pub struct OpeningBook {
pub data: Vec,
pub loaded: bool,
}
impl OpeningBook {
pub fn load(path: &str) -> Self {
if let Ok(bytes) = fs::read(path) {
if bytes.len() >= 16 && bytes.len() % 16 == 0 {
return Self { data: bytes, loaded: true };
}
}
Self { data: Vec::new(), loaded: false }
}
pub fn probe(&self, pos: &Position) -> Option {
if !self.loaded { return None; }
let target_hash = pos.hash;
let count = self.data.len() / 16;
let mut lo = 0;
let mut hi = count;
while lo < hi {
let mid = (lo + hi) / 2;
let h = u64::from_be_bytes(self.data[mid * 16..mid * 16 + 8].try_into().unwrap());
if h < target_hash { lo = mid + 1; } else { hi = mid; }
}
let mut candidates: Vec<(u16, u32)> = Vec::new();
let mut total_w: u32 = 0;
let mut idx = lo;
while idx < count {
let off = idx * 16;
let h = u64::from_be_bytes(self.data[off..off + 8].try_into().unwrap());
if h != target_hash { break; }
let raw_mv = u16::from_be_bytes(self.data[off + 8..off + 10].try_into().unwrap());
let w = u16::from_be_bytes(self.data[off + 10..off + 12].try_into().unwrap()) as u32;
if w > 0 {
candidates.push((raw_mv, w));
total_w += w;
}
idx += 1;
}
if total_w == 0 { return None; }
let seed = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().subsec_nanos() as u32;
let mut pick = (seed ^ (target_hash as u32)) % total_w;
for (raw, w) in candidates {
if pick < w {
let to_f = raw & 0x7;
let to_r = (raw >> 3) & 0x7;
let from_f = (raw >> 6) & 0x7;
let from_r = (raw >> 9) & 0x7;
let promo = (raw >> 12) & 0x7;
let mut f1 = from_f;
let mut r1 = from_r;
let mut f2 = to_f;
let mut r2 = to_r;
if pos.side == WHITE && r1 == 0 && f1 == 4 {
if f2 == 7 && r2 == 0 { f2 = 6; }
else if f2 == 0 && r2 == 0 { f2 = 2; }
} else if pos.side != WHITE && r1 == 7 && f1 == 4 {
if f2 == 7 && r2 == 7 { f2 = 6; }
else if f2 == 0 && r2 == 7 { f2 = 2; }
}
let mut uci = format!(
"{}{}{}{}",
(f1 as u8 + b'a') as char,
(r1 as u8 + b'1') as char,
(f2 as u8 + b'a') as char,
(r2 as u8 + b'1') as char
);
match promo {
1 => uci.push('n'),
2 => uci.push('b'),
3 => uci.push('r'),
4 => uci.push('q'),
_ => {}
}
return Some(uci);
}
pick -= w;
}
None
}
}
