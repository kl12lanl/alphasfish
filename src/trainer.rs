use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

const IN_SZ: usize = 768;
const HID_SZ: usize = 256;

struct BinSample {
    us: Vec<u16>,
    them: Vec<u16>,
    target: f32,
}

fn load_binary_dataset(path: &str) -> Vec<BinSample> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(_) => return Vec::new(),
    };
    let mut reader = BufReader::new(file);
    let mut raw = Vec::new();
    if reader.read_to_end(&mut raw).is_err() { return Vec::new(); }

    let mut samples = Vec::with_capacity(raw.len() / 64);
    let mut idx = 0;
    while idx + 3 <= raw.len() {
        let cnt = raw[idx] as usize;
        let cp = i16::from_le_bytes([raw[idx + 1], raw[idx + 2]]) as f32;
        idx += 3;
        if cnt > 32 || idx + cnt * 4 > raw.len() { break; }

        let mut us = Vec::with_capacity(cnt);
        let mut them = Vec::with_capacity(cnt);
        for _ in 0..cnt {
            us.push(u16::from_le_bytes([raw[idx], raw[idx + 1]]));
            them.push(u16::from_le_bytes([raw[idx + 2], raw[idx + 3]]));
            idx += 4;
        }
        samples.push(BinSample { us, them, target: (cp / 400.0).tanh() });
    }
    samples
}

pub fn run_native_trainer(bin_path: &str, out_nnue: &str) {
    let t0 = Instant::now();
    let samples = load_binary_dataset(bin_path);
    let n = samples.len();
    if n == 0 {
        println!("[-] Бинарный датасет '{}' пуст.", bin_path);
        return;
    }
    println!("[Adam Trainer] Загружено {} бинарных позиций. Запускаю 20 эпох...", n);

    let mut seed: u64 = 1337;
    let mut rng = || -> f32 {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        ((seed % 10000) as f32 / 5000.0 - 1.0) * 0.05
    };

    let mut w1: Vec<f32> = (0..IN_SZ * HID_SZ).map(|_| rng()).collect();
    let mut m_w1 = vec![0.0f32; IN_SZ * HID_SZ];
    let mut v_w1 = vec![0.0f32; IN_SZ * HID_SZ];

    let mut b1 = vec![0.0f32; HID_SZ];
    let mut m_b1 = vec![0.0f32; HID_SZ];
    let mut v_b1 = vec![0.0f32; HID_SZ];

    let mut w2: Vec<f32> = (0..HID_SZ * 2).map(|_| rng()).collect();
    let mut m_w2 = vec![0.0f32; HID_SZ * 2];
    let mut v_w2 = vec![0.0f32; HID_SZ * 2];

    let mut b2 = 0.0f32;
    let mut m_b2 = 0.0f32;
    let mut v_b2 = 0.0f32;

    let mut order: Vec<usize> = (0..n).collect();
    let mut step = 0.0f32;

    for ep in 1..=20 {
        for i in (1..n).rev() {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            order.swap(i, (seed as usize) % (i + 1));
        }

        let mut loss_sum = 0.0f32;
        let (mut hu, mut ht) = ([0.0f32; HID_SZ], [0.0f32; HID_SZ]);

        for &idx in &order {
            step += 1.0;
            let lr = 0.0015 * (1.0 - 0.999_f32.powf(step)).sqrt() / (1.0 - 0.9_f32.powf(step));
            let s = &samples[idx];

            hu.copy_from_slice(&b1);
            ht.copy_from_slice(&b1);
            for &f in &s.us {
                let off = f as usize * HID_SZ;
                for j in 0..HID_SZ { hu[j] += w1[off + j]; }
            }
            for &f in &s.them {
                let off = f as usize * HID_SZ;
                for j in 0..HID_SZ { ht[j] += w1[off + j]; }
            }

            let mut sum = b2;
            for j in 0..HID_SZ {
                sum += hu[j].clamp(0.0, 1.0) * w2[j] + ht[j].clamp(0.0, 1.0) * w2[HID_SZ + j];
            }

            let pred = sum.tanh();
            let diff = pred - s.target;
            loss_sum += diff * diff;

            let dout = 2.0 * diff * (1.0 - pred * pred);
            m_b2 = 0.9 * m_b2 + 0.1 * dout;
            v_b2 = 0.999 * v_b2 + 0.001 * dout * dout;
            b2 -= lr * m_b2 / (v_b2.sqrt() + 1e-8);

            for j in 0..HID_SZ {
                let (au, at) = (hu[j].clamp(0.0, 1.0), ht[j].clamp(0.0, 1.0));
                let (w2u, w2t) = (w2[j], w2[HID_SZ + j]);

                let g_w2u = dout * au;
                m_w2[j] = 0.9 * m_w2[j] + 0.1 * g_w2u;
                v_w2[j] = 0.999 * v_w2[j] + 0.001 * g_w2u * g_w2u;
                w2[j] -= lr * m_w2[j] / (v_w2[j].sqrt() + 1e-8);

                let g_w2t = dout * at;
                m_w2[HID_SZ + j] = 0.9 * m_w2[HID_SZ + j] + 0.1 * g_w2t;
                v_w2[HID_SZ + j] = 0.999 * v_w2[HID_SZ + j] + 0.001 * g_w2t * g_w2t;
                w2[HID_SZ + j] -= lr * m_w2[HID_SZ + j] / (v_w2[HID_SZ + j].sqrt() + 1e-8);

                let gu = if hu[j] > 0.0 && hu[j] < 1.0 { dout * w2u } else { 0.0 };
                let gt = if ht[j] > 0.0 && ht[j] < 1.0 { dout * w2t } else { 0.0 };
                let gb = gu + gt;

                m_b1[j] = 0.9 * m_b1[j] + 0.1 * gb;
                v_b1[j] = 0.999 * v_b1[j] + 0.001 * gb * gb;
                b1[j] -= lr * m_b1[j] / (v_b1[j].sqrt() + 1e-8);

                if gu != 0.0 {
                    for &f in &s.us {
                        let k = f as usize * HID_SZ + j;
                        m_w1[k] = 0.9 * m_w1[k] + 0.1 * gu;
                        v_w1[k] = 0.999 * v_w1[k] + 0.001 * gu * gu;
                        w1[k] -= lr * m_w1[k] / (v_w1[k].sqrt() + 1e-8);
                    }
                }
                if gt != 0.0 {
                    for &f in &s.them {
                        let k = f as usize * HID_SZ + j;
                        m_w1[k] = 0.9 * m_w1[k] + 0.1 * gt;
                        v_w1[k] = 0.999 * v_w1[k] + 0.001 * gt * gt;
                        w1[k] -= lr * m_w1[k] / (v_w1[k].sqrt() + 1e-8);
                    }
                }
            }
        }
        if ep % 5 == 0 || ep == 1 {
            println!("  Эпоха {}/20 | Adam MSE Loss: {:.5}", ep, loss_sum / n as f32);
        }
    }

    let mut w = BufWriter::new(File::create(out_nnue).unwrap());
    for &v in &w1 { w.write_all(&((v * 127.0).round().clamp(-32000.0, 32000.0) as i16).to_le_bytes()).unwrap(); }
    for &v in &b1 { w.write_all(&((v * 127.0).round().clamp(-32000.0, 32000.0) as i16).to_le_bytes()).unwrap(); }
    for &v in &w2 { w.write_all(&((v * 1000.0).round().clamp(-32000.0, 32000.0) as i16).to_le_bytes()).unwrap(); }
    w.write_all(&((b2 * 64000.0).round() as i32).to_le_bytes()).unwrap();
    w.flush().unwrap();
    println!("[ГОТОВО!] Веса '{}' обучены оптимизатором Adam за {:.1} сек!", out_nnue, t0.elapsed().as_secs_f64());
}
