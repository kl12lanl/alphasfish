use crate::pos::Position;

pub fn probe_syzygy_online(pos: &Position) -> Option<String> {
    if pos.occ[2].count() > 7 {
        return None;
    }
    let fen = pos.to_fen().replace(' ', "_");
    let url = format!("https://lichess.ovh{}", fen);
    let resp = ureq::get(&url)
        .timeout(std::time::Duration::from_millis(450))
        .call()
        .ok()?;
    let body = resp.into_string().ok()?;
    let idx = body.find("\"uci\":\"")?;
    let rest = &body[idx + 7..];
    let end = rest.find('"')?;
    let uci = &rest[..end];
    if uci.len() >= 4 {
        Some(uci.to_string())
    } else {
        None
    }
}
