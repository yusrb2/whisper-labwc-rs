use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

pub const WHISPER_PORT: u16 = 8178;

#[derive(Debug, Clone)]
pub struct WhisperParams {
    pub language: &'static str,
    pub beam_size: u8,
    pub best_of: u8,
    pub max_tokens: u16,
    pub max_context: i32,
    pub audio_ctx: u16,
    pub no_timestamps: bool,
    pub temperature: &'static str,
    pub temperature_inc: &'static str,
    pub entropy_thold: Option<&'static str>,
    pub logprob_thold: Option<&'static str>,
    pub no_speech_thold: &'static str,
    pub prompt: &'static str,
}

impl WhisperParams {
    pub fn dictation_default() -> Self {
        Self {
            language: "id",
            beam_size: 1,
            best_of: 1,
            max_tokens: 48,
            max_context: 0,
            audio_ctx: 256,
            no_timestamps: true,
            temperature: "0.0",
            temperature_inc: "0.0",
            entropy_thold: Some("2.40"),
            logprob_thold: Some("-1.00"),
            no_speech_thold: "0.65",
            prompt: "Buka, tutup, cari, browser, terminal, tab, youtube, wikipedia, google, whatsapp, config.",
        }
    }

    pub fn wake_word_default() -> Self {
        Self {
            language: "id",
            beam_size: 1,
            best_of: 1,
            max_tokens: 8,
            max_context: 0,
            audio_ctx: 192,
            no_timestamps: true,
            temperature: "0.0",
            temperature_inc: "0.0",
            entropy_thold: Some("2.40"),
            logprob_thold: Some("-1.00"),
            no_speech_thold: "0.60",
            prompt: "Halo sistem, hai komputer, komputer, oke asisten, halo ai.",
        }
    }
}

pub fn is_server_ready(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(300)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(400)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(400)));
    if stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return false;
    }
    let mut buf = [0u8; 512];
    match stream.read(&mut buf) {
        Ok(n) if n > 0 => {
            let head = String::from_utf8_lossy(&buf[..n]);
            head.starts_with("HTTP/1.") && head.contains(" 200 ")
        }
        _ => false,
    }
}

fn push_form_field(body: &mut Vec<u8>, boundary: &str, name: &str, val: &str) {
    body.extend_from_slice(b"--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"");
    body.extend_from_slice(name.as_bytes());
    body.extend_from_slice(b"\"\r\n\r\n");
    body.extend_from_slice(val.as_bytes());
    body.extend_from_slice(b"\r\n");
}

fn decode_chunked(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < raw.len() {
        let Some(rel_crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = String::from_utf8_lossy(&raw[pos..pos + rel_crlf]);
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(hex_part, 16) else {
            break;
        };
        pos += rel_crlf + 2;
        if chunk_len == 0 || pos + chunk_len > raw.len() {
            break;
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len + 2;
    }
    out
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn parse_json_string(b: &[u8], mut i: usize) -> Option<(String, usize)> {
    if i >= b.len() || b[i] != b'"' {
        return None;
    }
    i += 1;
    let mut out = String::new();
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            return Some((out, i + 1));
        }
        if c == b'\\' {
            i += 1;
            if i >= b.len() {
                return None;
            }
            match b[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if i + 4 >= b.len() {
                        return None;
                    }
                    let hex = std::str::from_utf8(&b[i + 1..i + 5]).ok()?;
                    let code = u32::from_str_radix(hex, 16).ok()?;
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                    i += 4;
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            let start = i;
            while i < b.len() && b[i] != b'"' && b[i] != b'\\' {
                i += 1;
            }
            out.push_str(&String::from_utf8_lossy(&b[start..i]));
        }
    }
    None
}

fn parse_json_number(b: &[u8], i: usize) -> Option<(f64, usize)> {
    let mut end = i;
    while end < b.len()
        && matches!(
            b[end],
            b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'
        )
    {
        end += 1;
    }
    if end == i {
        return None;
    }
    let val = std::str::from_utf8(&b[i..end]).ok()?.parse::<f64>().ok()?;
    Some((val, end))
}

fn skip_json_value(b: &[u8], i: usize) -> Option<usize> {
    let i = skip_ws(b, i);
    if i >= b.len() {
        return None;
    }
    match b[i] {
        b'"' => parse_json_string(b, i).map(|(_, next)| next),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut pos = i;
            let mut in_str = false;
            while pos < b.len() {
                let c = b[pos];
                if in_str {
                    if c == b'\\' {
                        pos += 2;
                        continue;
                    } else if c == b'"' {
                        in_str = false;
                    }
                } else {
                    match c {
                        b'"' => in_str = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return Some(pos + 1);
                            }
                        }
                        _ => {}
                    }
                }
                pos += 1;
            }
            None
        }
        _ => {
            let mut pos = i;
            while pos < b.len() && !matches!(b[pos], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                pos += 1;
            }
            Some(pos)
        }
    }
}

#[derive(Debug, Default)]
struct SegmentMeta {
    text: String,
    avg_logprob: Option<f64>,
    no_speech_prob: Option<f64>,
}

fn parse_segment_object(b: &[u8], mut i: usize) -> Option<(SegmentMeta, usize)> {
    i = skip_ws(b, i);
    if i >= b.len() || b[i] != b'{' {
        return None;
    }
    i += 1;
    let mut seg = SegmentMeta::default();
    while i < b.len() {
        i = skip_ws(b, i);
        if i >= b.len() {
            return None;
        }
        if b[i] == b'}' {
            return Some((seg, i + 1));
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        let (key, next_i) = parse_json_string(b, i)?;
        i = skip_ws(b, next_i);
        if i >= b.len() || b[i] != b':' {
            return None;
        }
        i = skip_ws(b, i + 1);
        match key.as_str() {
            "text" => {
                let (val, n) = parse_json_string(b, i)?;
                seg.text = val;
                i = n;
            }
            "avg_logprob" => {
                if let Some((v, n)) = parse_json_number(b, i) {
                    seg.avg_logprob = Some(v);
                    i = n;
                } else {
                    i = skip_json_value(b, i)?;
                }
            }
            "no_speech_prob" => {
                if let Some((v, n)) = parse_json_number(b, i) {
                    seg.no_speech_prob = Some(v);
                    i = n;
                } else {
                    i = skip_json_value(b, i)?;
                }
            }
            _ => {
                i = skip_json_value(b, i)?;
            }
        }
    }
    None
}

/// Parses `verbose_json` output from whisper-server, filtering low-confidence / non-speech segments.
/// Falls back cleanly to top-level `"text"` or trimmed plain text if `"segments"` is absent.
pub fn parse_whisper_response(body: &str) -> String {
    parse_whisper_response_with_mode(body, false)
}

pub fn parse_whisper_wake_response(body: &str) -> String {
    parse_whisper_response_with_mode(body, true)
}

fn parse_whisper_response_with_mode(body: &str, wake_mode: bool) -> String {
    let trimmed = body.trim();
    if !trimmed.starts_with('{') {
        return trimmed.to_string();
    }

    let b = trimmed.as_bytes();
    let mut i = skip_ws(b, 0) + 1;
    let mut segments: Option<Vec<SegmentMeta>> = None;
    let mut top_text: Option<String> = None;

    while i < b.len() {
        i = skip_ws(b, i);
        if i >= b.len() || b[i] == b'}' {
            break;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        let Some((key, next_i)) = parse_json_string(b, i) else {
            break;
        };
        i = skip_ws(b, next_i);
        if i >= b.len() || b[i] != b':' {
            break;
        }
        i = skip_ws(b, i + 1);
        if key == "segments" && i < b.len() && b[i] == b'[' {
            i += 1;
            let mut list = Vec::new();
            while i < b.len() {
                i = skip_ws(b, i);
                if i >= b.len() {
                    break;
                }
                if b[i] == b']' {
                    i += 1;
                    break;
                }
                if b[i] == b',' {
                    i += 1;
                    continue;
                }
                if let Some((seg, n)) = parse_segment_object(b, i) {
                    list.push(seg);
                    i = n;
                } else if let Some(n) = skip_json_value(b, i) {
                    i = n;
                } else {
                    break;
                }
            }
            segments = Some(list);
        } else if key == "text" {
            if let Some((t, n)) = parse_json_string(b, i) {
                top_text = Some(t);
                i = n;
            } else if let Some(n) = skip_json_value(b, i) {
                i = n;
            } else {
                break;
            }
        } else if let Some(n) = skip_json_value(b, i) {
            i = n;
        } else {
            break;
        }
    }

    if let Some(segs) = segments {
        let kept: Vec<&str> = segs
            .iter()
            .filter(|s| {
                let nsp = s.no_speech_prob.unwrap_or(0.0);
                let lp = s.avg_logprob.unwrap_or(0.0);
                if wake_mode {
                    if nsp >= 0.78 || lp < -1.80 {
                        return false;
                    }
                } else {
                    if nsp >= 0.72 {
                        return false;
                    }
                    if lp < -1.25 {
                        return false;
                    }
                    if lp < -1.05 && nsp >= 0.45 {
                        return false;
                    }
                }
                !s.text.trim().is_empty()
            })
            .map(|s| s.text.trim())
            .collect();
        return kept.join(" ");
    }

    top_text.map(|s| s.trim().to_string()).unwrap_or_default()
}

pub fn build_inference_multipart(wav_bytes: &[u8], boundary: &str, params: &WhisperParams) -> Vec<u8> {
    let mut body = Vec::with_capacity(wav_bytes.len() + 2048);

    body.extend_from_slice(b"--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(
        b"\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
    );
    body.extend_from_slice(wav_bytes);
    body.extend_from_slice(b"\r\n");

    push_form_field(&mut body, boundary, "language", params.language);
    push_form_field(&mut body, boundary, "beam_size", &params.beam_size.to_string());
    push_form_field(&mut body, boundary, "best_of", &params.best_of.to_string());
    push_form_field(&mut body, boundary, "max_context", &params.max_context.to_string());
    push_form_field(&mut body, boundary, "audio_ctx", &params.audio_ctx.to_string());
    push_form_field(
        &mut body,
        boundary,
        "no_timestamps",
        if params.no_timestamps { "true" } else { "false" },
    );
    push_form_field(&mut body, boundary, "temperature", params.temperature);
    push_form_field(&mut body, boundary, "temperature_inc", params.temperature_inc);
    if let Some(et) = params.entropy_thold {
        push_form_field(&mut body, boundary, "entropy_thold", et);
    }
    if let Some(lpt) = params.logprob_thold {
        push_form_field(&mut body, boundary, "logprob_thold", lpt);
    }
    push_form_field(&mut body, boundary, "no_speech_thold", params.no_speech_thold);
    push_form_field(&mut body, boundary, "no_language_probabilities", "true");
    push_form_field(&mut body, boundary, "prompt", params.prompt);
    push_form_field(&mut body, boundary, "response_format", "verbose_json");

    body.extend_from_slice(b"--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(b"--\r\n");
    body
}

pub fn infer_http(wav_path: &Path, port: u16, params: &WhisperParams) -> Result<String, String> {
    let wav_bytes = fs::read(wav_path).map_err(|e| format!("read wav failed: {e}"))?;
    infer_http_wav_bytes(&wav_bytes, port, params, false)
}

pub fn infer_http_wake_bytes(
    wav_bytes: &[u8],
    port: u16,
    params: &WhisperParams,
) -> Result<String, String> {
    infer_http_wav_bytes(wav_bytes, port, params, true)
}

fn infer_http_once(
    port: u16,
    header: &str,
    body: &[u8],
    wake_mode: bool,
) -> Result<String, String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(800))
        .map_err(|e| format!("connect failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(8000)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(1500)));

    stream
        .write_all(header.as_bytes())
        .and_then(|_| stream.write_all(body))
        .map_err(|e| format!("write failed: {e}"))?;

    let mut resp = Vec::new();
    stream
        .read_to_end(&mut resp)
        .map_err(|e| format!("read failed: {e}"))?;

    if resp.is_empty() {
        return Err("empty HTTP response (server busy/restarting)".to_string());
    }
    let Some(hdr_end) = resp.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err("invalid HTTP response (incomplete header)".to_string());
    };
    let hdr_str = String::from_utf8_lossy(&resp[..hdr_end]);
    if !hdr_str.contains("200 OK") {
        return Err(format!("HTTP error: {}", hdr_str.lines().next().unwrap_or("")));
    }
    let raw_body = &resp[hdr_end + 4..];
    if hdr_str.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        let decoded = decode_chunked(raw_body);
        let text_body = String::from_utf8_lossy(&decoded);
        Ok(parse_whisper_response_with_mode(&text_body, wake_mode))
    } else {
        let text_body = String::from_utf8_lossy(raw_body);
        Ok(parse_whisper_response_with_mode(&text_body, wake_mode))
    }
}

fn infer_http_wav_bytes(
    wav_bytes: &[u8],
    port: u16,
    params: &WhisperParams,
    wake_mode: bool,
) -> Result<String, String> {
    let boundary = "----voice_rs_boundary_918273";
    let body = build_inference_multipart(wav_bytes, boundary, params);
    let header = format!(
        "POST /inference HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );

    match infer_http_once(port, &header, &body, wake_mode) {
        Ok(text) => Ok(text),
        Err(err)
            if err.contains("empty HTTP")
                || err.contains("invalid HTTP")
                || err.contains("503") =>
        {
            std::thread::sleep(Duration::from_millis(250));
            infer_http_once(port, &header, &body, wake_mode)
        }
        Err(err) => Err(err),
    }
}

/// Applies a ~105 Hz 1-pole high-pass filter (at 16 kHz) to remove DC offset and sub-bass mic rumble.
pub fn pcm_hp_filter(bytes: &[u8]) -> Vec<u8> {
    let sample_count = bytes.len() / 2;
    let mut out = Vec::with_capacity(sample_count * 2);
    let mut prev_x = 0.0_f64;
    let mut prev_y = 0.0_f64;
    for chunk in bytes.chunks_exact(2) {
        let x = i16::from_le_bytes([chunk[0], chunk[1]]) as f64;
        let y = 0.96 * (prev_y + x - prev_x);
        prev_x = x;
        prev_y = y;
        let s = y.clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Computes high-pass filtered `(rms_db, peak_db)` from little-endian 16-bit PCM bytes with zero heap allocation.
pub fn pcm_hp_levels_db(bytes: &[u8]) -> (f64, f64) {
    let sample_count = bytes.len() / 2;
    if sample_count == 0 {
        return (-99.0, -99.0);
    }
    let mut prev_x = 0.0_f64;
    let mut prev_y = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f64;
    for chunk in bytes.chunks_exact(2) {
        let x = i16::from_le_bytes([chunk[0], chunk[1]]) as f64;
        let y = 0.96 * (prev_y + x - prev_x);
        prev_x = x;
        prev_y = y;
        let s = y.clamp(-32768.0, 32767.0);
        let abs_s = s.abs();
        if abs_s > peak {
            peak = abs_s;
        }
        sum_sq += s * s;
    }
    let peak_db = if peak > 0.0 {
        20.0 * (peak / 32768.0).log10()
    } else {
        -99.0
    };
    let rms = (sum_sq / sample_count as f64).sqrt();
    let rms_db = if rms > 0.0 {
        20.0 * (rms / 32768.0).log10()
    } else {
        -99.0
    };
    (rms_db, peak_db)
}

/// Writes a canonical 44-byte RIFF/WAV header + high-pass filtered PCM from a circular buffer
/// directly into `out`, reusing `out`'s existing heap allocation.
pub fn write_ring_wav_hp_into(
    ring: &[u8],
    ring_pos: usize,
    ring_filled: usize,
    sample_rate: u32,
    out: &mut Vec<u8>,
) {
    out.clear();
    let pcm_len = if ring_filled < ring.len() {
        ring_filled & !1
    } else {
        ring.len() & !1
    };
    let byte_rate = sample_rate * 2;
    let data_len = pcm_len as u32;
    out.reserve(44 + pcm_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());

    let mut prev_x = 0.0_f64;
    let mut prev_y = 0.0_f64;
    let mut push_slice = |slice: &[u8]| {
        for chunk in slice.chunks_exact(2) {
            let x = i16::from_le_bytes([chunk[0], chunk[1]]) as f64;
            let y = 0.96 * (prev_y + x - prev_x);
            prev_x = x;
            prev_y = y;
            let s = y.clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&s.to_le_bytes());
        }
    };
    if ring_filled < ring.len() {
        push_slice(&ring[..pcm_len]);
    } else {
        let tail = &ring[ring_pos..];
        let head_len = pcm_len.saturating_sub(tail.len());
        push_slice(tail);
        push_slice(&ring[..head_len]);
    }
}

pub fn parse_meminfo_available_mb(content: &str) -> Option<u64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

/// Reads available system memory in MiB from `/proc/meminfo` (zero forks).
pub fn mem_available_mb() -> Option<u64> {
    let content = fs::read_to_string("/proc/meminfo").ok()?;
    parse_meminfo_available_mb(&content)
}

pub fn parse_thermal_millideg_c(raw: &str) -> Option<i32> {
    let milli: i32 = raw.trim().parse().ok()?;
    if milli > 1000 {
        Some(milli / 1000)
    } else {
        Some(milli)
    }
}

/// Reads CPU package temperature (°C) from `/sys/class/thermal/thermal_zone*` (`x86_pkg_temp`/`TCPU`).
pub fn system_temp_c() -> Option<i32> {
    let mut max_temp: Option<i32> = None;
    for idx in 0..16 {
        let base = format!("/sys/class/thermal/thermal_zone{idx}");
        let Ok(kind) = fs::read_to_string(format!("{base}/type")) else {
            continue;
        };
        let kt = kind.trim();
        if kt == "x86_pkg_temp" || kt == "TCPU" {
            if let Ok(raw_t) = fs::read_to_string(format!("{base}/temp")) {
                if let Some(c) = parse_thermal_millideg_c(&raw_t) {
                    max_temp = Some(max_temp.map_or(c, |m| m.max(c)));
                }
            }
        }
    }
    max_temp
}

/// Wraps little-endian 16-bit mono PCM bytes with a canonical 44-byte RIFF/WAV header.
pub fn wrap_pcm_as_wav(pcm: &[u8], sample_rate: u32) -> Vec<u8> {
    let data_len = (pcm.len() & !1) as u32;
    let byte_rate = sample_rate * 2;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&pcm[..data_len as usize]);
    out
}

/// Computes `(rms_db, peak_db)` from little-endian 16-bit PCM bytes.
pub fn pcm_levels_db(bytes: &[u8]) -> (f64, f64) {
    let sample_count = bytes.len() / 2;
    if sample_count == 0 {
        return (-99.0, -99.0);
    }
    let mut sum_sq: f64 = 0.0;
    let mut peak: i32 = 0;
    for chunk in bytes.chunks_exact(2) {
        let s = i16::from_le_bytes([chunk[0], chunk[1]]) as i32;
        let abs_s = s.abs();
        if abs_s > peak {
            peak = abs_s;
        }
        let f = s as f64;
        sum_sq += f * f;
    }
    let peak_db = if peak > 0 {
        20.0 * (peak as f64 / 32768.0).log10()
    } else {
        -99.0
    };
    let rms = (sum_sq / sample_count as f64).sqrt();
    let rms_db = if rms > 0.0 {
        20.0 * (rms / 32768.0).log10()
    } else {
        -99.0
    };
    (rms_db, peak_db)
}

/// Reads either the full PCM payload (skipping 44-byte WAV header) or the last `tail_bytes`,
/// returning raw `(rms_db, peak_db)`.
pub fn wav_levels_db(wav_path: &Path, tail_bytes: Option<usize>) -> Option<(f64, f64)> {
    wav_levels_inner(wav_path, tail_bytes, false)
}

/// Same as `wav_levels_db` but strips DC offset and sub-bass mic rumble via `pcm_hp_filter`.
pub fn wav_hp_levels_db(wav_path: &Path, tail_bytes: Option<usize>) -> Option<(f64, f64)> {
    wav_levels_inner(wav_path, tail_bytes, true)
}

fn wav_levels_inner(wav_path: &Path, tail_bytes: Option<usize>, highpass: bool) -> Option<(f64, f64)> {
    let mut f = File::open(wav_path).ok()?;
    let len = f.metadata().ok()?.len() as usize;
    if len <= 44 {
        return Some((-99.0, -99.0));
    }
    let pcm_len = len - 44;
    let to_read = match tail_bytes {
        Some(t) if t < pcm_len => t & !1,
        _ => pcm_len & !1,
    };
    if to_read == 0 {
        return Some((-99.0, -99.0));
    }
    let start = len - to_read;
    f.seek(SeekFrom::Start(start as u64)).ok()?;
    let mut buf = vec![0u8; to_read];
    f.read_exact(&mut buf).ok()?;
    Some(if highpass {
        pcm_hp_levels_db(&buf)
    } else {
        pcm_levels_db(&buf)
    })
}

pub fn notify_async(app: &str, replace_id: &str, timeout_ms: u32, title: &str, body: &str, dry_run: bool) {
    if dry_run {
        println!("DRY_RUN_NOTIFY [{title}]: {body}");
        return;
    }
    let _ = Command::new("notify-send")
        .args(["-r", replace_id, "-a", app, "-t", &timeout_ms.to_string(), title, body])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

pub fn play_sound_async(path: &str, dry_run: bool) {
    if dry_run {
        return;
    }
    let _ = Command::new("timeout")
        .args(["2", "pw-play", path])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

pub fn pid_is_alive(pid: u32) -> bool {
    let stat_path = format!("/proc/{pid}/stat");
    let Ok(stat) = fs::read_to_string(stat_path) else {
        return false;
    };
    // Process state is the char right after ") "
    if let Some(idx) = stat.rfind(") ") {
        if let Some(state_ch) = stat.as_bytes().get(idx + 2) {
            return *state_ch != b'Z' && *state_ch != b'X';
        }
    }
    true
}

pub fn read_pid_alive(pid_file: &Path) -> Option<u32> {
    let s = fs::read_to_string(pid_file).ok()?;
    let pid: u32 = s.trim().parse().ok()?;
    if pid_is_alive(pid) {
        Some(pid)
    } else {
        None
    }
}

pub fn posix_kill(pid: u32, sig: i32) {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    unsafe {
        let _ = kill(pid as i32, sig);
    }
}

pub fn command_exists(bin: &str) -> bool {
    if bin.contains('/') {
        return Path::new(bin).is_file();
    }
    let Ok(path_var) = std::env::var("PATH") else {
        return false;
    };
    path_var.split(':').any(|dir| {
        let cand = Path::new(dir).join(bin);
        cand.is_file()
    })
}

pub fn spawn_detached(prog: &str, args: &[&str]) -> bool {
    Command::new(prog)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .is_ok()
}

pub fn spawn_shell_detached(sh_cmd: &str) -> bool {
    spawn_detached("bash", &["-c", sh_cmd])
}

/// Finds running PIDs via `/proc` matching `comm` exactly (or prefix when `prefix_match` and len >= 4).
pub fn proc_pids_by_comm(targets: &[&str], prefix_match: bool) -> Vec<u32> {
    let mut pids = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return pids;
    };
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(name_str) = fname.to_str() else {
            continue;
        };
        let Ok(pid) = name_str.parse::<u32>() else {
            continue;
        };
        if let Ok(comm) = fs::read_to_string(entry.path().join("comm")) {
            let cl = comm.trim().to_ascii_lowercase();
            if matches!(cl.as_str(), "bash" | "sh" | "zsh" | "cargo" | "voice-core" | "voice-wake") {
                continue;
            }
            if targets.iter().any(|t| {
                let tl = t.trim().to_ascii_lowercase();
                cl == tl || (prefix_match && tl.len() >= 4 && cl.starts_with(&tl))
            }) {
                pids.push(pid);
            }
        }
    }
    pids
}

pub fn is_proc_comm_running(query: &str) -> bool {
    let ql = query.trim();
    if ql.len() < 2 {
        return false;
    }
    !proc_pids_by_comm(&[ql], true).is_empty()
}

/// Terminates processes matching `comm` in `/proc` cleanly (`SIGTERM`), returning whether any matched.
pub fn kill_proc_comm_list(targets: &[&str], latest_only: bool, prefix_match: bool) -> bool {
    let mut pids = proc_pids_by_comm(targets, prefix_match);
    if pids.is_empty() {
        return false;
    }
    if latest_only {
        pids.sort_unstable();
        if let Some(&last) = pids.last() {
            posix_kill(last, 15);
            return true;
        }
        return false;
    }
    for &p in &pids {
        posix_kill(p, 15);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pcm_levels_silence_and_tone() {
        let silence = vec![0u8; 320];
        let (rms, peak) = pcm_levels_db(&silence);
        assert!(rms <= -90.0 && peak <= -90.0);

        let mut loud = Vec::new();
        for _ in 0..100 {
            loud.extend_from_slice(&(16384i16).to_le_bytes());
        }
        let (rms2, peak2) = pcm_levels_db(&loud);
        assert!((rms2 - (-6.02)).abs() < 0.2);
        assert!((peak2 - (-6.02)).abs() < 0.2);
    }

    #[test]
    fn test_decode_chunked() {
        let raw = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        assert_eq!(decode_chunked(raw), b"hello world");
    }

    #[test]
    fn test_parse_whisper_verbose_json_confidence() {
        let junk = r#"{"task":"transcribe","text":" (suara di atas)\n","segments":[{"id":0,"text":" (suara di atas)","words":[{"word":" (","probability":0.28}],"temperature":0.0,"avg_logprob":-1.268,"no_speech_prob":0.01}]}"#;
        assert_eq!(parse_whisper_response(junk), "");

        let high_no_speech = r#"{"text":"Terima kasih.","segments":[{"id":0,"text":"Terima kasih.","avg_logprob":-0.85,"no_speech_prob":0.78}]}"#;
        assert_eq!(parse_whisper_response(high_no_speech), "");

        let very_low_logprob = r#"{"text":"noise garbage","segments":[{"id":0,"text":"noise garbage","avg_logprob":-1.35,"no_speech_prob":0.10}]}"#;
        assert_eq!(parse_whisper_response(very_low_logprob), "");

        let combined_drop_and_keep = r#"{"text":"noise buka terminal","segments":[{"id":0,"text":"noise","avg_logprob":-1.15,"no_speech_prob":0.50},{"id":1,"text":" Buka \"terminal\"","words":[{"word":" Buka","probability":0.95}],"avg_logprob":-0.32,"no_speech_prob":0.04}]}"#;
        assert_eq!(parse_whisper_response(combined_drop_and_keep), "Buka \"terminal\"");
    }

    #[test]
    fn test_build_inference_multipart_deterministic_fields() {
        let params = WhisperParams::dictation_default();
        let bytes = build_inference_multipart(b"RIFF", "BOUND", &params);
        let s = String::from_utf8_lossy(&bytes);
        assert!(s.contains("name=\"temperature\"\r\n\r\n0.0"));
        assert!(s.contains("name=\"temperature_inc\"\r\n\r\n0.0"));
        assert!(s.contains("name=\"max_context\"\r\n\r\n0"));
        assert!(s.contains("name=\"no_speech_thold\"\r\n\r\n0.65"));
        assert!(s.contains("name=\"no_language_probabilities\"\r\n\r\ntrue"));
        assert!(s.contains("name=\"response_format\"\r\n\r\nverbose_json"));
        assert!(!s.contains("name=\"max_tokens\""));
    }

    #[test]
    fn test_pcm_hp_removes_dc_offset_and_wraps_wav() {
        // Constant DC offset should attenuate cleanly under high-pass filter
        let mut dc = Vec::new();
        for _ in 0..800 {
            dc.extend_from_slice(&(1000i16).to_le_bytes());
        }
        let (raw_rms, _) = pcm_levels_db(&dc);
        let (hp_rms, _) = pcm_hp_levels_db(&dc);
        assert!(raw_rms > -32.0);
        assert!(hp_rms < -45.0);

        let wav = wrap_pcm_as_wav(&dc, 16000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + dc.len());
    }

    #[test]
    fn test_ring_wav_hp_into_and_sysfs_parsers() {
        let mut ring = vec![0u8; 640];
        for (idx, chunk) in ring.chunks_exact_mut(2).enumerate() {
            let v: i16 = if idx < 160 { 500 } else { 1500 };
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        let mut wav_buf = Vec::new();
        write_ring_wav_hp_into(&ring, 320, 640, 16000, &mut wav_buf);
        assert_eq!(&wav_buf[0..4], b"RIFF");
        assert_eq!(wav_buf.len(), 44 + 640);

        let mem = "MemTotal:       7810000 kB\nMemFree:        1000000 kB\nMemAvailable:   3686400 kB\n";
        assert_eq!(parse_meminfo_available_mb(mem), Some(3600));
        assert_eq!(parse_thermal_millideg_c("81000\n"), Some(81));
    }
}
