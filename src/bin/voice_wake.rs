use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use voice_rs::intent::{is_wake_phrase, normalize_wake_phrase};
use voice_rs::whisper::{
    infer_http_wake_bytes, is_server_ready, mem_available_mb, notify_async, pcm_hp_levels_db,
    pid_is_alive, play_sound_async, posix_kill, read_pid_alive, system_temp_c, wav_hp_levels_db,
    write_ring_wav_hp_into, WhisperParams, WHISPER_PORT,
};

const PID_FILE: &str = "/dev/shm/voice-wake.pid";
const REC_PID_FILE: &str = "/dev/shm/voice-wake-rec.pid";
const PTT_PID_FILE: &str = "/dev/shm/voice-act.pid";
const CMD_WAV: &str = "/dev/shm/wake-cmd.wav";
const LOG_FILE: &str = "/dev/shm/voice-wake.log";
const SAMPLE_RATE: u32 = 16000;
const FRAME_BYTES: usize = 6400; // 200ms @ 16kHz s16le mono
const WINDOW_BYTES: usize = 64000; // 2.0s sliding ring window

static STOP_FLAG: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_sig(_sig: i32) {
    STOP_FLAG.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
    }
    unsafe {
        let h = handle_sig as *const () as usize;
        let _ = signal(2, h); // SIGINT
        let _ = signal(15, h); // SIGTERM
    }
}

fn voice_core_bin() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/yusrTix".to_string());
    PathBuf::from(home).join(".local/bin/voice-core")
}

fn kill_active_recorder() {
    if let Some(rpid) = read_pid_alive(Path::new(REC_PID_FILE)) {
        posix_kill(rpid, 15);
        for _ in 0..20 {
            if !pid_is_alive(rpid) {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
    let _ = fs::remove_file(REC_PID_FILE);
}

fn log_wake(msg: &str) {
    if let Ok(meta) = fs::metadata(LOG_FILE) {
        if meta.len() > 32 * 1024 {
            if let Ok(content) = fs::read(LOG_FILE) {
                let keep_from = content.len().saturating_sub(16 * 1024);
                let _ = fs::write(LOG_FILE, &content[keep_from..]);
            }
        }
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(LOG_FILE) {
        let _ = writeln!(f, "[{ts}] {msg}");
    }
}

fn cleanup_daemon() {
    kill_active_recorder();
    let _ = fs::remove_file(PID_FILE);
    let _ = fs::remove_file(REC_PID_FILE);
    let _ = fs::remove_file(CMD_WAV);
}

fn stop_daemon() {
    if let Some(dpid) = read_pid_alive(Path::new(PID_FILE)) {
        kill_active_recorder();
        posix_kill(dpid, 15);
        for _ in 0..20 {
            if !pid_is_alive(dpid) {
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
        if pid_is_alive(dpid) {
            posix_kill(dpid, 9);
        }
    }
    let _ = Command::new("pkill")
        .args(["-TERM", "-f", "pw-record.*(wake-cmd\\.wav|--container=raw -)"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    cleanup_daemon();
    log_wake("DAEMON STOPPED");
    play_sound_async("/usr/share/sounds/freedesktop/stereo/device-removed.oga", false);
    notify_async("voice-wake", "996", 2000, "Voice Wake", "Wake Word NONAKTIF", false);
}

fn spawn_pw_record_wav(path: &str) -> Option<Child> {
    let child = Command::new("pw-record")
        .args(["--rate=16000", "--channels=1", "--format=s16", path])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let _ = fs::write(REC_PID_FILE, child.id().to_string());
    Some(child)
}

fn spawn_pw_record_stream() -> Option<Child> {
    let child = Command::new("pw-record")
        .args([
            "--rate=16000",
            "--channels=1",
            "--format=s16",
            "--container=raw",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let _ = fs::write(REC_PID_FILE, child.id().to_string());
    Some(child)
}

fn stop_pw_record(mut child: Child) {
    let pid = child.id();
    posix_kill(pid, 15);
    let _ = child.wait();
    let _ = fs::remove_file(REC_PID_FILE);
}

fn read_frame_with_timeout(fd: i32, stdout: &mut std::process::ChildStdout, buf: &mut [u8]) -> Result<(), &'static str> {
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
    }
    const POLLIN: i16 = 0x0001;
    let mut filled = 0usize;
    let mut idle_polls = 0u8;
    while filled < buf.len() {
        if STOP_FLAG.load(Ordering::SeqCst) {
            return Err("stopped");
        }
        let mut pfd = PollFd { fd, events: POLLIN, revents: 0 };
        let rc = unsafe { poll(&mut pfd as *mut PollFd, 1, 400) };
        if rc < 0 {
            return Err("poll error");
        }
        if rc == 0 {
            idle_polls += 1;
            if idle_polls >= 7 {
                // ~2.8s without any PCM from PipeWire -> source stalled/suspended
                return Err("pipewire stream stalled");
            }
            continue;
        }
        idle_polls = 0;
        match stdout.read(&mut buf[filled..]) {
            Ok(0) => return Err("eof"),
            Ok(n) => filled += n,
            Err(_) => return Err("read error"),
        }
    }
    Ok(())
}

fn clamp_floor_db(v: f64) -> f64 {
    v.clamp(-65.0, -32.0)
}

fn speech_thresholds(floor_db: f64) -> (f64, f64) {
    let f = clamp_floor_db(floor_db);
    (
        (f + 4.5).clamp(-55.0, -27.0),
        (f + 9.5).clamp(-45.0, -17.0),
    )
}

fn adapt_floor_db(floor_db: f64, hp_rms: f64, is_speech: bool) -> f64 {
    if hp_rms < floor_db {
        clamp_floor_db(0.70 * floor_db + 0.30 * hp_rms)
    } else if !is_speech {
        clamp_floor_db(0.95 * floor_db + 0.05 * hp_rms)
    } else {
        clamp_floor_db(floor_db)
    }
}

fn record_command_with_vad(floor_db: f64) -> bool {
    let _ = fs::remove_file(CMD_WAV);
    let Some(mut child) = spawn_pw_record_wav(CMD_WAV) else {
        return false;
    };

    let (speech_rms_th, speech_peak_th) = speech_thresholds(floor_db);
    let mut speech_seen = false;
    let mut quiet_streak = 0u8;

    for step in 1..=42 {
        if STOP_FLAG.load(Ordering::SeqCst) {
            break;
        }
        thread::sleep(Duration::from_millis(150));
        if read_pid_alive(Path::new(PTT_PID_FILE)).is_some() {
            break;
        }
        if let Ok(Some(_)) = child.try_wait() {
            break;
        }
        // Wait 450ms for start chime fade, then check trailing 0.45s PCM
        if step >= 4 {
            if let Some((hp_rms, hp_peak)) = wav_hp_levels_db(Path::new(CMD_WAV), Some(14400)) {
                if hp_peak > speech_peak_th && hp_rms > speech_rms_th {
                    speech_seen = true;
                    quiet_streak = 0;
                } else if speech_seen {
                    quiet_streak += 1;
                    // ~0.75s hangover preserves mid-sentence pauses without clipping endings
                    if quiet_streak >= 5 {
                        break;
                    }
                } else if step >= 26 {
                    // Wait ~3.9s before timing out so user can pause briefly after wake chime
                    break;
                }
            }
        }
    }

    stop_pw_record(child);
    let bytes = fs::metadata(CMD_WAV).map(|m| m.len()).unwrap_or(0);
    let ok = Path::new(CMD_WAV).is_file() && speech_seen && bytes > 4800;
    if ok {
        log_wake(&format!(
            "CMD_RECORDED bytes={bytes} speech_seen={speech_seen} floor_db={floor_db:.1}"
        ));
    } else {
        log_wake(&format!(
            "CMD_SKIPPED bytes={bytes} speech_seen={speech_seen} floor_db={floor_db:.1}"
        ));
        notify_async(
            "voice-wake",
            "996",
            2000,
            "Voice Wake",
            "Tidak ada ucapan tertangkap.",
            false,
        );
    }
    ok
}

fn max_temp_c() -> i32 {
    std::env::var("VOICE_MAX_TEMP_C")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .map(|v| v.clamp(70, 96))
        .unwrap_or(88)
}

fn daemon_loop() {
    install_signal_handlers();
    let _ = fs::write(PID_FILE, std::process::id().to_string());
    let _ = Command::new("wpctl")
        .args(["set-mute", "@DEFAULT_AUDIO_SOURCE@", "0"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();

    let wake_params = WhisperParams::wake_word_default();
    let core_bin = voice_core_bin();
    let high_temp_c = max_temp_c();
    let resume_temp_c = high_temp_c - 6;
    let mut thermal_paused = false;
    let mut mem_paused = false;
    log_wake(&format!(
        "DAEMON STARTED (zero-alloc ring stream, thermal_guard>={high_temp_c}C, mem_guard<=350MB)"
    ));

    while !STOP_FLAG.load(Ordering::SeqCst) {
        if read_pid_alive(Path::new(PTT_PID_FILE)).is_some() {
            thread::sleep(Duration::from_millis(300));
            continue;
        }
        if let Some(temp) = system_temp_c() {
            if temp >= high_temp_c || (thermal_paused && temp >= resume_temp_c) {
                if !thermal_paused {
                    thermal_paused = true;
                    log_wake(&format!("THERMAL_PAUSE: CPU {temp}C >= {high_temp_c}C"));
                    notify_async(
                        "voice-wake",
                        "996",
                        3000,
                        "Voice Wake (Hemat Panas)",
                        &format!("Suhu CPU {temp}°C tinggi; pemantauan jeda hingga < {resume_temp_c}°C."),
                        false,
                    );
                }
                thread::sleep(Duration::from_millis(6000));
                continue;
            } else if thermal_paused {
                thermal_paused = false;
                log_wake(&format!("THERMAL_RESUME: CPU {temp}C < {resume_temp_c}C"));
            }
        }
        if let Some(avail_mb) = mem_available_mb() {
            if avail_mb <= 350 || (mem_paused && avail_mb < 480) {
                if !mem_paused {
                    mem_paused = true;
                    log_wake(&format!("MEM_PAUSE: MemAvailable={avail_mb}MB <= 350MB"));
                }
                thread::sleep(Duration::from_millis(6000));
                continue;
            } else if mem_paused {
                mem_paused = false;
                log_wake(&format!("MEM_RESUME: MemAvailable={avail_mb}MB"));
            }
        }
        if !is_server_ready(WHISPER_PORT) {
            thread::sleep(Duration::from_millis(2000));
            continue;
        }

        let Some(mut stream_child) = spawn_pw_record_stream() else {
            log_wake("ERR: failed to spawn pw-record stream");
            thread::sleep(Duration::from_millis(1000));
            continue;
        };
        let Some(mut stdout) = stream_child.stdout.take() else {
            stop_pw_record(stream_child);
            thread::sleep(Duration::from_millis(500));
            continue;
        };

        let stdout_fd = stdout.as_raw_fd();
        let mut ring = vec![0u8; WINDOW_BYTES];
        let mut ring_pos: usize = 0;
        let mut ring_filled: usize = 0;
        let mut frame = vec![0u8; FRAME_BYTES];
        let mut wav_scratch = Vec::with_capacity(44 + WINDOW_BYTES);
        let mut floor_db = -42.0_f64;
        let mut calibrated = false;
        let mut frame_idx: u64 = 0;
        let mut last_speech_frame: u64 = 0;
        let mut last_infer_frame: u64 = 0;
        let mut prev_was_speech = false;
        let mut trigger_cmd = false;
        let mut consec_err: u8 = 0;
        let mut empty_streak: u8 = 0;

        while !STOP_FLAG.load(Ordering::SeqCst) {
            if read_pid_alive(Path::new(PTT_PID_FILE)).is_some() {
                break;
            }
            if frame_idx > 0 && frame_idx % 25 == 0 {
                if system_temp_c().is_some_and(|t| t >= high_temp_c)
                    || mem_available_mb().is_some_and(|m| m <= 350)
                {
                    break;
                }
            }
            if let Err(reason) = read_frame_with_timeout(stdout_fd, &mut stdout, &mut frame) {
                if reason != "stopped" {
                    log_wake(&format!("STREAM_RESET: {reason}"));
                }
                break;
            }

            frame_idx += 1;
            let end = (ring_pos + FRAME_BYTES).min(WINDOW_BYTES);
            let first = end - ring_pos;
            ring[ring_pos..end].copy_from_slice(&frame[..first]);
            if first < FRAME_BYTES {
                ring[..FRAME_BYTES - first].copy_from_slice(&frame[first..]);
            }
            ring_pos = (ring_pos + FRAME_BYTES) % WINDOW_BYTES;
            ring_filled = (ring_filled + FRAME_BYTES).min(WINDOW_BYTES);

            let (hp_rms, hp_peak) = pcm_hp_levels_db(&frame);
            if !calibrated {
                // Skip first 4 frames (800ms) so startup chime & PipeWire pop decay completely,
                // then pick minimum baseline over frames 5..=10 (1.2s) clamped to [-65.0, -32.0].
                if frame_idx <= 4 {
                    continue;
                } else if frame_idx == 5 {
                    floor_db = clamp_floor_db(hp_rms);
                } else {
                    floor_db = clamp_floor_db(floor_db.min(hp_rms));
                    if frame_idx >= 10 {
                        calibrated = true;
                        log_wake(&format!(
                            "CALIBRATED floor_db={floor_db:.1} (last frame hp_rms={hp_rms:.1}, hp_peak={hp_peak:.1})"
                        ));
                    }
                }
                continue;
            }

            let (speech_rms_th, speech_peak_th) = speech_thresholds(floor_db);
            let is_speech = hp_rms > speech_rms_th && hp_peak > speech_peak_th;
            floor_db = adapt_floor_db(floor_db, hp_rms, is_speech);

            if is_speech {
                last_speech_frame = frame_idx;
            }

            let speech_recent =
                last_speech_frame > 0 && frame_idx.saturating_sub(last_speech_frame) <= 3;
            let ended_speech = prev_was_speech && !is_speech;
            let min_cooldown_frames: u64 = if empty_streak >= 3 { 10 } else { 5 };
            let cooldown_ok = frame_idx.saturating_sub(last_infer_frame) >= min_cooldown_frames;
            let stride_due = is_speech && cooldown_ok;
            prev_was_speech = is_speech;

            if ring_filled >= 25600 && speech_recent && (ended_speech || stride_due) {
                last_infer_frame = frame_idx;
                write_ring_wav_hp_into(&ring, ring_pos, ring_filled, SAMPLE_RATE, &mut wav_scratch);

                match infer_http_wake_bytes(&wav_scratch, WHISPER_PORT, &wake_params) {
                    Ok(wake_out) => {
                        consec_err = 0;
                        if wake_out.is_empty() {
                            empty_streak = empty_streak.saturating_add(1);
                        } else {
                            empty_streak = 0;
                        }
                        let norm = normalize_wake_phrase(&wake_out);
                        let matched = is_wake_phrase(&wake_out);
                        if !wake_out.is_empty() {
                            log_wake(&format!(
                                "INFER hp_rms={hp_rms:.1} floor={floor_db:.1} raw={wake_out:?} norm={norm:?} match={matched}"
                            ));
                        }
                        if matched {
                            trigger_cmd = true;
                            break;
                        }
                    }
                    Err(e) => {
                        consec_err = consec_err.saturating_add(1);
                        log_wake(&format!("INFER_ERR (#{consec_err}): {e}"));
                        if !is_server_ready(WHISPER_PORT) || consec_err >= 3 {
                            log_wake("INFER_PAUSE: whisper-server unavailable, waiting to recover");
                            break;
                        }
                    }
                }
            }
        }

        drop(stdout);
        stop_pw_record(stream_child);

        if trigger_cmd && !STOP_FLAG.load(Ordering::SeqCst) {
            play_sound_async(
                "/usr/share/sounds/freedesktop/stereo/message-new-instant.oga",
                false,
            );
            notify_async(
                "voice-wake",
                "996",
                5000,
                "Voice Wake",
                "Mendengarkan perintah...",
                false,
            );
            thread::sleep(Duration::from_millis(40));
            if record_command_with_vad(floor_db) {
                let _ = Command::new(&core_bin)
                    .args(["--process-file", CMD_WAV])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            let _ = fs::remove_file(CMD_WAV);
            thread::sleep(Duration::from_millis(350));
        } else {
            thread::sleep(Duration::from_millis(120));
        }
    }

    cleanup_daemon();
}

fn start_daemon() {
    if read_pid_alive(Path::new(PID_FILE)).is_some() {
        notify_async("voice-wake", "996", 2000, "Voice Wake", "Wake Word sudah aktif", false);
        return;
    }
    cleanup_daemon();

    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    use std::os::unix::process::CommandExt;
    let mut cmd = Command::new(exe);
    cmd.arg("--daemon")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    unsafe {
        cmd.pre_exec(|| {
            extern "C" {
                fn setsid() -> i32;
            }
            setsid();
            Ok(())
        });
    }
    let _ = cmd.spawn();

    for _ in 0..20 {
        if read_pid_alive(Path::new(PID_FILE)).is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(30));
    }

    play_sound_async("/usr/share/sounds/freedesktop/stereo/device-added.oga", false);
    notify_async(
        "voice-wake",
        "996",
        2500,
        "Voice Wake",
        "Wake Word AKTIF (halo sistem / komputer / oke asisten / halo ai)",
        false,
    );
}

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "toggle".to_string());
    match cmd.as_str() {
        "start" => start_daemon(),
        "stop" => stop_daemon(),
        "toggle" => {
            if read_pid_alive(Path::new(PID_FILE)).is_some() {
                stop_daemon();
            } else {
                start_daemon();
            }
        }
        "status" => {
            if let Some(pid) = read_pid_alive(Path::new(PID_FILE)) {
                println!("voice-wake: RUNNING (PID {pid})");
            } else {
                println!("voice-wake: STOPPED");
                std::process::exit(1);
            }
        }
        "--daemon" => daemon_loop(),
        _ => {
            eprintln!("Usage: voice-wake [toggle|start|stop|status]");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_floor_calibration_clamp_and_thresholds() {
        assert_eq!(clamp_floor_db(-10.0), -32.0);
        assert_eq!(clamp_floor_db(-80.0), -65.0);
        assert_eq!(clamp_floor_db(-42.0), -42.0);

        let (rms_th, peak_th) = speech_thresholds(-32.0);
        assert_eq!(rms_th, -27.5);
        assert_eq!(peak_th, -22.5);

        // Adapts downward smoothly and stays bounded <= -32.0
        let f1 = adapt_floor_db(-34.0, -44.0, false);
        assert!((f1 - -37.0).abs() < 0.01);
        assert_eq!(adapt_floor_db(-32.0, -15.0, true), -32.0);
    }
}
