use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use voice_rs::intent::{
    classify_intent, is_strict_action_prefix, is_uncertain_ai_answer, load_or_build_apps_cache,
    normalize_phonetics, verify_ai_command, ActionKind, AppEntry, Intent, QueryKind,
};
use voice_rs::whisper::{
    command_exists, infer_http, is_proc_comm_running, is_server_ready, kill_proc_comm_list,
    mem_available_mb, notify_async, pid_is_alive, play_sound_async, posix_kill,
    proc_pids_by_comm, read_pid_alive, spawn_detached, spawn_shell_detached, system_temp_c,
    WhisperParams, WHISPER_PORT,
};

const PID_FILE: &str = "/dev/shm/voice-act.pid";
const AI_FLAG_FILE: &str = "/dev/shm/voice-act.ai";
const RAW_WAV: &str = "/dev/shm/voice-act-raw.wav";
const CLEAN_WAV: &str = "/dev/shm/voice-act-clean.wav";

fn model_path() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/yusrTix".to_string());
    let primary = PathBuf::from(&home).join(".local/share/whisper/ggml-small-q5_1.bin");
    if primary.is_file() {
        primary
    } else {
        PathBuf::from(&home).join(".local/share/whisper/ggml-base.bin")
    }
}

fn first_existing<'a>(bins: &'a [&'a str]) -> Option<&'a str> {
    bins.iter().copied().find(|b| command_exists(b))
}

fn wl_copy(text: &str, dry_run: bool) {
    if dry_run {
        return;
    }
    if let Ok(mut child) = Command::new("wl-copy")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        let _ = child.wait();
    }
}

fn type_text(text: &str, dry_run: bool) {
    if dry_run {
        println!("DRY_RUN_DICTATION: {text}");
        return;
    }
    wl_copy(text, false);
    let _ = Command::new("wtype")
        .args(["-d", "0", text])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn launch_browser(url: Option<&str>, dry_run: bool) {
    if dry_run {
        println!("DRY_RUN_BROWSER: {}", url.unwrap_or("default"));
        return;
    }
    let browsers = [
        "zen-browser",
        "zen",
        "firefox",
        "librewolf",
        "chromium",
        "google-chrome-stable",
        "brave",
    ];
    for br in browsers {
        if command_exists(br) {
            match url {
                Some(u) => {
                    if spawn_detached(br, &[u]) {
                        return;
                    }
                }
                None => {
                    if spawn_detached(br, &[]) {
                        return;
                    }
                }
            }
        }
    }
    let fallback = url.unwrap_or("https://www.google.com");
    let _ = spawn_detached("xdg-open", &[fallback]);
}

fn launch_terminal(dry_run: bool) {
    if dry_run {
        println!("DRY_RUN_TERMINAL_OPEN");
        return;
    }
    if let Some(t) = first_existing(&[
        "footclient",
        "foot",
        "alacritty",
        "kitty",
        "wezterm",
        "ghostty",
        "xfce4-terminal",
        "konsole",
        "xterm",
    ]) {
        let _ = spawn_detached(t, &[]);
    }
}

fn launch_terminal_cmd(cmd: &str, pause: bool, dry_run: bool) {
    let wrapped = if pause {
        format!("{cmd}; echo \"\"; read -rp \"Selesai. Tekan Enter untuk menutup...\"")
    } else {
        cmd.to_string()
    };
    if dry_run {
        println!("DRY_RUN_TERMINAL_CMD: {wrapped}");
        return;
    }
    if let Some(t) = first_existing(&[
        "foot",
        "alacritty",
        "kitty",
        "wezterm",
        "ghostty",
        "xfce4-terminal",
        "konsole",
        "xterm",
    ]) {
        let args: &[&str] = if t == "wezterm" {
            &["start", "--", "bash", "-c", &wrapped]
        } else {
            &["-e", "bash", "-c", &wrapped]
        };
        let _ = spawn_detached(t, args);
    }
}

fn open_dir(dir: &Path, dry_run: bool) {
    if dry_run {
        println!("DRY_RUN_DIR: {}", dir.display());
        return;
    }
    let _ = fs::create_dir_all(dir);
    let ds = dir.to_string_lossy().to_string();
    let fm = first_existing(&["thunar", "pcmanfm", "pcmanfm-qt", "nemo", "dolphin", "nautilus"])
        .unwrap_or("xdg-open");
    let _ = spawn_detached(fm, &[&ds]);
}

fn close_terminal(dry_run: bool) {
    if dry_run {
        println!("DRY_RUN_CLOSE_TERMINAL: pkill -n -x foot|alacritty|kitty|wezterm-gui|xfce4-terminal || Alt+F4");
        return;
    }
    if !kill_proc_comm_list(
        &["foot", "alacritty", "kitty", "wezterm-gui", "xfce4-terminal"],
        true,
        false,
    ) {
        let _ = spawn_detached("wtype", &["-M", "alt", "-k", "F4", "-m", "alt"]);
    }
}

fn close_app(proc_q: &str, dry_run: bool) -> bool {
    if dry_run {
        println!("DRY_RUN_CLOSE_APP: pkill -TERM/-KILL -xi \"{proc_q}\"");
        return true;
    }
    let pids = proc_pids_by_comm(&[proc_q], true);
    if pids.is_empty() {
        notify_async(
            "voice-hud",
            "995",
            2000,
            "Tutup Aplikasi",
            &format!("Aplikasi {proc_q} tidak sedang berjalan."),
            false,
        );
        return false;
    }
    for &p in &pids {
        posix_kill(p, 15);
    }
    thread::sleep(Duration::from_millis(120));
    for &p in &pids {
        if pid_is_alive(p) {
            posix_kill(p, 9);
        }
    }
    true
}

fn execute_action(act: &ActionKind, dry_run: bool) {
    match act {
        ActionKind::OpenBrowser(url) => {
            launch_browser(url.as_deref(), dry_run);
            notify_async("voice-hud", "995", 2000, "Aksi Instan", "Membuka Browser...", dry_run);
        }
        ActionKind::OpenTerminal => {
            launch_terminal(dry_run);
            notify_async("voice-hud", "995", 2000, "Aksi Instan", "Membuka Terminal...", dry_run);
        }
        ActionKind::OpenTerminalCmd { cmd, pause } => {
            launch_terminal_cmd(cmd, *pause, dry_run);
            notify_async("voice-hud", "995", 2500, "Aksi Instan", &format!("Terminal: {cmd}"), dry_run);
        }
        ActionKind::OpenDir(dir) => {
            open_dir(dir, dry_run);
            notify_async(
                "voice-hud",
                "995",
                2000,
                "Aksi Instan",
                &format!("Membuka {}", dir.display()),
                dry_run,
            );
        }
        ActionKind::OpenDesktopApp { name, exec, terminal } => {
            if *terminal {
                launch_terminal_cmd(exec, false, dry_run);
            } else if dry_run {
                println!("DRY_RUN_DESKTOP_APP [{name}]: {exec}");
            } else {
                let _ = spawn_shell_detached(exec);
            }
            notify_async(
                "voice-hud",
                "995",
                2000,
                "Aksi Instan",
                &format!("Menjalankan {name}"),
                dry_run,
            );
        }
        ActionKind::OpenBinary(bin) => {
            if dry_run {
                println!("DRY_RUN_APP: {bin}");
            } else {
                let _ = spawn_detached(bin, &[]);
            }
            notify_async(
                "voice-hud",
                "995",
                2000,
                "Aksi Instan",
                &format!("Menjalankan {bin}"),
                dry_run,
            );
        }
        ActionKind::OpenFuzzel => {
            if dry_run {
                println!("DRY_RUN_APP: fuzzel");
            } else {
                let _ = spawn_detached("fuzzel", &[]);
            }
            notify_async("voice-hud", "995", 2000, "Aksi Instan", "Membuka Fuzzel...", dry_run);
        }
        ActionKind::Shortcut { label, cmd } => {
            if dry_run {
                println!("DRY_RUN_SHORTCUT [{label}]: {cmd}");
            } else {
                let _ = spawn_shell_detached(cmd);
            }
            notify_async("voice-hud", "995", 1500, "Shortcut", label, dry_run);
        }
        ActionKind::CloseTerminal => {
            close_terminal(dry_run);
            notify_async("voice-hud", "995", 2000, "Tutup Aplikasi", "Menutup Terminal...", dry_run);
        }
        ActionKind::CloseBrowser => {
            if dry_run {
                println!("DRY_RUN_SHORTCUT [Tutup Browser]: wtype -M alt -k F4 -m alt");
            } else {
                let _ = spawn_detached("wtype", &["-M", "alt", "-k", "F4", "-m", "alt"]);
            }
            notify_async(
                "voice-hud",
                "995",
                2000,
                "Tutup Aplikasi",
                "Menutup Browser (Alt+F4)...",
                dry_run,
            );
        }
        ActionKind::CloseWindow => {
            if dry_run {
                println!("DRY_RUN_SHORTCUT [Tutup Jendela]: wtype -M alt -k F4 -m alt");
            } else {
                let _ = spawn_detached("wtype", &["-M", "alt", "-k", "F4", "-m", "alt"]);
            }
            notify_async(
                "voice-hud",
                "995",
                2000,
                "Tutup Jendela",
                "Menutup Jendela Aktif (Alt+F4)...",
                dry_run,
            );
        }
        ActionKind::CloseWebTab(site) => {
            if dry_run {
                println!("DRY_RUN_SHORTCUT [Tutup Tab {site}]: wtype -M ctrl -k w -m ctrl");
            } else {
                let _ = spawn_detached("wtype", &["-M", "ctrl", "-k", "w", "-m", "ctrl"]);
            }
            notify_async(
                "voice-hud",
                "995",
                2000,
                "Tutup Web",
                &format!("Menutup Tab {site} (Ctrl+W)..."),
                dry_run,
            );
        }
        ActionKind::CloseApp(proc_q) => {
            if close_app(proc_q, dry_run) {
                notify_async(
                    "voice-hud",
                    "995",
                    2000,
                    "Tutup Aplikasi",
                    &format!("Menghentikan {proc_q}..."),
                    dry_run,
                );
            }
        }
        ActionKind::MultiAction(list) => {
            for item in list {
                execute_action(item, dry_run);
            }
        }
    }
}

fn call_tgpt(timeout_secs: &str, preprompt: &str, prompt: &str) -> Option<String> {
    if !command_exists("tgpt") {
        return None;
    }
    let provider = std::env::var("AI_PROVIDER").unwrap_or_else(|_| "pollinations".to_string());
    let out = Command::new("timeout")
        .args([timeout_secs, "tgpt", "-q", "--provider", &provider, "--preprompt", preprompt, prompt])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty()
        || text.contains("Some error has occurred")
        || text.contains("FreeUsageLimitError")
        || text.starts_with('{')
    {
        None
    } else {
        Some(text)
    }
}

fn execute_intent(intent: Intent, raw_text: &str, apps: &[AppEntry], dry_run: bool) {
    match intent {
        Intent::Rejected(reason) => {
            notify_async("voice-hud", "995", 2000, "Voice AI", &reason, dry_run);
        }
        Intent::LocalAction(act) => {
            execute_action(&act, dry_run);
            wl_copy(raw_text, dry_run);
        }
        Intent::SmartQuery(q) => match q {
            QueryKind::WebSearch { engine, query, url } => {
                launch_browser(Some(&url), dry_run);
                notify_async(
                    "voice-hud",
                    "995",
                    2500,
                    &format!("Pencarian {engine}"),
                    &query,
                    dry_run,
                );
                wl_copy(raw_text, dry_run);
            }
            QueryKind::LocalCalc { expr: _, result } => {
                if dry_run {
                    println!("DRY_RUN_LOCAL_CALC: {raw_text} = {result}");
                }
                wl_copy(&result, dry_run);
                notify_async("voice-hud", "995", 8000, "Hasil Hitung", &result, dry_run);
            }
            QueryKind::AssistantQuestion(question) => {
                let qa_prompt = "Kamu asisten faktual berbahasa Indonesia. Jawab pertanyaan user dengan ringkas dan padat (maksimal 2 kalimat). DILARANG keras mengarang fakta, angka, tanggal, nama, spesifikasi, atau klaim yang tidak pasti. Jika tidak yakin atau menyangkut informasi terkini/tidak diketahui pasti, wajib jawab persis: BELUM_PASTI";
                let ans = call_tgpt("2.2", qa_prompt, &question);
                match ans {
                    Some(a) if !is_uncertain_ai_answer(&a) => {
                        let clean: String = a.split_whitespace().collect::<Vec<_>>().join(" ");
                        if dry_run {
                            println!("DRY_RUN_ASSISTANT_ANSWER: {clean}");
                        }
                        wl_copy(&clean, dry_run);
                        notify_async("voice-hud", "995", 10000, "Asisten AI", &clean, dry_run);
                    }
                    _ => {
                        notify_async(
                            "voice-hud",
                            "995",
                            3500,
                            "Asisten AI",
                            "Belum dapat memastikan jawaban untuk pertanyaan tersebut.",
                            dry_run,
                        );
                    }
                }
            }
            QueryKind::AiValidatedAction(cmd_text) => {
                let action_prompt = format!(
                    "Kamu adalah Action-Typo & Command Validator Closed-World untuk Artix Linux (Wayland/labwc). Transkripsi user: '{cmd_text}'. Tugasmu HANYA membenarkan typo nama aksi/aplikasi dan memetakannya ke perintah komputer jika yakin >= 85%. Pilih HANYA satu format persis (tanpa penjelasan/markdown/kutip): 1) VALID|<perintah_aman> (misal VALID|nohup zen-browser https://id.wikipedia.org & atau VALID|wtype -M alt -k F4 -m alt). 2) INVALID jika itu obrolan keseharian atau meragukan. DILARANG mengarang domain/aplikasi fiktif."
                );
                if let Some(ai_raw) = call_tgpt("1.8", &action_prompt, &cmd_text) {
                    if let Some(safe_cmd) = verify_ai_command(&ai_raw) {
                        if dry_run {
                            println!("DRY_RUN_AI_VALID_CMD: {safe_cmd}");
                        } else {
                            let _ = spawn_shell_detached(&safe_cmd);
                        }
                        notify_async("voice-hud", "995", 2500, "Perintah AI", &safe_cmd, dry_run);
                        return;
                    }
                }
                if is_strict_action_prefix(&cmd_text, apps) {
                    notify_async(
                        "voice-hud",
                        "995",
                        2500,
                        "Voice AI",
                        "Perintah tidak yakin (dibatalkan)",
                        dry_run,
                    );
                } else {
                    type_text(&cmd_text, dry_run);
                    notify_async("voice-hud", "995", 2500, "Selesai (Dikte)", &cmd_text, dry_run);
                }
            }
        },
        Intent::Dictation(text) => {
            type_text(&text, dry_run);
            notify_async("voice-hud", "995", 2500, "Selesai (Dikte)", &text, dry_run);
        }
    }
}

fn run_ffmpeg_clean(input_wav: &Path, clean_wav: &Path) -> bool {
    if !command_exists("ffmpeg") {
        return false;
    }
    let ok = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            &input_wav.to_string_lossy(),
            "-af",
            "highpass=f=75,lowpass=f=7800,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-48dB:start_silence=0.20,areverse,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-48dB:start_silence=0.25,areverse",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            &clean_wav.to_string_lossy(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    ok && clean_wav.is_file()
}

fn infer_cli_fallback(wav_path: &Path, params: &WhisperParams) -> String {
    let m = model_path();
    let out = Command::new("whisper-cli")
        .args([
            "-m",
            &m.to_string_lossy(),
            "-l",
            params.language,
            "-t",
            "2",
            "-bs",
            &params.beam_size.to_string(),
            "-bo",
            &params.best_of.to_string(),
            "--audio-ctx",
            &params.audio_ctx.to_string(),
            "--max-context",
            &params.max_context.to_string(),
            "--no-timestamps",
            "-tp",
            params.temperature,
            "-tpi",
            params.temperature_inc,
            "-nf",
            "-et",
            params.entropy_thold.unwrap_or("2.40"),
            "-lpt",
            params.logprob_thold.unwrap_or("-1.00"),
            "-nth",
            params.no_speech_thold,
            "--prompt",
            params.prompt,
            "-f",
            &wav_path.to_string_lossy(),
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output();
    match out {
        Ok(o) => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        Err(_) => String::new(),
    }
}

fn process_audio_file(input_wav: &Path, force_ai: bool, delete_input: bool, dry_run: bool) {
    let raw_len = fs::metadata(input_wav).map(|m| m.len()).unwrap_or(0);
    if !input_wav.is_file() || raw_len == 0 {
        if delete_input {
            let _ = fs::remove_file(input_wav);
        }
        return;
    }

    // Reject accidental < 0.10s taps and protect whisper-server from oversized files (> 16 MB)
    if raw_len.saturating_sub(44) < 3200 {
        if delete_input {
            let _ = fs::remove_file(input_wav);
        }
        notify_async(
            "voice-hud",
            "995",
            1500,
            "Voice AI",
            "Suara terlalu singkat.",
            dry_run,
        );
        return;
    }
    if raw_len > 16 * 1024 * 1024 {
        if delete_input {
            let _ = fs::remove_file(input_wav);
        }
        notify_async(
            "voice-hud",
            "995",
            2000,
            "Voice AI",
            "Rekaman terlalu panjang untuk diproses cepat.",
            dry_run,
        );
        return;
    }

    // Native PCM silence pre-check (< 0.2 ms) before spawning ffmpeg or Whisper
    if let Some((rms_db, peak_db)) = voice_rs::whisper::wav_levels_db(input_wav, None) {
        if peak_db < -54.0 && rms_db < -62.0 {
            if delete_input {
                let _ = fs::remove_file(input_wav);
            }
            notify_async("voice-hud", "995", 1500, "Voice AI", "Suara tidak terdengar jelas.", dry_run);
            return;
        }
    }

    let clean_path = Path::new(CLEAN_WAV);
    let mut target_wav = input_wav.to_path_buf();
    if run_ffmpeg_clean(input_wav, clean_path) {
        let len = fs::metadata(clean_path).map(|m| m.len()).unwrap_or(0);
        if len.saturating_sub(44) < 3200 {
            let _ = fs::remove_file(clean_path);
            if delete_input {
                let _ = fs::remove_file(input_wav);
            }
            notify_async("voice-hud", "995", 1500, "Voice AI", "Suara tidak terdengar jelas.", dry_run);
            return;
        }
        target_wav = clean_path.to_path_buf();
    }

    let mut params = WhisperParams::dictation_default();
    let pcm_bytes = fs::metadata(&target_wav)
        .map(|m| m.len().saturating_sub(44))
        .unwrap_or(0);
    params.audio_ctx = if pcm_bytes <= 144_000 {
        256
    } else if pcm_bytes <= 224_000 {
        384
    } else {
        512
    };
    let high_temp = system_temp_c().filter(|&t| t >= 88);
    if let Some(t) = high_temp {
        notify_async(
            "voice-hud",
            "997",
            2500,
            "Voice AI (Suhu Tinggi)",
            &format!("Suhu CPU {t}°C; berjalan dalam mode hemat panas (-t 1, nice 15)."),
            dry_run,
        );
    }

    let raw_out = if is_server_ready(WHISPER_PORT) {
        infer_http(&target_wav, WHISPER_PORT, &params).unwrap_or_else(|_| {
            if mem_available_mb().is_some_and(|mb| mb < 400) {
                String::new()
            } else {
                infer_cli_fallback(&target_wav, &params)
            }
        })
    } else if mem_available_mb().is_some_and(|mb| mb < 400) {
        let _ = fs::remove_file(clean_path);
        if delete_input {
            let _ = fs::remove_file(input_wav);
        }
        notify_async(
            "voice-hud",
            "995",
            2500,
            "Voice AI (Hemat RAM)",
            "Memori terlalu padat untuk fallback STT lokal; nyalakan whisper-server atau bebaskan RAM.",
            dry_run,
        );
        return;
    } else {
        infer_cli_fallback(&target_wav, &params)
    };

    let _ = fs::remove_file(clean_path);
    if delete_input {
        let _ = fs::remove_file(input_wav);
    }

    let raw_text = normalize_phonetics(&raw_out);
    let apps = load_or_build_apps_cache();
    let intent = classify_intent(&raw_text, force_ai, &apps);
    execute_intent(intent, &raw_text, &apps, dry_run);
}

fn ensure_mic() {
    let _ = Command::new("wpctl")
        .args(["set-mute", "@DEFAULT_AUDIO_SOURCE@", "0"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn server_threads() -> &'static str {
    if std::env::var("WHISPER_THREADS").as_deref() == Ok("2") {
        "2"
    } else {
        "1"
    }
}

const SERVER_LOCK_FILE: &str = "/dev/shm/whisper-server.lock";

fn start_server() {
    if is_server_ready(WHISPER_PORT) || is_proc_comm_running("whisper-server") {
        return;
    }
    // Avoid racing duplicate whisper-server spawns during rapid invocations
    if let Ok(meta) = fs::metadata(SERVER_LOCK_FILE) {
        if let Ok(mod_t) = meta.modified() {
            if mod_t.elapsed().map(|d| d < Duration::from_secs(3)).unwrap_or(false) {
                return;
            }
        }
    }
    let _ = fs::write(SERVER_LOCK_FILE, b"1");
    let m = model_path();
    let threads = server_threads();
    let cmd = format!(
        "nice -n 15 whisper-server -m \"{}\" --host 127.0.0.1 --port {} -t {} --audio-ctx 320 -l id -bs 1 -bo 1 --no-timestamps --max-context 0 -et 2.40 -lpt -1.00 -nth 0.65",
        m.display(),
        WHISPER_PORT,
        threads
    );
    let _ = spawn_shell_detached(&cmd);
}

fn stop_server() {
    let _ = fs::remove_file(SERVER_LOCK_FILE);
    let pids = proc_pids_by_comm(&["whisper-server"], false);
    for &p in &pids {
        posix_kill(p, 15);
    }
    thread::sleep(Duration::from_millis(150));
    for &p in &pids {
        if pid_is_alive(p) {
            posix_kill(p, 9);
        }
    }
}

fn handle_server_cmd(action: &str, dry_run: bool) {
    match action {
        "start" => {
            start_server();
            notify_async("voice-hud", "997", 2000, "Whisper Server", "whisper-server AKTIF (hemat panas: nice 15)", dry_run);
        }
        "stop" => {
            stop_server();
            notify_async("voice-hud", "997", 2000, "Whisper Server", "whisper-server NONAKTIF", dry_run);
        }
        "toggle" => {
            if is_proc_comm_running("whisper-server") {
                stop_server();
                notify_async("voice-hud", "997", 2000, "Whisper Server", "whisper-server NONAKTIF", dry_run);
            } else {
                start_server();
                notify_async("voice-hud", "997", 2000, "Whisper Server", "whisper-server AKTIF (hemat panas: nice 15)", dry_run);
            }
        }
        "status" => {
            let pids = proc_pids_by_comm(&["whisper-server"], false);
            if let Some(pid) = pids.first() {
                println!("whisper-server: RUNNING (PID {pid})");
            } else {
                println!("whisper-server: STOPPED");
                std::process::exit(1);
            }
        }
        _ => {
            eprintln!("Usage: voice-core --server [start|stop|toggle|status]");
            std::process::exit(1);
        }
    }
}

fn main() {
    let mut force_ai = false;
    let mut dry_run = std::env::var("VOICE_DRY_RUN").as_deref() == Ok("1");
    let mut process_file: Option<PathBuf> = None;
    let mut test_phrase: Option<String> = None;
    let mut server_cmd: Option<String> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--ai" => force_ai = true,
            "--dry-run" => dry_run = true,
            "--server" => {
                server_cmd = Some(args.next().unwrap_or_else(|| "status".to_string()));
            }
            "--process-file" => {
                if let Some(p) = args.next() {
                    process_file = Some(PathBuf::from(p));
                }
            }
            "--test-phrase" => {
                if let Some(t) = args.next() {
                    test_phrase = Some(t);
                }
            }
            other if other.starts_with("--process-file=") => {
                process_file = Some(PathBuf::from(&other["--process-file=".len()..]));
            }
            other if other.starts_with("--test-phrase=") => {
                test_phrase = Some(other["--test-phrase=".len()..].to_string());
            }
            _ => {}
        }
    }

    if let Some(sc) = server_cmd {
        handle_server_cmd(&sc, dry_run);
        return;
    }

    if let Some(phrase) = test_phrase {
        let apps = load_or_build_apps_cache();
        let norm = normalize_phonetics(&phrase);
        let intent = classify_intent(&norm, force_ai, &apps);
        println!("INTENT: {intent:?}");
        execute_intent(intent, &norm, &apps, dry_run);
        return;
    }

    if let Some(wav) = process_file {
        process_audio_file(&wav, force_ai, false, dry_run);
        return;
    }

    let pid_path = Path::new(PID_FILE);
    if let Some(rec_pid) = read_pid_alive(pid_path) {
        if Path::new(AI_FLAG_FILE).exists() {
            force_ai = true;
        }
        let _ = fs::remove_file(AI_FLAG_FILE);
        posix_kill(rec_pid, 15);
        for _ in 0..40 {
            if !voice_rs::whisper::pid_is_alive(rec_pid) {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        let _ = fs::remove_file(pid_path);

        play_sound_async("/usr/share/sounds/freedesktop/stereo/message.oga", dry_run);
        notify_async("voice-hud", "995", 2000, "Voice AI: Memproses...", "Menganalisis audio...", dry_run);

        process_audio_file(Path::new(RAW_WAV), force_ai, true, dry_run);
    } else {
        let _ = Command::new("pkill")
            .args(["-TERM", "-f", "pw-record.*voice-act-raw\\.wav"])
            .status();
        let _ = fs::remove_file(RAW_WAV);
        let _ = fs::remove_file(CLEAN_WAV);
        let _ = fs::remove_file(PID_FILE);
        let _ = fs::remove_file(AI_FLAG_FILE);
        if force_ai {
            let _ = fs::write(AI_FLAG_FILE, b"");
        }

        thread::spawn(|| {
            ensure_mic();
            let _ = load_or_build_apps_cache();
            start_server();
        });

        play_sound_async("/usr/share/sounds/freedesktop/stereo/message-new-instant.oga", dry_run);
        thread::sleep(Duration::from_millis(100));

        if let Ok(child) = Command::new("pw-record")
            .args(["--rate=16000", "--channels=1", "--format=s16", RAW_WAV])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            let _ = fs::write(PID_FILE, child.id().to_string());
        }
        notify_async(
            "voice-hud",
            "995",
            15000,
            "Merekam...",
            "Bicara setelah ding, Super+g untuk selesai.",
            dry_run,
        );
    }
}
