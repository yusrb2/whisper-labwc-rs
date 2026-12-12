use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::whisper::command_exists;

pub const APPS_CACHE_PATH: &str = "/dev/shm/voice-apps.cache";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppKind {
    App,
    Web,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppEntry {
    pub kind: AppKind,
    pub lower_name: String,
    pub phonetic_key: String,
    pub display_name: String,
    pub terminal: bool,
    pub exec_or_url: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActionKind {
    OpenBrowser(Option<String>),
    OpenTerminal,
    OpenTerminalCmd { cmd: String, pause: bool },
    OpenDir(PathBuf),
    OpenDesktopApp { name: String, exec: String, terminal: bool },
    OpenBinary(String),
    OpenFuzzel,
    Shortcut { label: String, cmd: String },
    CloseTerminal,
    CloseBrowser,
    CloseWindow,
    CloseWebTab(String),
    CloseApp(String),
    MultiAction(Vec<ActionKind>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryKind {
    WebSearch { engine: &'static str, query: String, url: String },
    LocalCalc { expr: String, result: String },
    AssistantQuestion(String),
    AiValidatedAction(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Intent {
    Dictation(String),
    LocalAction(ActionKind),
    SmartQuery(QueryKind),
    Rejected(String),
}

const NARRATIVE_WORDS: &[&str] = &[
    "lalu", "ada", "jadi", "terus", "tapi", "kalau", "jika", "soal", "tentang",
    "pakai", "punya", "mau", "ingin", "lagi", "sedang", "sudah", "belum", "akan",
    "pernah", "di", "ke", "dari", "yang", "ini", "itu", "saya", "aku", "kamu",
    "dia", "kita", "kami", "mereka", "nanti", "tadi", "besok",
];

const EXTRA_NEG_WORDS: &[&str] = &[
    "adalah", "hanya", "cuma", "masalah", "soal", "karena", "kalau", "jika",
];

const INTRO_FILLERS: &[&str] = &["tolong", "coba", "ayo", "yuk", "eh", "silakan"];
const TRAILING_FILLERS: &[&str] = &[
    "ya", "dong", "sih", "aja", "saja", "nih", "deh", "nya", "lo", "loh", "lah", "kah", "sekarang",
];
const TARGET_INTERMEDIARIES: &[&str] = &[
    "tolong", "coba", "dong", "sih", "halaman", "alaman", "laman", "situs", "web", "website",
    "aplikasi", "app",
];

const PROTECTED_PROCS: &[&str] = &[
    "labwc", "dinit", "pipewire", "wireplumber", "whisper-server", "whisper",
    "xwayland", "systemd", "elogind", "dbus", "dbus-daemon", "seatd", "greetd",
    "bash", "zsh", "sh", "login",
];

fn clean_words(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        let lower = ch.to_ascii_lowercase();
        let mapped = match lower {
            'a'..='z' | '0'..='9' => lower,
            _ => ' ',
        };
        if mapped == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(mapped);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn strip_punct_keep_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if matches!(ch, '"' | '\n' | '\r' | '\t') {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else if ch == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

pub fn has_narrative_words(s: &str) -> bool {
    let lower = clean_words(s);
    lower.split_whitespace().any(|w| NARRATIVE_WORDS.contains(&w))
}

fn strip_edge_fillers(s: &str) -> String {
    let mut words: Vec<&str> = s.split_whitespace().collect();
    while let Some(&first) = words.first() {
        if INTRO_FILLERS.contains(&first) && words.len() > 1 {
            words.remove(0);
        } else {
            break;
        }
    }
    while let Some(&last) = words.last() {
        if TRAILING_FILLERS.contains(&last) && words.len() > 1 {
            words.pop();
        } else {
            break;
        }
    }
    words.join(" ")
}

/// Canonical phonetic key: normalizes vowels/consonants & removes double letters and spaces
/// with minimal heap allocations (replaces 19 chained `.replace()` passes).
pub fn pkey(s: &str) -> String {
    let spaced = clean_words(s);
    let mut buf = Vec::with_capacity(spaced.len());
    for w in spaced.split_whitespace() {
        let trimmed = if w.len() > 1 && w.ends_with('e') {
            &w[..w.len() - 1]
        } else {
            w
        };
        buf.extend_from_slice(trimmed.as_bytes());
    }
    if buf.is_empty() {
        return String::new();
    }

    // Pass 1 (in-place): ph->f, v->f, wh->w, oo/ou->u, ee/ea/ai/ay/ey/y->i, ck/q->k
    let mut w = 0usize;
    let mut r = 0usize;
    let n = buf.len();
    while r < n {
        let b = buf[r];
        let next = buf.get(r + 1).copied().unwrap_or(0);
        match (b, next) {
            (b'p', b'h') => {
                buf[w] = b'f';
                w += 1;
                r += 2;
            }
            (b'w', b'h') => {
                buf[w] = b'w';
                w += 1;
                r += 2;
            }
            (b'o', b'o') | (b'o', b'u') => {
                buf[w] = b'u';
                w += 1;
                r += 2;
            }
            (b'e', b'e') | (b'e', b'a') | (b'a', b'i') | (b'a', b'y') | (b'e', b'y') => {
                buf[w] = b'i';
                w += 1;
                r += 2;
            }
            (b'c', b'k') => {
                buf[w] = b'k';
                w += 1;
                r += 2;
            }
            (b'v', _) => {
                buf[w] = b'f';
                w += 1;
                r += 1;
            }
            (b'y', _) => {
                buf[w] = b'i';
                w += 1;
                r += 1;
            }
            (b'q', _) => {
                buf[w] = b'k';
                w += 1;
                r += 1;
            }
            _ => {
                buf[w] = b;
                w += 1;
                r += 1;
            }
        }
    }

    // Pass 2: ce->se, ci->si, c->k, z->s, b->p, d->t, g->k + collapse consecutive duplicates
    let mut dedup = String::with_capacity(w);
    let mut prev: Option<char> = None;
    for i in 0..w {
        let ch = match buf[i] {
            b'c' => {
                let next = if i + 1 < w { buf[i + 1] } else { 0 };
                if next == b'e' || next == b'i' {
                    's'
                } else {
                    'k'
                }
            }
            b'z' => 's',
            b'b' => 'p',
            b'd' => 't',
            b'g' => 'k',
            other => other as char,
        };
        if prev != Some(ch) {
            dedup.push(ch);
            prev = Some(ch);
        }
    }
    dedup
}

pub fn lcs_len(a: &str, b: &str) -> usize {
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();
    let n = a_bytes.len();
    let m = b_bytes.len();
    if n == 0 || m == 0 {
        return 0;
    }
    if m < 128 {
        let mut prev = [0usize; 128];
        let mut curr = [0usize; 128];
        for &ab in a_bytes {
            for j in 0..m {
                curr[j + 1] = if ab == b_bytes[j] {
                    prev[j] + 1
                } else {
                    prev[j + 1].max(curr[j])
                };
            }
            prev[..=m].copy_from_slice(&curr[..=m]);
            curr[..=m].fill(0);
        }
        return prev[m];
    }
    let mut prev = vec![0usize; m + 1];
    let mut curr = vec![0usize; m + 1];
    for &ab in a_bytes {
        for j in 0..m {
            curr[j + 1] = if ab == b_bytes[j] {
                prev[j] + 1
            } else {
                prev[j + 1].max(curr[j])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
        curr.fill(0);
    }
    prev[m]
}

pub fn sim_ratio(a: &str, b: &str) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let lcs = lcs_len(a, b);
    (2.0 * lcs as f64) / (a.len() + b.len()) as f64
}

fn push_web_entry(out: &mut Vec<AppEntry>, match_name: &str, disp: &str, url: &str) {
    let ln = clean_words(match_name);
    let pk = pkey(match_name);
    if !ln.is_empty() && !pk.is_empty() {
        out.push(AppEntry {
            kind: AppKind::Web,
            lower_name: ln,
            phonetic_key: pk,
            display_name: disp.to_string(),
            terminal: false,
            exec_or_url: url.to_string(),
        });
    }
}

fn parse_desktop_file(path: &Path, out: &mut Vec<AppEntry>) {
    let Ok(content) = fs::read_to_string(path) else {
        return;
    };
    let mut in_entry = false;
    let mut name = String::new();
    let mut exec = String::new();
    let mut terminal = false;
    let mut hidden = false;

    for line in content.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            in_entry = t == "[Desktop Entry]";
            continue;
        }
        if !in_entry {
            continue;
        }
        if let Some(v) = t.strip_prefix("Name=") {
            if name.is_empty() {
                name = v.trim().to_string();
            }
        } else if let Some(v) = t.strip_prefix("Exec=") {
            if exec.is_empty() {
                exec = v.trim().to_string();
            }
        } else if let Some(v) = t.strip_prefix("Terminal=") {
            terminal = v.trim().eq_ignore_ascii_case("true");
        } else if let Some(v) = t.strip_prefix("NoDisplay=") {
            if v.trim().eq_ignore_ascii_case("true") {
                hidden = true;
            }
        } else if let Some(v) = t.strip_prefix("Hidden=") {
            if v.trim().eq_ignore_ascii_case("true") {
                hidden = true;
            }
        }
    }

    if hidden || name.is_empty() || exec.is_empty() {
        return;
    }

    let cleaned_exec: String = exec
        .split_whitespace()
        .filter(|tok| {
            !matches!(
                *tok,
                "%f" | "%F" | "%u" | "%U" | "%d" | "%D" | "%n" | "%N" | "%i" | "%c" | "%k" | "%v" | "%m"
            )
        })
        .collect::<Vec<_>>()
        .join(" ");

    if cleaned_exec.is_empty() || cleaned_exec == "foot --server" {
        return;
    }

    let ln = clean_words(&name);
    let pk = pkey(&name);
    if !ln.is_empty() && !pk.is_empty() {
        out.push(AppEntry {
            kind: AppKind::App,
            lower_name: ln,
            phonetic_key: pk,
            display_name: name.clone(),
            terminal,
            exec_or_url: cleaned_exec.clone(),
        });
    }

    if let Some(first_tok) = cleaned_exec.split_whitespace().next() {
        let bin = first_tok.rsplit('/').next().unwrap_or(first_tok);
        let bin_ln = clean_words(bin);
        let bin_pk = pkey(bin);
        if !bin_ln.is_empty() && !bin_pk.is_empty() && !bin.eq_ignore_ascii_case(&name) {
            out.push(AppEntry {
                kind: AppKind::App,
                lower_name: bin_ln,
                phonetic_key: bin_pk,
                display_name: name,
                terminal,
                exec_or_url: cleaned_exec,
            });
        }
    }
}

fn dir_mtime(p: &Path) -> Option<SystemTime> {
    fs::metadata(p).ok()?.modified().ok()
}

fn sanitize_cache_field(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\t' | '\r' | '\n' => ' ',
            _ => c,
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn serialize_apps_cache(entries: &[AppEntry]) -> String {
    let mut seen: HashSet<(&'static str, String, String)> = HashSet::new();
    let mut serialized = String::new();
    for e in entries {
        let k = match e.kind {
            AppKind::App => "APP",
            AppKind::Web => "WEB",
        };
        let ln = sanitize_cache_field(&e.lower_name);
        let pk = sanitize_cache_field(&e.phonetic_key);
        let dn = sanitize_cache_field(&e.display_name);
        let ex = sanitize_cache_field(&e.exec_or_url);
        if ln.is_empty() || pk.is_empty() || ex.is_empty() {
            continue;
        }
        if !seen.insert((k, ln.clone(), ex.clone())) {
            continue;
        }
        serialized.push_str(&format!(
            "{k}\t{ln}\t{pk}\t{dn}\t{}\t{ex}\n",
            if e.terminal { "1" } else { "0" }
        ));
    }
    serialized
}

pub fn deserialize_apps_cache(text: &str) -> Vec<AppEntry> {
    let mut entries = Vec::new();
    for line in text.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() == 6 && !cols[1].is_empty() && !cols[2].is_empty() && !cols[5].is_empty() {
            let kind = if cols[0] == "WEB" {
                AppKind::Web
            } else {
                AppKind::App
            };
            entries.push(AppEntry {
                kind,
                lower_name: cols[1].to_string(),
                phonetic_key: cols[2].to_string(),
                display_name: cols[3].to_string(),
                terminal: cols[4] == "1",
                exec_or_url: cols[5].to_string(),
            });
        }
    }
    entries
}

pub fn load_or_build_apps_cache() -> Vec<AppEntry> {
    let cache_path = Path::new(APPS_CACHE_PATH);
    let sys_dir = Path::new("/usr/share/applications");
    let home_dir = std::env::var("HOME").unwrap_or_default();
    let user_dir = PathBuf::from(&home_dir).join(".local/share/applications");

    let mut cache_fresh = false;
    if let Some(cache_mt) = dir_mtime(cache_path) {
        let sys_newer = dir_mtime(sys_dir).map(|m| m > cache_mt).unwrap_or(false);
        let usr_newer = dir_mtime(&user_dir).map(|m| m > cache_mt).unwrap_or(false);
        let bin_newer = std::env::current_exe()
            .ok()
            .and_then(|p| dir_mtime(&p))
            .map(|m| m > cache_mt)
            .unwrap_or(false);
        if !sys_newer && !usr_newer && !bin_newer {
            cache_fresh = true;
        }
    }

    if cache_fresh {
        if let Ok(text) = fs::read_to_string(cache_path) {
            let entries = deserialize_apps_cache(&text);
            if !entries.is_empty() {
                return entries;
            }
        }
    }

    let mut entries = Vec::new();
    for dir in [sys_dir, user_dir.as_path()] {
        if let Ok(rd) = fs::read_dir(dir) {
            let mut paths: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("desktop"))
                .collect();
            paths.sort();
            for p in paths {
                parse_desktop_file(&p, &mut entries);
            }
        }
    }

    push_web_entry(&mut entries, "wikipedia", "Wikipedia", "https://id.wikipedia.org");
    push_web_entry(&mut entries, "whatsapp", "WhatsApp Web", "https://web.whatsapp.com");
    push_web_entry(&mut entries, "wa", "WhatsApp Web", "https://web.whatsapp.com");
    push_web_entry(&mut entries, "youtube", "YouTube", "https://youtube.com");
    push_web_entry(&mut entries, "github", "GitHub", "https://github.com");
    push_web_entry(&mut entries, "gmail", "Gmail", "https://mail.google.com");
    push_web_entry(&mut entries, "chatgpt", "ChatGPT", "https://chatgpt.com");
    push_web_entry(&mut entries, "gemini", "Gemini", "https://gemini.google.com");
    push_web_entry(&mut entries, "telegram", "Telegram Web", "https://web.telegram.org");
    push_web_entry(&mut entries, "discord", "Discord", "https://discord.com/app");
    push_web_entry(&mut entries, "spotify", "Spotify", "https://open.spotify.com");
    push_web_entry(&mut entries, "instagram", "Instagram", "https://instagram.com");
    push_web_entry(&mut entries, "reddit", "Reddit", "https://reddit.com");
    push_web_entry(&mut entries, "maps", "Google Maps", "https://maps.google.com");
    push_web_entry(&mut entries, "drive", "Google Drive", "https://drive.google.com");

    let serialized = serialize_apps_cache(&entries);
    let tmp = "/dev/shm/voice-apps.cache.tmp";
    if fs::write(tmp, &serialized).is_ok() {
        let _ = fs::rename(tmp, cache_path);
    }

    deserialize_apps_cache(&serialized)
}

pub fn match_app_or_web<'a>(query: &str, min_sim: f64, apps: &'a [AppEntry]) -> Option<&'a AppEntry> {
    let ql = clean_words(query);
    let qp = pkey(&ql);
    if ql.is_empty() || qp.is_empty() {
        return None;
    }

    let mut best_score = 0.0_f64;
    let mut best_entry: Option<&AppEntry> = None;

    for e in apps {
        let score = if e.lower_name == ql {
            2.0
        } else if e.phonetic_key == qp {
            1.5
        } else if (ql.len() >= 4
            && e.lower_name
                .split_whitespace()
                .any(|w| w == ql || w.starts_with(&ql)))
            || (ql.contains(' ') && ql.len() >= 6 && e.lower_name.contains(&ql))
        {
            1.1 - (e.lower_name.len().saturating_sub(ql.len()) as f64) * 0.005
        } else if qp.len() >= 3 {
            let mut r = sim_ratio(&qp, &e.phonetic_key);
            if qp.len() >= 4
                && qp.len() * 2 >= e.phonetic_key.len()
                && e.phonetic_key.contains(&qp)
                && 0.85 > r
            {
                r = 0.85;
            }
            if r >= min_sim {
                r
            } else {
                0.0
            }
        } else {
            0.0
        };

        if score > best_score {
            best_score = score;
            best_entry = Some(e);
        }
    }

    best_entry
}

/// Removes repeated initial/inline phrases (case-insensitive) and normalizes command prefixes.
pub fn normalize_phonetics(raw: &str) -> String {
    let mut text = strip_punct_keep_case(raw).replace('"', "");
    text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return text;
    }

    // Cut repetition loops where the opening phrase repeats 2+ times ("Buka terminal, buka terminal, ...")
    let lower = text.to_ascii_lowercase();
    for sep in [", ", " "] {
        if let Some(idx) = lower.find(sep) {
            if idx >= 3 && idx <= 30 {
                let head_clean = clean_words(&text[..idx]);
                let rest = text[idx + sep.len()..].trim_start();
                let rest_clean = clean_words(rest);
                if !head_clean.is_empty() && rest_clean.starts_with(&head_clean) {
                    text = text[..idx].trim_end_matches(',').trim().to_string();
                    break;
                }
            }
        }
    }

    // Rewrite phonetic command openers
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() >= 2 {
        let fw = words[0].to_ascii_lowercase();
        let rest_slice = &words[1..];
        let rest_str = rest_slice.join(" ");
        let rest_clean = clean_words(&rest_str);

        if fw == "bukak" || fw == "puka" {
            text = format!("buka {rest_str}");
        } else if fw == "bukan" {
            let rwords: Vec<&str> = rest_clean.split_whitespace().collect();
            if (1..=3).contains(&rwords.len())
                && !rwords.iter().any(|w| NARRATIVE_WORDS.contains(w) || EXTRA_NEG_WORDS.contains(w))
            {
                text = format!("buka {rest_str}");
            }
        }
    }

    text.trim().to_string()
}

pub fn is_hallucination(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.starts_with('[')
        || trimmed.starts_with('(')
        || trimmed.starts_with('<')
        || (trimmed.starts_with('*') && trimmed.ends_with('*'))
    {
        return true;
    }

    let alnum_count = trimmed.chars().filter(|c| c.is_ascii_alphanumeric()).count();
    if alnum_count < 2 {
        return true;
    }

    let clean = clean_words(trimmed);
    let blacklist: HashSet<&str> = [
        "",
        "thank you",
        "thanks",
        "thanks for watching",
        "thank you for watching",
        "terima kasih",
        "terima kasih banyak",
        "terima kasih sudah menonton",
        "terima kasih telah menonton",
        "terima kasih telah menontonnya",
        "sampai jumpa",
        "bye",
        "bye bye",
        "subtitles",
        "subtitle",
        "subtitles by amara org",
        "amara",
        "amara org",
        "mbc",
        "watching",
        "subscribe",
        "like and subscribe",
        "you",
        "silence",
        "musik",
        "music",
        "music playing",
        "applause",
        "laughter",
        "tertawa",
        "tepuk tangan",
        "berbicara",
        "suara di atas",
    ]
    .into_iter()
    .collect();

    if blacklist.contains(clean.as_str()) {
        return true;
    }
    let cwords: Vec<&str> = clean.split_whitespace().collect();
    if cwords.len() >= 3 && cwords.iter().all(|&w| w == cwords[0]) {
        return true;
    }
    if clean.contains("amara org")
        || clean.contains("subtitles by")
        || clean.contains("transkripsi ucapan bahasa indonesia")
        || clean.contains("perintah dan dikte bahasa indonesia")
        || clean.contains("buka tutup cari browser")
        || clean.contains("youtube wikipedia google whatsapp")
        || clean.contains("halo sistem hai komputer oke asisten")
    {
        return true;
    }
    false
}

fn fuzzy_match_action_verb(verb: &str) -> Option<&'static str> {
    let vp = pkey(verb);
    if vp.is_empty() {
        return None;
    }
    let candidates = ["tutup", "keluar", "buka"];
    let mut best: Option<&'static str> = None;
    let mut best_r = 0.0_f64;
    for c in candidates {
        let r = sim_ratio(&vp, &pkey(c));
        if r > best_r {
            best_r = r;
            best = Some(c);
        }
    }
    if best_r >= 0.74 {
        best
    } else {
        None
    }
}

fn strip_polite_prefix<'a>(words: &'a [&'a str]) -> (&'a [&'a str], bool) {
    let mut rest = words;
    let mut stripped_polite = false;

    const MULTI_PREFIXES: &[&[&str]] = &[
        &["bisakah", "kamu", "tolong"],
        &["bisa", "kamu", "tolong"],
        &["bisaka", "kamu", "tolong"],
        &["bisakah", "kamu"],
        &["bisa", "kamu"],
        &["bisaka", "kamu"],
        &["bisa", "kah", "kamu"],
        &["maukah", "kamu"],
        &["dapatkah", "kamu"],
        &["tolong", "kamu"],
        &["bisakah", "anda"],
        &["bisa", "tolong"],
        &["minta", "tolong"],
    ];
    for p in MULTI_PREFIXES {
        if rest.len() > p.len() && &rest[..p.len()] == *p {
            rest = &rest[p.len()..];
            stripped_polite = true;
            break;
        }
    }
    if !stripped_polite
        && rest.len() > 1
        && matches!(rest[0], "bisakah" | "bisaka" | "maukah" | "dapatkah" | "mohon")
    {
        rest = &rest[1..];
        stripped_polite = true;
    }

    while let Some(&first) = rest.first() {
        if INTRO_FILLERS.contains(&first) && rest.len() > 1 {
            rest = &rest[1..];
        } else {
            break;
        }
    }
    (rest, stripped_polite)
}

fn map_canonical_verb(fw: &str) -> Option<&'static str> {
    match fw {
        "toto" | "tutub" | "tutupin" | "tutuk" | "menutup" | "menutupkan" | "close" | "exit"
        | "quit" | "kill" | "matikan" | "hentikan" => Some("tutup"),
        "kluar" | "keluarin" | "keluarlah" => Some("keluar"),
        "membuka" | "membukakan" | "memuka" | "membukak" | "bukak" | "bukain" | "puka" | "open"
        | "launch" | "blondes" | "lunch" | "laun" | "start" | "jalankan" | "menjalankan" => {
            Some("buka")
        }
        "mencari" => Some("cari"),
        "memutar" => Some("putar"),
        "mengupdate" | "memperbarui" => Some("update"),
        "mengecek" => Some("cek"),
        _ => None,
    }
}

pub fn canonicalize_action_phrase(raw: &str, apps: &[AppEntry]) -> String {
    let cleaned = clean_words(raw);
    if cleaned.is_empty() {
        return cleaned;
    }
    let mut s = strip_edge_fillers(&cleaned);
    let temp_words: Vec<&str> = s.split_whitespace().collect();
    if temp_words.is_empty() {
        return s;
    }

    // Only keep polite-request stripping ("bisakah kamu ...") when the remainder is a real action/shortcut
    let cand_opt = {
        let (candidate_words, was_polite) = strip_polite_prefix(&temp_words);
        if was_polite && !candidate_words.is_empty() {
            let cand_joined = candidate_words.join(" ");
            let cfw = candidate_words[0];
            let is_direct_action = matches!(
                cfw,
                "buka" | "tutup" | "keluar" | "putar" | "play" | "cari" | "search"
                    | "update" | "perbarui" | "upgrade" | "cek" | "periksa" | "restart"
            ) || map_canonical_verb(cfw).is_some()
                || (candidate_words.len() >= 2 && fuzzy_match_action_verb(cfw).is_some())
                || shortcut_action(&cand_joined).is_some();
            if is_direct_action {
                Some(cand_joined)
            } else {
                None
            }
        } else {
            None
        }
    };
    if let Some(cand_joined) = cand_opt {
        s = cand_joined;
    }

    let words: Vec<&str> = s.split_whitespace().collect();
    if words.is_empty() {
        return s;
    }

    let fw = words[0];
    let rest = if words.len() > 1 {
        words[1..].join(" ")
    } else {
        String::new()
    };

    if let Some(v) = map_canonical_verb(fw) {
        s = if rest.is_empty() {
            v.to_string()
        } else {
            format!("{v} {rest}")
        };
    } else if !has_narrative_words(&s) && words.len() >= 2 && words.len() <= 4 && fw.len() >= 3 {
        let already_known = matches!(
            fw,
            "buka" | "tutup" | "keluar" | "putar" | "play" | "cari" | "search"
                | "update" | "perbarui" | "upgrade" | "cek" | "periksa" | "restart"
        );
        if !already_known {
            let mut rest_words: Vec<&str> = rest.split_whitespace().collect();
            while let Some(&first_r) = rest_words.first() {
                if TARGET_INTERMEDIARIES.contains(&first_r) && rest_words.len() > 1 {
                    rest_words.remove(0);
                } else {
                    break;
                }
            }
            let rest_clean = rest_words.join(" ");
            let known_sys = matches!(
                rest_clean.as_str(),
                "browser" | "terminal" | "konsol" | "shell" | "foot" | "fuzzel" | "launcher"
                    | "tab" | "jendela" | "window" | "folder" | "downloads" | "documents"
            );
            if known_sys || match_app_or_web(&rest_clean, 0.74, apps).is_some() {
                if let Some(v) = fuzzy_match_action_verb(fw) {
                    s = format!("{v} {rest}");
                }
            }
        }
    }
    s
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.as_bytes() {
        match *b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'.' | b'_' | b'~' | b'-' => {
                out.push(*b as char);
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

fn shortcut_action(cmd: &str) -> Option<ActionKind> {
    let (label, sh) = match cmd {
        "volume naik" | "besarkan volume" | "suara naik" => {
            ("Volume Naik", "wpctl set-volume -l 1.2 @DEFAULT_AUDIO_SINK@ 10%+")
        }
        "volume turun" | "kecilkan volume" | "suara turun" => {
            ("Volume Turun", "wpctl set-volume @DEFAULT_AUDIO_SINK@ 10%-")
        }
        "mute" | "bisukan" | "unmute" => {
            ("Mute Toggle", "wpctl set-mute @DEFAULT_AUDIO_SINK@ toggle")
        }
        "terangkan layar" | "brightness naik" => ("Brightness Naik", "brightnessctl set +10%"),
        "redupkan layar" | "brightness turun" => ("Brightness Turun", "brightnessctl set 10%-"),
        "screenshot" | "tangkap layar" => ("Screenshot", "grim - | wl-copy"),
        "tutup tab" | "close tab" => ("Tutup Tab", "wtype -M ctrl -k w -m ctrl"),
        "tab baru" | "new tab" => ("Tab Baru", "wtype -M ctrl -k t -m ctrl"),
        "pindah jendela" | "alt tab" => ("Pindah Jendela", "wtype -M alt -k Tab -m alt"),
        "layar penuh" | "fullscreen" => ("Fullscreen", "wtype -k F11"),
        "salin" | "copy" => ("Salin", "wtype -M ctrl -k c -m ctrl"),
        "tempel" | "paste" => ("Tempel", "wtype -M ctrl -k v -m ctrl"),
        "undo" | "urungkan" => ("Undo", "wtype -M ctrl -k z -m ctrl"),
        "enter" | "kirim" => ("Enter", "wtype -k Return"),
        _ => return None,
    };
    Some(ActionKind::Shortcut {
        label: label.to_string(),
        cmd: sh.to_string(),
    })
}

fn build_search_query(site: &str, q: String) -> Option<QueryKind> {
    let (engine, base) = match site {
        "youtube" | "yutub" => ("YouTube", "https://www.youtube.com/results?search_query="),
        "wikipedia" | "wiki" => ("Wikipedia", "https://id.wikipedia.org/w/index.php?search="),
        "google" => ("Google", "https://www.google.com/search?q="),
        _ => return None,
    };
    Some(QueryKind::WebSearch {
        engine,
        url: format!("{base}{}", url_encode(&q)),
        query: q,
    })
}

fn try_web_search(cmd: &str) -> Option<QueryKind> {
    let words: Vec<&str> = cmd.split_whitespace().collect();
    if words.len() < 2 {
        return None;
    }

    if words[0] == "buka" && matches!(words[1], "youtube" | "yutub") && words.len() >= 3 {
        return build_search_query("youtube", words[2..].join(" "));
    }

    if !matches!(words[0], "cari" | "search" | "putar" | "play") {
        return None;
    }
    let rest = &words[1..];
    if rest.len() >= 3 && rest[rest.len() - 2] == "di" {
        return build_search_query(rest[rest.len() - 1], rest[..rest.len() - 2].join(" "));
    }
    if rest.len() >= 3 && rest[0] == "di" {
        return build_search_query(rest[1], rest[2..].join(" "));
    }
    if matches!(words[0], "cari" | "search") && !has_narrative_words(cmd) {
        return build_search_query("google", rest.join(" "));
    }

    None
}

fn close_action(cmd: &str, apps: &[AppEntry]) -> Option<Intent> {
    let mut parts: Vec<&str> = cmd.split_whitespace().collect();
    if parts.len() < 2 || !matches!(parts[0], "tutup" | "keluar") {
        return None;
    }
    let mut target_words = parts.split_off(1);
    while let Some(&last) = target_words.last() {
        if TRAILING_FILLERS.contains(&last) && target_words.len() > 1 {
            target_words.pop();
        } else {
            break;
        }
    }

    let raw_target = target_words.join(" ");
    if matches!(raw_target.as_str(), "jendela" | "window" | "aplikasi" | "app") {
        return Some(Intent::LocalAction(ActionKind::CloseWindow));
    }

    while let Some(&first) = target_words.first() {
        if TARGET_INTERMEDIARIES.contains(&first) && target_words.len() > 1 {
            target_words.remove(0);
        } else {
            break;
        }
    }
    let target = target_words.join(" ");

    if matches!(target.as_str(), "terminal" | "termina" | "terni" | "konsol" | "shell" | "foot") {
        return Some(Intent::LocalAction(ActionKind::CloseTerminal));
    }
    if matches!(target.as_str(), "browser" | "broser" | "proseron" | "peramban" | "zen" | "firefox" | "chrome") {
        return Some(Intent::LocalAction(ActionKind::CloseBrowser));
    }

    let mut proc_q = target.clone();
    let mut matched_known = false;
    if let Some(entry) = match_app_or_web(&target, 0.72, apps) {
        matched_known = true;
        match entry.kind {
            AppKind::Web => {
                return Some(Intent::LocalAction(ActionKind::CloseWebTab(entry.display_name.clone())));
            }
            AppKind::App => {
                if let Some(first_tok) = entry.exec_or_url.split_whitespace().next() {
                    proc_q = first_tok.rsplit('/').next().unwrap_or(first_tok).to_string();
                }
            }
        }
    }

    let pl = proc_q.to_ascii_lowercase();
    if PROTECTED_PROCS.iter().any(|p| pl == *p || pl.contains(p)) {
        return Some(Intent::Rejected(format!(
            "Proses sistem {proc_q} dilindungi dan tidak boleh dimatikan."
        )));
    }

    if !matched_known && !crate::whisper::is_proc_comm_running(&proc_q) {
        return Some(Intent::Rejected(format!(
            "Aplikasi '{target}' tidak ditemukan atau tidak sedang berjalan."
        )));
    }

    Some(Intent::LocalAction(ActionKind::CloseApp(proc_q)))
}

fn resolve_terminal_subcmd(sub: &str) -> Option<String> {
    match sub {
        "update" | "update sistem" | "upgrade" | "upgrade sistem" | "perbarui sistem" | "pacman syu" => {
            Some("sudo pacman -Syu".to_string())
        }
        "status dinit" | "servis dinit" | "dinit" | "service" => Some("dinitctl list".to_string()),
        "disk" | "penyimpanan" | "storage" | "df" => Some("df -h".to_string()),
        "memori" | "ram" | "memory" => Some("free -h".to_string()),
        "jaringan" | "network" | "ip" => Some("ip -br a".to_string()),
        _ => {
            let lower = sub.to_ascii_lowercase();
            if lower.contains("rm -")
                || lower.contains("mkfs")
                || lower.contains("dd if=")
                || lower.contains("shutdown")
                || lower.contains("reboot")
                || lower.contains(":(){")
            {
                None
            } else {
                Some(sub.to_string())
            }
        }
    }
}

fn resolve_local_action(cmd_lower: &str, allow_split: bool, apps: &[AppEntry]) -> Option<Intent> {
    if let Some(sc) = shortcut_action(cmd_lower) {
        return Some(Intent::LocalAction(sc));
    }

    if let Some(ws) = try_web_search(cmd_lower) {
        return Some(Intent::SmartQuery(ws));
    }

    let words: Vec<&str> = cmd_lower.split_whitespace().collect();
    if words.is_empty() {
        return None;
    }
    let fw = words[0];
    let is_open = matches!(fw, "buka" | "putar" | "play" | "cari" | "search");
    let is_close = matches!(fw, "tutup" | "keluar");
    let is_sys = matches!(fw, "update" | "perbarui" | "upgrade" | "cek" | "periksa" | "restart");
    if !is_open && !is_close && !is_sys {
        return None;
    }

    let has_connector = cmd_lower.contains(" dan ") || cmd_lower.contains(" lalu ");
    if has_narrative_words(cmd_lower) && !(allow_split && has_connector) {
        return None;
    }

    if is_close {
        return close_action(cmd_lower, apps);
    }

    let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/home/yusrTix".to_string()));

    // Terminal + Update Sistem
    if (fw == "buka"
        && words.iter().any(|w| matches!(*w, "terminal" | "konsol" | "shell" | "foot"))
        && words.iter().any(|w| matches!(*w, "update" | "upgrade" | "perbarui")))
        || (matches!(fw, "update" | "upgrade" | "perbarui")
            && words.get(1).is_some_and(|w| {
                matches!(*w, "sistem" | "system" | "paket" | "package" | "packages" | "arch" | "artix")
            }))
    {
        return Some(Intent::LocalAction(ActionKind::OpenTerminalCmd {
            cmd: "sudo pacman -Syu".to_string(),
            pause: true,
        }));
    }

    // "buka terminal dan/lalu cek/jalankan <cmd>" or "cek/jalankan <cmd> di terminal"
    if fw == "buka"
        && words.len() >= 5
        && matches!(words[1], "terminal" | "konsol" | "shell" | "foot")
        && matches!(words[2], "dan" | "lalu" | "and" | "then")
        && matches!(words[3], "cek" | "check" | "lihat" | "jalankan" | "run" | "tampilkan")
    {
        let sub = words[4..].join(" ");
        let resolved = resolve_terminal_subcmd(&sub)?;
        return Some(Intent::LocalAction(ActionKind::OpenTerminalCmd {
            cmd: resolved,
            pause: true,
        }));
    }
    if matches!(fw, "cek" | "check" | "lihat")
        && words.len() >= 4
        && words[words.len() - 2] == "di"
        && matches!(words[words.len() - 1], "terminal" | "konsol" | "shell" | "foot")
    {
        let sub = words[1..words.len() - 2].join(" ");
        let resolved = resolve_terminal_subcmd(&sub)?;
        return Some(Intent::LocalAction(ActionKind::OpenTerminalCmd {
            cmd: resolved,
            pause: true,
        }));
    }

    // Core system commands
    match cmd_lower {
        "buka browser" | "buka broser" | "buka proseron" | "buka peramban" => {
            return Some(Intent::LocalAction(ActionKind::OpenBrowser(None)));
        }
        "buka terminal" | "buka termina" | "buka terni" | "buka konsol" | "buka shell" => {
            return Some(Intent::LocalAction(ActionKind::OpenTerminal));
        }
        "buka folder" | "buka file" | "buka file manager" | "buka home" | "buka direktori" => {
            return Some(Intent::LocalAction(ActionKind::OpenDir(home)));
        }
        "buka folder download" | "buka folder downloads" | "buka download" | "buka downloads" | "buka unduhan" => {
            return Some(Intent::LocalAction(ActionKind::OpenDir(home.join("Downloads"))));
        }
        "buka folder dokumen" | "buka folder documents" | "buka dokumen" | "buka documents" => {
            return Some(Intent::LocalAction(ActionKind::OpenDir(home.join("Documents"))));
        }
        "buka config" | "buka konfigurasi" | "buka konfig" => {
            return Some(Intent::LocalAction(ActionKind::OpenDir(home.join(".config"))));
        }
        "buka bashrc" | "buka basersi" => {
            let editor = std::env::var("EDITOR").unwrap_or_else(|_| "micro".to_string());
            return Some(Intent::LocalAction(ActionKind::OpenTerminalCmd {
                cmd: format!("{editor} \"{}/.bashrc\"", home.display()),
                pause: false,
            }));
        }
        "buka config labwc" | "buka pengaturan labwc" | "buka konfigurasi labwc" | "buka labwc" => {
            return Some(Intent::LocalAction(ActionKind::OpenDir(home.join(".config/labwc"))));
        }
        "buka launcher" | "buka fuzzel" | "buka menu" | "buka aplikasi" => {
            return Some(Intent::LocalAction(ActionKind::OpenFuzzel));
        }
        _ => {}
    }

    // Multi-action split ("dan" / "lalu")
    if allow_split && has_connector {
        let clauses: Vec<String> = cmd_lower
            .replace(" dan ", "\n")
            .replace(" lalu ", "\n")
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();
        if clauses.len() >= 2 {
            let mut actions = Vec::new();
            let mut all_ok = true;
            for cl in &clauses {
                let canon_cl = canonicalize_action_phrase(cl, apps);
                match resolve_local_action(&canon_cl, false, apps) {
                    Some(Intent::LocalAction(act)) => actions.push(act),
                    _ => {
                        all_ok = false;
                        break;
                    }
                }
            }
            if all_ok && !actions.is_empty() {
                return Some(Intent::LocalAction(ActionKind::MultiAction(actions)));
            }
        }
    }

    // Generic "buka <target>"
    if fw == "buka" && words.len() >= 2 {
        let mut twords: Vec<&str> = words[1..].to_vec();
        while let Some(&f) = twords.first() {
            if TARGET_INTERMEDIARIES.contains(&f) && twords.len() > 1 {
                twords.remove(0);
            } else {
                break;
            }
        }
        let target = twords.join(" ");
        let folder_name = target.strip_prefix("folder ").unwrap_or(&target);
        if !folder_name.is_empty() {
            let cand1 = home.join(folder_name);
            if cand1.is_dir() {
                return Some(Intent::LocalAction(ActionKind::OpenDir(cand1)));
            }
            let mut chars = folder_name.chars();
            if let Some(first_c) = chars.next() {
                let cap = format!("{}{}", first_c.to_ascii_uppercase(), chars.as_str());
                let cand2 = home.join(cap);
                if cand2.is_dir() {
                    return Some(Intent::LocalAction(ActionKind::OpenDir(cand2)));
                }
            }
        }

        if matches!(
            target.as_str(),
            "app" | "halaman" | "alaman" | "laman" | "situs" | "web" | "website"
        ) {
            return Some(Intent::Rejected(
                "Target aplikasi atau situs belum disebutkan dengan jelas.".to_string(),
            ));
        }

        if let Some(entry) = match_app_or_web(&target, 0.72, apps) {
            return match entry.kind {
                AppKind::Web => Some(Intent::LocalAction(ActionKind::OpenBrowser(Some(
                    entry.exec_or_url.clone(),
                )))),
                AppKind::App => Some(Intent::LocalAction(ActionKind::OpenDesktopApp {
                    name: entry.display_name.clone(),
                    exec: entry.exec_or_url.clone(),
                    terminal: entry.terminal,
                })),
            };
        }

        const ALLOWED_OPEN_BINS: &[&str] = &[
            "firefox",
            "chromium",
            "google-chrome-stable",
            "zen-browser",
            "foot",
            "alacritty",
            "kitty",
            "wezterm",
            "thunar",
            "pcmanfm",
            "nemo",
            "dolphin",
            "gimp",
            "inkscape",
            "vlc",
            "mpv",
            "obs",
            "code",
            "htop",
            "btop",
            "pavucontrol",
            "fuzzel",
        ];
        if !target.contains(' ')
            && ALLOWED_OPEN_BINS.contains(&target.as_str())
            && command_exists(&target)
        {
            return Some(Intent::LocalAction(ActionKind::OpenBinary(target)));
        }
    }

    // Keyword-anchored fallback (1-4 words starting with open verb, no narrative words)
    if allow_split && is_open && words.len() <= 4 && !has_narrative_words(cmd_lower) {
        if words.iter().any(|w| matches!(*w, "terminal" | "konsol" | "shell")) {
            return Some(Intent::LocalAction(ActionKind::OpenTerminal));
        }
        if words.iter().any(|w| matches!(*w, "browser" | "zen" | "firefox" | "chrome")) {
            return Some(Intent::LocalAction(ActionKind::OpenBrowser(None)));
        }
        if words.iter().any(|w| matches!(*w, "fuzzel" | "launcher")) {
            return Some(Intent::LocalAction(ActionKind::OpenFuzzel));
        }
        if let Some(&last_w) = words.last() {
            if last_w.len() >= 4 {
                if let Some(entry) = match_app_or_web(last_w, 0.74, apps) {
                    if entry.kind == AppKind::Web {
                        return Some(Intent::LocalAction(ActionKind::OpenBrowser(Some(
                            entry.exec_or_url.clone(),
                        ))));
                    }
                }
            }
        }
    }

    None
}

pub fn local_calc(raw: &str) -> Option<(String, String)> {
    // Preserve decimal dots by parsing from lowercase raw without stripping '.'
    let raw_lower = raw.to_ascii_lowercase();
    let mut expr_raw = raw_lower.trim();
    if let Some(r) = expr_raw.strip_prefix("hitung ") {
        expr_raw = r;
    } else if let Some(r) = expr_raw.strip_prefix("berapa ") {
        expr_raw = r;
    }
    let expr = expr_raw
        .replace('?', " ")
        .replace("ditambah", "+")
        .replace("tambah", "+")
        .replace("plus", "+")
        .replace("dikurangi", "-")
        .replace("kurang", "-")
        .replace("minus", "-")
        .replace("dikali", "*")
        .replace("kali", "*")
        .replace(" x ", "*")
        .replace("dibagi", "/")
        .replace("bagi", "/");

    let compact: String = expr.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return None;
    }
    let val = eval_arith(&compact)?;
    let formatted = if (val - val.round()).abs() < 1e-9 {
        format!("{}", val.round() as i64)
    } else {
        let s = format!("{val:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    };
    Some((compact, formatted))
}

fn eval_arith(s: &str) -> Option<f64> {
    let bytes = s.as_bytes();
    let mut pos = 0;
    let res = parse_expr(bytes, &mut pos)?;
    if pos == bytes.len() && res.is_finite() {
        Some(res)
    } else {
        None
    }
}

fn parse_expr(b: &[u8], pos: &mut usize) -> Option<f64> {
    let mut lhs = parse_term(b, pos)?;
    while *pos < b.len() {
        let op = b[*pos];
        if op != b'+' && op != b'-' {
            break;
        }
        *pos += 1;
        let rhs = parse_term(b, pos)?;
        if op == b'+' {
            lhs += rhs;
        } else {
            lhs -= rhs;
        }
    }
    Some(lhs)
}

fn parse_term(b: &[u8], pos: &mut usize) -> Option<f64> {
    let mut lhs = parse_num(b, pos)?;
    while *pos < b.len() {
        let op = b[*pos];
        if op != b'*' && op != b'/' {
            break;
        }
        *pos += 1;
        let rhs = parse_num(b, pos)?;
        if op == b'*' {
            lhs *= rhs;
        } else {
            if rhs.abs() < 1e-12 {
                return None;
            }
            lhs /= rhs;
        }
    }
    Some(lhs)
}

fn parse_num(b: &[u8], pos: &mut usize) -> Option<f64> {
    let start = *pos;
    let mut seen_digit = false;
    let mut seen_dot = false;
    while *pos < b.len() {
        let c = b[*pos];
        if c.is_ascii_digit() {
            seen_digit = true;
            *pos += 1;
        } else if c == b'.' && !seen_dot {
            seen_dot = true;
            *pos += 1;
        } else {
            break;
        }
    }
    if !seen_digit {
        return None;
    }
    std::str::from_utf8(&b[start..*pos]).ok()?.parse::<f64>().ok()
}

pub fn is_question_or_calc(raw: &str) -> bool {
    let cleaned = clean_words(raw);
    let words: Vec<&str> = cleaned.split_whitespace().collect();
    if words.len() < 2 {
        return false;
    }

    // Everyday chat ("apa kabar kamu", "kenapa belum tidur") stays Dictation unless explicit
    let has_chat_cue = words.iter().any(|w| {
        matches!(
            *w,
            "kabar" | "kamu" | "kau" | "kalian" | "aku" | "saya" | "kita" | "kami" | "dia" | "mereka"
        )
    });
    if matches!(words[0], "tanya" | "jelaskan" | "hitung") {
        return true;
    }
    if words[0] == "berapa" && local_calc(raw).is_some() {
        return true;
    }
    if has_chat_cue {
        return false;
    }
    if words[0] == "apa" && matches!(words.get(1), Some(&"itu" | &"arti" | &"perbedaan" | &"ibu")) {
        return true;
    }
    if words[0] == "siapa" && matches!(words.get(1), Some(&"itu" | &"penemu" | &"presiden")) {
        return true;
    }
    if words[0] == "bagaimana" && words.get(1) == Some(&"cara") {
        return true;
    }
    false
}

pub fn is_free_command(raw: &str, apps: &[AppEntry]) -> bool {
    let canon = canonicalize_action_phrase(raw, apps);
    let words: Vec<&str> = canon.split_whitespace().collect();
    if words.is_empty() || has_narrative_words(&canon) {
        return false;
    }
    if matches!(
        words[0],
        "buka" | "keluar" | "tutup" | "putar" | "play" | "cari" | "search"
            | "update" | "perbarui" | "upgrade" | "cek" | "periksa" | "restart"
    ) {
        return true;
    }
    if (2..=3).contains(&words.len()) {
        return words.iter().any(|w| {
            matches!(
                *w,
                "terminal" | "browser" | "folder" | "file" | "config" | "bashrc"
                    | "update" | "sistem" | "youtube" | "whatsapp" | "wikipedia"
                    | "google" | "cari" | "putar" | "musik" | "video" | "wifi"
                    | "bluetooth" | "volume" | "audio" | "layar" | "aplikasi" | "app"
            )
        });
    }
    false
}

pub fn is_strict_action_prefix(raw: &str, apps: &[AppEntry]) -> bool {
    let canon = canonicalize_action_phrase(raw, apps);
    canon
        .split_whitespace()
        .next()
        .is_some_and(|w| matches!(w, "buka" | "tutup" | "keluar"))
}

pub fn is_uncertain_ai_answer(ans: &str) -> bool {
    let trimmed = ans.trim();
    if trimmed.is_empty() {
        return true;
    }
    let upper = trimmed.to_ascii_uppercase();
    if upper.contains("BELUM_PASTI") {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    [
        "tidak yakin",
        "tidak dapat memastikan",
        "belum dapat memastikan",
        "tidak memiliki akses",
        "tidak mempunyai akses",
        "tidak tahu pasti",
        "tidak dapat memverifikasi",
        "informasi terkini",
    ]
    .iter()
    .any(|p| lower.contains(p))
}

pub fn verify_ai_command(raw_ai: &str) -> Option<String> {
    let non_empty: Vec<&str> = raw_ai
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if non_empty.len() != 1 {
        return None;
    }
    let line = non_empty[0];
    let cmd = line.strip_prefix("VALID|")?.trim();
    if !(5..=140).contains(&cmd.len()) {
        return None;
    }

    for bad in [";", "&&", "||", "|", "`", "$(", ">", "<"] {
        if cmd.contains(bad) {
            return None;
        }
    }

    let lower = cmd.to_ascii_lowercase();
    if lower.contains("pkill -9") {
        return None;
    }
    for tok in lower.split_whitespace() {
        if matches!(
            tok,
            "rm" | "dd" | "mkfs" | "chmod" | "chown" | "shutdown" | "reboot" | "killall" | "labwc" | "dinit"
        ) {
            return None;
        }
    }

    let allowed_prefixes = [
        "nohup ",
        "wtype ",
        "wpctl ",
        "brightnessctl ",
        "xdg-open ",
        "grim ",
    ];
    if allowed_prefixes.iter().any(|p| cmd.starts_with(p)) {
        Some(cmd.to_string())
    } else {
        None
    }
}

pub fn classify_intent(raw_text: &str, force_ai: bool, apps: &[AppEntry]) -> Intent {
    if is_hallucination(raw_text) {
        return Intent::Rejected("Suara tidak terdengar jelas.".to_string());
    }

    let canon = canonicalize_action_phrase(raw_text, apps);
    if let Some(intent) = resolve_local_action(&canon, true, apps) {
        return intent;
    }

    if is_question_or_calc(raw_text) {
        if let Some((expr, result)) = local_calc(raw_text) {
            return Intent::SmartQuery(QueryKind::LocalCalc { expr, result });
        }
        return Intent::SmartQuery(QueryKind::AssistantQuestion(raw_text.to_string()));
    }

    if is_free_command(raw_text, apps) {
        return Intent::SmartQuery(QueryKind::AiValidatedAction(raw_text.to_string()));
    }

    if force_ai {
        return Intent::SmartQuery(QueryKind::AssistantQuestion(raw_text.to_string()));
    }

    Intent::Dictation(raw_text.to_string())
}

pub fn normalize_wake_phrase(raw: &str) -> String {
    let cleaned = clean_words(raw);
    cleaned
        .split_whitespace()
        .map(|w| match w {
            "sistim" | "sisten" | "sytem" | "system" | "sitem" | "cistem" => "sistem",
            "kompter" | "kompyuter" | "komputr" | "computer" | "komputers" | "kampiuter"
            | "kumputer" => "komputer",
            "asistan" | "asysten" | "assistant" | "asistem" => "asisten",
            "hallo" | "hello" | "allo" | "alo" | "halu" => "halo",
            "hei" | "hay" | "hi" | "hey" => "hai",
            "okay" | "ok" | "okey" => "oke",
            _ => w,
        })
        .collect::<Vec<_>>()
        .join(" ")
        .replace("sis tem", "sistem")
        .replace("kom puter", "komputer")
        .replace("ei ai", "ai")
        .replace("ey ai", "ai")
        .replace("a i", "ai")
}

pub fn is_wake_phrase(raw: &str) -> bool {
    let norm = normalize_wake_phrase(raw);
    if norm.is_empty() {
        return false;
    }
    if norm.contains("halo sistem")
        || norm.contains("hai sistem")
        || norm.contains("oke sistem")
        || norm.contains("hai komputer")
        || norm.contains("halo komputer")
        || norm.contains("oke komputer")
        || norm.contains("oke asisten")
        || norm.contains("halo asisten")
        || norm.contains("hai asisten")
        || norm.contains("halo ai")
        || norm.contains("oke ai")
        || norm.contains("hai ai")
    {
        return true;
    }

    let words: Vec<&str> = norm.split_whitespace().collect();
    // Standalone / short-utterance "komputer" (<= 3 words) avoids long-sentence false triggers
    if words.len() <= 3 {
        let kp_ref = pkey("komputer");
        if words
            .iter()
            .any(|w| *w == "komputer" || (w.len() >= 5 && sim_ratio(&pkey(w), &kp_ref) >= 0.80))
        {
            return true;
        }
    }

    // Bounded phonetic 2-word match on short chunks (<= 4 words)
    if words.len() >= 2 && words.len() <= 4 {
        let targets = [
            pkey("halo sistem"),
            pkey("hai komputer"),
            pkey("halo komputer"),
            pkey("oke asisten"),
        ];
        for win in words.windows(2) {
            let pair_k = pkey(&format!("{} {}", win[0], win[1]));
            if pair_k.len() >= 6 && targets.iter().any(|t| sim_ratio(&pair_k, t) >= 0.82) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_apps() -> Vec<AppEntry> {
        let mut v = Vec::new();
        v.push(AppEntry {
            kind: AppKind::App,
            lower_name: "google chrome".into(),
            phonetic_key: pkey("google chrome"),
            display_name: "Google Chrome".into(),
            terminal: false,
            exec_or_url: "/usr/bin/google-chrome-stable".into(),
        });
        v.push(AppEntry {
            kind: AppKind::App,
            lower_name: "zen browser".into(),
            phonetic_key: pkey("zen browser"),
            display_name: "Zen Browser".into(),
            terminal: false,
            exec_or_url: "/opt/zen-browser-bin/zen-bin".into(),
        });
        push_web_entry(&mut v, "wikipedia", "Wikipedia", "https://id.wikipedia.org");
        push_web_entry(&mut v, "whatsapp", "WhatsApp Web", "https://web.whatsapp.com");
        push_web_entry(&mut v, "youtube", "YouTube", "https://youtube.com");
        push_web_entry(&mut v, "spotify", "Spotify", "https://open.spotify.com");
        push_web_entry(&mut v, "instagram", "Instagram", "https://instagram.com");
        v
    }

    #[test]
    fn test_hallucination_and_repetition() {
        assert!(is_hallucination("Thank you."));
        assert!(is_hallucination("Terima kasih sudah menonton."));
        assert!(is_hallucination("[suara di atas]"));
        assert!(is_hallucination("a"));
        assert_eq!(
            normalize_phonetics("\"Buka terminal\", \"buka terminal\", \"buka terminal\""),
            "Buka terminal"
        );
        assert_eq!(normalize_phonetics("Bukan wassup"), "buka wassup");
        assert_eq!(normalize_phonetics("Bukan saya yang salah"), "Bukan saya yang salah");
    }

    #[test]
    fn test_explicit_intents_and_anti_false_positive() {
        let apps = sample_apps();

        // Story sentence must NEVER trigger terminal
        let norm_story = normalize_phonetics("Lalu ada terminal");
        assert_eq!(
            classify_intent(&norm_story, false, &apps),
            Intent::Dictation("Lalu ada terminal".into())
        );

        let norm_coffee = normalize_phonetics("Nanti kita ngopi di depan terminal bus ya");
        assert_eq!(
            classify_intent(&norm_coffee, false, &apps),
            Intent::Dictation("Nanti kita ngopi di depan terminal bus ya".into())
        );

        // Typo action & target resolution
        assert_eq!(
            classify_intent(&normalize_phonetics("Toto browser"), false, &apps),
            Intent::LocalAction(ActionKind::CloseBrowser)
        );
        assert_eq!(
            classify_intent(&normalize_phonetics("tutuk browser"), false, &apps),
            Intent::LocalAction(ActionKind::CloseBrowser)
        );
        assert_eq!(
            classify_intent(&normalize_phonetics("keluar terminal"), false, &apps),
            Intent::LocalAction(ActionKind::CloseTerminal)
        );
        assert_eq!(
            classify_intent(&normalize_phonetics("Blondes terminal"), false, &apps),
            Intent::LocalAction(ActionKind::OpenTerminal)
        );
        assert_eq!(
            classify_intent(&normalize_phonetics("coba buka alaman mikir badia lo ya"), false, &apps),
            Intent::LocalAction(ActionKind::OpenBrowser(Some("https://id.wikipedia.org".into())))
        );
        assert_eq!(
            classify_intent(&normalize_phonetics("Bukan wassup"), false, &apps),
            Intent::LocalAction(ActionKind::OpenBrowser(Some("https://web.whatsapp.com".into())))
        );
        assert!(matches!(
            classify_intent(&normalize_phonetics("tutup labwc"), false, &apps),
            Intent::Rejected(_)
        ));
        assert!(matches!(
            classify_intent(&normalize_phonetics("tutup pintu"), false, &apps),
            Intent::Rejected(_)
        ));
        assert_eq!(
            classify_intent(&normalize_phonetics("apa kabar kamu"), false, &apps),
            Intent::Dictation("apa kabar kamu".into())
        );
        assert_eq!(
            classify_intent(&normalize_phonetics("tanya apa ibu kota Indonesia"), false, &apps),
            Intent::SmartQuery(QueryKind::AssistantQuestion("tanya apa ibu kota Indonesia".into()))
        );

        // Search & Calc
        assert_eq!(
            classify_intent(&normalize_phonetics("cari tutorial labwc di youtube"), false, &apps),
            Intent::SmartQuery(QueryKind::WebSearch {
                engine: "YouTube",
                query: "tutorial labwc".into(),
                url: "https://www.youtube.com/results?search_query=tutorial+labwc".into(),
            })
        );
        assert_eq!(
            classify_intent(&normalize_phonetics("berapa 25 kali 4"), false, &apps),
            Intent::SmartQuery(QueryKind::LocalCalc {
                expr: "25*4".into(),
                result: "100".into(),
            })
        );
    }

    #[test]
    fn test_verify_ai_command_whitelist() {
        assert!(verify_ai_command("VALID|nohup foot; rm -rf /").is_none());
        assert!(verify_ai_command("VALID|nohup foot\nPenjelasan").is_none());
        assert!(verify_ai_command("VALID|bash -c whoami").is_none());
        assert!(verify_ai_command("VALID|nohup labwc").is_none());
        assert!(verify_ai_command("INVALID").is_none());
        assert_eq!(
            verify_ai_command("VALID|nohup zen-browser https://id.wikipedia.org &"),
            Some("nohup zen-browser https://id.wikipedia.org &".to_string())
        );
        assert_eq!(
            verify_ai_command("VALID|wtype -M alt -k F4 -m alt"),
            Some("wtype -M alt -k F4 -m alt".to_string())
        );
    }

    #[test]
    fn test_wake_phrase_normalization() {
        assert!(is_wake_phrase("Halo sistim"));
        assert!(is_wake_phrase("Halo sis tem"));
        assert!(is_wake_phrase("Alo sistem!"));
        assert!(is_wake_phrase("Hai kompter!"));
        assert!(is_wake_phrase("Komputer."));
        assert!(is_wake_phrase("Computer"));
        assert!(is_wake_phrase("Oke asistan,"));
        assert!(is_wake_phrase("Halo a i"));
        assert!(!is_wake_phrase("Oke google"));
        assert!(!is_wake_phrase("Saya lagi di terminal"));
        assert!(!is_wake_phrase("Saya mau beli komputer baru di toko"));
    }

    #[test]
    fn test_anti_substring_and_prompt_bleed_guards() {
        let mut apps = sample_apps();
        apps.push(AppEntry {
            kind: AppKind::App,
            lower_name: "weston terminal".into(),
            phonetic_key: pkey("weston terminal"),
            display_name: "Weston Terminal".into(),
            terminal: false,
            exec_or_url: "weston-terminal".into(),
        });

        assert!(match_app_or_web("app", 0.72, &apps).is_none());
        assert!(match_app_or_web("est", 0.72, &apps).is_none());
        assert!(!matches!(
            classify_intent(&normalize_phonetics("buka app"), false, &apps),
            Intent::LocalAction(_)
        ));
        assert!(!matches!(
            classify_intent(&normalize_phonetics("buka est"), false, &apps),
            Intent::LocalAction(_)
        ));
        assert_eq!(
            classify_intent(&normalize_phonetics("video lucu banget kemarin sore"), false, &apps),
            Intent::Dictation("video lucu banget kemarin sore".into())
        );
        assert!(is_hallucination(
            "Perintah dan dikte Bahasa Indonesia-Inggris: buka, tutup, cari, browser"
        ));
        assert!(is_hallucination("buka tutup cari browser"));
        assert!(is_hallucination("Buka, tutup, cari, browser, terminal, tab, youtube, wikipedia, google, whatsapp, config."));
        assert!(is_hallucination("ya ya ya"));
        assert!(is_hallucination("*music*"));
        assert!(is_hallucination("Sampai jumpa."));
    }

    #[test]
    fn test_constrained_polite_openers_and_abstention() {
        let apps = sample_apps();

        // Polite requests + phonetic distortions ("bisakah kamu membuka whatsapp")
        assert_eq!(
            classify_intent(&normalize_phonetics("bisakah kamu membuka whatsapp"), false, &apps),
            Intent::LocalAction(ActionKind::OpenBrowser(Some("https://web.whatsapp.com".into())))
        );
        assert_eq!(
            classify_intent(&normalize_phonetics("bisaka kamu memuka wasap"), false, &apps),
            Intent::LocalAction(ActionKind::OpenBrowser(Some("https://web.whatsapp.com".into())))
        );
        assert_eq!(
            classify_intent(&normalize_phonetics("bisa tolong tutup tab"), false, &apps),
            Intent::LocalAction(ActionKind::Shortcut {
                label: "Tutup Tab".into(),
                cmd: "wtype -M ctrl -k w -m ctrl".into(),
            })
        );

        // Polite conversation must remain pure Dictation
        assert_eq!(
            classify_intent(&normalize_phonetics("bisakah kamu makan siang nanti"), false, &apps),
            Intent::Dictation("bisakah kamu makan siang nanti".into())
        );

        // Generic/ambiguous targets must not match POSIX /usr/bin tools or guess apps
        assert!(matches!(
            classify_intent(&normalize_phonetics("buka app"), false, &apps),
            Intent::Rejected(_)
        ));
        assert!(!matches!(
            classify_intent(&normalize_phonetics("buka test"), false, &apps),
            Intent::LocalAction(_)
        ));

        // Selective abstention checks
        assert!(is_uncertain_ai_answer("BELUM_PASTI"));
        assert!(is_uncertain_ai_answer("Maaf, saya tidak dapat memastikan angka tersebut."));
        assert!(!is_uncertain_ai_answer("Ibu kota Indonesia adalah Jakarta."));
    }

    #[test]
    fn test_apps_cache_roundtrip_sanitized() {
        let entries = vec![
            AppEntry {
                kind: AppKind::App,
                lower_name: "pcmanfm".into(),
                phonetic_key: pkey("pcmanfm"),
                display_name: "PCMan\tFile\nManager".into(),
                terminal: false,
                exec_or_url: "pcmanfm".into(),
            },
            AppEntry {
                kind: AppKind::App,
                lower_name: "pcmanfm".into(),
                phonetic_key: pkey("pcmanfm"),
                display_name: "Duplicate PCManFM".into(),
                terminal: false,
                exec_or_url: "pcmanfm".into(),
            },
        ];
        let raw = serialize_apps_cache(&entries);
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].split('\t').count(), 6);
        let parsed = deserialize_apps_cache(&raw);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].display_name, "PCMan File Manager");
    }

    #[test]
    fn test_pkey_and_lcs_len_zero_alloc_equivalence() {
        for sample in [
            "whatsapp",
            "wikipedia",
            "youtube",
            "caffeine",
            "psychology",
            "pcmanfm",
            "accent",
            "cyber",
            "cheese",
            "vacuum",
            "mikir badia",
        ] {
            let ref_pk = {
                let spaced = clean_words(sample);
                let mut joined = String::new();
                for w in spaced.split_whitespace() {
                    let trimmed = if w.len() > 1 && w.ends_with('e') { &w[..w.len() - 1] } else { w };
                    joined.push_str(trimmed);
                }
                let tmp = joined
                    .replace("ph", "f")
                    .replace('v', "f")
                    .replace("wh", "w")
                    .replace("oo", "u")
                    .replace("ou", "u")
                    .replace("ee", "i")
                    .replace("ea", "i")
                    .replace("ai", "i")
                    .replace("ay", "i")
                    .replace("ey", "i")
                    .replace('y', "i")
                    .replace("ck", "k")
                    .replace('q', "k")
                    .replace("ce", "se")
                    .replace("ci", "si")
                    .replace('c', "k")
                    .replace('z', "s")
                    .replace('b', "p")
                    .replace('d', "t")
                    .replace('g', "k");
                let mut dedup = String::new();
                let mut prev = None;
                for ch in tmp.chars() {
                    if prev != Some(ch) {
                        dedup.push(ch);
                        prev = Some(ch);
                    }
                }
                dedup
            };
            assert_eq!(pkey(sample), ref_pk, "mismatch for {sample}");
        }
        assert_eq!(lcs_len("wikipetia", "wikipedia"), 8);
    }
}
