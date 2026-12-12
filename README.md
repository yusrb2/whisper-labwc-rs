# whisper-labwc-rs (`voice-core` & `voice-wake`)

Low-latency, thermal-aware, pure-`std` Rust Push-to-Talk dictation, local action router, and hands-free wake-word daemon for **Artix Linux (`dinit`) + `labwc` + PipeWire + local `whisper-server`**.

## Key Architecture & Guarantees

- **Zero External Crate Overhead:** Pure Rust `std` (`opt-level = "z"`, `lto = true`, `codegen-units = 1`, `panic = "abort"`, `strip = true`), tiny native binaries (`voice-core`, `voice-wake`) with zero-allocation high-pass/ring-buffer processing and `/proc`/`sysfs` lookups.
- **Thermal & Memory Safety:**
  - Runs `whisper-server` on-demand at `nice -n 15` with `-t 1` default (`WHISPER_THREADS=2` opt-in).
  - Adaptive `/sys/class/thermal` (`>= 88°C` pause, `< 82°C` resume via `VOICE_MAX_TEMP_C`) and `/proc/meminfo` (`<= 350 MiB` pause) guards in `voice-wake` + OOM-safe fallback guard in `voice-core`.
  - Clean `/dev/shm` buffer/lock lifecycle and zero orphan `pw-record` processes.
- **Deterministic ASR & Anti-Hallucination:**
  - Locks `temperature = "0.0"`, `temperature_inc = "0.0"`, `max_context = 0`, `no_language_probabilities = "true"`, plus `verbose_json` segment confidence filtering and transient HTTP retry.
  - Explicit routing enum:
    - `Intent::Dictation`: types cleaned transcript verbatim via `wtype -d 0` + `wl-copy` with zero LLM rewriting.
    - `Intent::LocalAction`: closed-set actions, `.desktop` / web fuzzy phonetic matching (with polite-opener stripping such as `"bisakah kamu membuka whatsapp"`), `PROTECTED_PROCS`, and strict allowlist.
    - `Intent::SmartQuery`: deterministic local calculator, grounded web searches (browser + HUD notification), strict `BELUM_PASTI` abstention for factual queries, and strict shell allowlist (`verify_ai_command`).
    - `Intent::Rejected`: blocks whisper hallucinations, ambiguous generic targets, and protected system processes.

## One-Line Interactive Install

```bash
curl -fsSL https://raw.githubusercontent.com/yusrb2/whisper-labwc-rs/main/install.sh | bash
```

Supports **Bahasa Indonesia** and **English**, prompts for source directory (default `~/projects/whisper-labwc-rs`), `whisper-server` thread profile (`-t 1` cool default or `-t 2`), optional `cargo test`, automatic backup to `~/.local/bin/_backup_rust_<timestamp>/`, release build & install to `~/.local/bin/`, and optional `whisper-server` startup.

## Manual Build & Install

```bash
git clone https://github.com/yusrb2/whisper-labwc-rs.git ~/projects/whisper-labwc-rs
cd ~/projects/whisper-labwc-rs
cargo test
cargo build --release
cp target/release/voice-core target/release/voice-wake ~/.local/bin/
```

## Usage & Controls

- **On-demand STT Server (`nice -n 15`):**
  ```bash
  voice-core --server start     # default -t 1 (coolest)
  WHISPER_THREADS=2 voice-core --server start
  voice-core --server toggle
  voice-core --server status
  voice-core --server stop
  ```
- **Push-to-Talk & Wake Word:**
  - `voice-core` (`Super+g`): toggle Push-to-Talk recording/execution
  - `voice-core --ai` (`Super+Shift+g`): force smart assistant mode (`BELUM_PASTI` if uncertain)
  - `voice-wake toggle` (`Super+Alt+g`): toggle hands-free wake word (`halo sistem`, `komputer`, `oke asisten`, `halo ai`)
  - Dry-run checks: `voice-core --dry-run --test-phrase "bisakah kamu membuka whatsapp"` or `--dry-run --process-file <wav>`

Example `~/.config/labwc/rc.xml` keybinds:
```xml
<keybind key="W-g"><action name="Execute"><command>~/.local/bin/voice-core</command></action></keybind>
<keybind key="W-S-g"><action name="Execute"><command>~/.local/bin/voice-core --ai</command></action></keybind>
<keybind key="W-A-g"><action name="Execute"><command>~/.local/bin/voice-wake toggle</command></action></keybind>
```

## Thermal & RAM Monitoring

```bash
sensors | grep -E "Package id 0|Core |cpu_fan"
free -h
ps -eo pid,ni,pcpu,rss,comm | grep -E "whisper-server|voice-wake|pw-record"
tail -f /dev/shm/voice-wake.log
```
