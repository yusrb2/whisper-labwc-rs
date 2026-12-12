#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/yusrb2/whisper-labwc-rs.git"
DEFAULT_DIR="$HOME/projects/whisper-labwc-rs"
BIN_DIR="$HOME/.local/bin"

prompt_read() {
    local prompt_text="$1"
    local default_val="$2"
    local reply=""
    if [ -r /dev/tty ]; then
        printf "%s" "$prompt_text" > /dev/tty
        IFS= read -r reply < /dev/tty || true
    elif [ -t 0 ]; then
        printf "%s" "$prompt_text"
        IFS= read -r reply || true
    fi
    if [ -z "$reply" ]; then
        printf "%s" "$default_val"
    else
        printf "%s" "$reply"
    fi
}

echo "=================================================="
echo "  whisper-labwc-rs Interactive Installer"
echo "=================================================="
echo "  1) Bahasa Indonesia"
echo "  2) English"
LANG_CHOICE="$(prompt_read 'Pilih bahasa / Choose language [1/2, default=1]: ' '1')"

if [ "$LANG_CHOICE" = "2" ]; then
    MSG_NEED_CARGO="Error: cargo/rustc not found. Install Rust toolchain first (rustup or pacman -S rust)."
    MSG_DIR_PROMPT="Repository directory [default=$DEFAULT_DIR]: "
    MSG_USE_LOCAL="Detected existing voice-rs Cargo.toml in current directory ($PWD). Use this folder? [Y/n]: "
    MSG_CLONE="Cloning repository from $REPO_URL..."
    MSG_UPDATE="Updating existing repository in"
    MSG_THREADS_PROMPT="whisper-server thread profile (1 = -t 1 coolest/quiet, 2 = -t 2 faster) [1/2, default=1]: "
    MSG_TEST_PROMPT="Run cargo test before building? [Y/n]: "
    MSG_TEST_RUN="Running cargo test..."
    MSG_BACKUP="Backing up existing binaries to"
    MSG_BUILD="Building release binaries (opt-level=z, lto=true)..."
    MSG_INSTALL="Installing voice-core and voice-wake to $BIN_DIR..."
    MSG_START_PROMPT="Start whisper-server now in low-heat mode (nice -n 15)? [y/N]: "
    MSG_DONE="Installation complete! Make sure ~/.local/bin is in PATH and model exists at ~/.local/share/whisper/ggml-small-q5_1.bin."
else
    MSG_NEED_CARGO="Galat: cargo/rustc tidak ditemukan. Pasang Rust terlebih dahulu (rustup atau pacman -S rust)."
    MSG_DIR_PROMPT="Direktori repositori sumber [default=$DEFAULT_DIR]: "
    MSG_USE_LOCAL="Terdeteksi Cargo.toml voice-rs di direktori saat ini ($PWD). Gunakan folder ini? [Y/n]: "
    MSG_CLONE="Mengkloning repositori dari $REPO_URL..."
    MSG_UPDATE="Memperbarui repositori yang sudah ada di"
    MSG_THREADS_PROMPT="Profil thread whisper-server (1 = -t 1 paling adem, 2 = -t 2 lebih cepat) [1/2, default=1]: "
    MSG_TEST_PROMPT="Jalankan cargo test sebelum build? [Y/n]: "
    MSG_TEST_RUN="Menjalankan cargo test..."
    MSG_BACKUP="Mem-backup biner lama ke"
    MSG_BUILD="Membangun biner rilis (opt-level=z, lto=true)..."
    MSG_INSTALL="Memasang voice-core dan voice-wake ke $BIN_DIR..."
    MSG_START_PROMPT="Nyalakan whisper-server sekarang dalam mode hemat panas (nice -n 15)? [y/N]: "
    MSG_DONE="Instalasi selesai! Pastikan ~/.local/bin ada di PATH dan model tersedia di ~/.local/share/whisper/ggml-small-q5_1.bin."
fi

if ! command -v cargo >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then
    echo "$MSG_NEED_CARGO" >&2
    exit 1
fi

TARGET_DIR=""
if [ -f "$PWD/Cargo.toml" ] && grep -q 'name = "voice-rs"' "$PWD/Cargo.toml"; then
    USE_LOCAL="$(prompt_read "$MSG_USE_LOCAL" "y")"
    case "$USE_LOCAL" in
        [Yy]*|"") TARGET_DIR="$PWD" ;;
    esac
fi

if [ -z "$TARGET_DIR" ]; then
    RAW_DIR="$(prompt_read "$MSG_DIR_PROMPT" "$DEFAULT_DIR")"
    TARGET_DIR="${RAW_DIR/#\~/$HOME}"
    if [ -d "$TARGET_DIR/.git" ]; then
        echo "$MSG_UPDATE $TARGET_DIR..."
        git -C "$TARGET_DIR" pull --ff-only || true
    elif [ ! -f "$TARGET_DIR/Cargo.toml" ]; then
        echo "$MSG_CLONE"
        mkdir -p "$(dirname "$TARGET_DIR")"
        git clone "$REPO_URL" "$TARGET_DIR"
    fi
fi

THREAD_PROFILE="$(prompt_read "$MSG_THREADS_PROMPT" "1")"
if [ "$THREAD_PROFILE" != "2" ]; then
    THREAD_PROFILE="1"
fi

RUN_TESTS="$(prompt_read "$MSG_TEST_PROMPT" "y")"

cd "$TARGET_DIR"
case "$RUN_TESTS" in
    [Nn]*) ;;
    *)
        echo "$MSG_TEST_RUN"
        cargo test
        ;;
esac

echo "$MSG_BUILD"
cargo build --release

mkdir -p "$BIN_DIR"
if [ -x "$BIN_DIR/voice-wake" ]; then
    "$BIN_DIR/voice-wake" stop >/dev/null 2>&1 || true
fi

if [ -f "$BIN_DIR/voice-core" ] || [ -f "$BIN_DIR/voice-wake" ]; then
    TS="$(date +%Y%m%d_%H%M%S)"
    BACKUP_DIR="$BIN_DIR/_backup_rust_${TS}"
    mkdir -p "$BACKUP_DIR"
    echo "$MSG_BACKUP $BACKUP_DIR/"
    [ -f "$BIN_DIR/voice-core" ] && cp -a "$BIN_DIR/voice-core" "$BACKUP_DIR/"
    [ -f "$BIN_DIR/voice-wake" ] && cp -a "$BIN_DIR/voice-wake" "$BACKUP_DIR/"
fi

echo "$MSG_INSTALL"
rm -f "$BIN_DIR/voice-core" "$BIN_DIR/voice-wake"
cp target/release/voice-core target/release/voice-wake "$BIN_DIR/"
chmod +x "$BIN_DIR/voice-core" "$BIN_DIR/voice-wake"

START_SRV="$(prompt_read "$MSG_START_PROMPT" "n")"
case "$START_SRV" in
    [Yy]*)
        WHISPER_THREADS="$THREAD_PROFILE" "$BIN_DIR/voice-core" --server start
        sleep 1
        "$BIN_DIR/voice-core" --server status || true
        ;;
esac

echo ""
echo "$MSG_DONE"
ls -lh "$BIN_DIR/voice-core" "$BIN_DIR/voice-wake"
