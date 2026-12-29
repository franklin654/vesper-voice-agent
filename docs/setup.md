# Vesper — Machine Setup Guide

Setup instructions for running Vesper (`vesperd` + `llama-server`) on **Kubuntu 26.04 (KDE Plasma / Wayland)**, **Ubuntu 24.04+ (GNOME / Wayland)**, and **Garuda / Arch Linux**.

Confirm your Wayland desktop session first:

```bash
echo "$XDG_SESSION_TYPE" "$XDG_CURRENT_DESKTOP"
# Expected on KDE:   wayland KDE
# Expected on GNOME: wayland ubuntu:GNOME  (or wayland GNOME)
```

---

## 1. System Packages

### Kubuntu / Ubuntu 26.04 (KDE Plasma)

```bash
# Core Phase 1 & dev tools
sudo apt update
sudo apt install -y git ffmpeg sox stress-ng pipewire-audio xdg-desktop-portal-kde

# Phase 2 computer-control tools (verify names as needed)
sudo apt install -y wireplumber playerctl wl-clipboard libnotify-bin plocate fd-find brightnessctl network-manager bluez kde-spectacle
```

### Ubuntu 24.04+ / 26.04 (GNOME)

```bash
# Core Phase 1 & dev tools
sudo apt update
sudo apt install -y git ffmpeg sox stress-ng pipewire-audio xdg-desktop-portal-gnome

# Phase 2 computer-control tools
sudo apt install -y wireplumber playerctl wl-clipboard libnotify-bin plocate fd-find brightnessctl network-manager bluez gnome-screenshot
```

> **GNOME Wayland notes:**
> - **Screenshots:** On GNOME 42+ Wayland, `org.gnome.Shell.Screenshot` returns `AccessDenied` for unprivileged D-Bus clients and `gnome-screenshot` is not pre-installed on Ubuntu 24.04+. Install `gnome-screenshot` (above) or grant the one-time XDG Screenshot portal consent when Vesper falls back to `org.freedesktop.portal.Screenshot`.
> - **Window management:** Stock GNOME Wayland disables `org.gnome.Shell.Eval`. Install and enable the [**Window Calls**](https://extensions.gnome.org/extension/4724/window-calls/) GNOME Shell extension (`window-calls@domandoman.xyz`, exposing `org.gnome.Shell.Extensions.Windows`) for Wayland window listing, focusing, closing, tiling, and workspace moves without unsafe mode.

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) if not already in `PATH`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Garuda / Arch Linux

```bash
sudo pacman -S --needed git ffmpeg sox stress-ng wireplumber playerctl wl-clipboard libnotify plocate fd brightnessctl networkmanager bluez-utils spectacle xdg-desktop-portal-kde uv
```

---

## 2. Python Environment & Pre-Commit Hook

```bash
uv sync
uv run pre-commit install   # enables gitleaks secret scanning on commits
```

---

## 3. Local Assets (Not in Git)

Copy the gitignored wake-word model from your training/dev machine into the repo before running `vesperctl setup` (or place it directly at `~/.local/share/vesper/hey_vesper.onnx`):

```bash
mkdir -p models/wakeword
# Copy hey_vesper.onnx -> models/wakeword/hey_vesper.onnx
```

> Without `hey_vesper.onnx`, `vesperd` still starts cleanly with wake-word detection disabled (push-to-talk and typed turns continue to work).

Audio fixtures (`fixtures/audio/` and `fixtures/wake/`) are also gitignored. Wake fixtures are only needed for `tests/test_wake_fixtures.py` or `scripts/stride_check.py`; command audio fixtures (`fixtures/audio/`) will be reused in Phase 2 to benchmark the local recognizer/VAD and pass Gate G2.

---

## 4. Bootstrap Services (`vesperctl setup`)

`vesperctl setup` installs `llama-server` to `~/.local/share/vesper/bin/llama-server`, copies `models/wakeword/hey_vesper.onnx` (if present), generates `~/.local/share/vesper/cue.wav`, renders this repository's path into `~/.config/systemd/user/vesperd.service`, installs `llama-server.service`, and runs `systemctl --user daemon-reload`.

```bash
# Option A: download pinned llama.cpp release (vulkan or cpu) with SHA256 verification
uv run vesperctl setup --backend vulkan

# Option B: symlink an existing local llama-server build (e.g. CUDA build)
uv run vesperctl setup --from-local /path/to/llama-server
```

> **Laptop GPU VRAM note:** `deploy/systemd/llama-server.service` defaults to `-c 131072 -ngl 99 -fa on -ctk q8_0 -ctv q8_0` (tuned on a 16 GB RTX 4070 Ti Super). On an 8 GB mobile GPU (e.g., RTX 3070 Mobile), verify `llama-server` starts cleanly without VRAM spillover; if needed, reduce `-c` (e.g., `-c 16384` or `-c 32768`) in `~/.config/systemd/user/llama-server.service` and run `systemctl --user daemon-reload`.

---

## 5. Secrets (System Keyring)

Store your Sarvam API key in the system keyring (KWallet on KDE Plasma, `gnome-keyring` / Seahorse on GNOME) under service `"vesper"`:

```bash
uv run vesperctl secret set sarvam
uv run vesperctl secret check sarvam
# To remove later: uv run vesperctl secret delete sarvam
```

(`src/vesper/secrets.py` checks `<NAME>_API_KEY` env vars first, then keyring service `"vesper"`.)

Optional: copy `config.toml.example` to `~/.config/vesper/config.toml` if you want to customize timeouts, wake thresholds, or model settings.

---

## 6. KDE Plasma KWin Window Rule (Popup Overlay — ADR 0002)

For `spikes/popup.py` (Option B: frameless PySide6 overlay + `QSystemTrayIcon`), add a one-time KWin Window Rule in **System Settings → Window Management → Window Rules → Add New**:

1. **Window title:** `Exact Match` → `Vesper Popup`
2. **Keep above other windows:** `Force` → `Yes`
3. **Accept focus:** `Force` → `No`
4. **Position:** `Force` → top-center coordinates for your display (e.g., `x, 24`)

---

## 7. Start & Verify

```bash
# Run unit tests + deterministic HITL mechanics evals and lint
make test
make lint

# Start llama-server + vesperd
uv run vesperctl start
uv run vesperctl status

# Attach a client
uv run vesper-tui
# or: uv run vesperctl tail
# or: uv run python spikes/popup.py
```

### Laptop Verification Checklist (Carried from Phase 1)

1. Confirm `llama-server.service` fits GPU VRAM and responds at `http://127.0.0.1:8080/v1/models`.
2. Run `make eval-agent` against live `llama-server`.
3. Check `wake stats` (`avg_ms`, `stride`, `skipped`) via `uv run vesperctl logs` and recalibrate `wakeword.slow_ms` / `wakeword.fast_ms` if needed.
4. Record a laptop latency baseline (≥ 20 voice turns) with `uv run python scripts/latency_baseline.py`.
