"""TOML configuration schema and loader for Vesper.

Layer:
    Core / Configuration. Loaded once at daemon or CLI start-up from
    `~/.config/vesper/config.toml` and passed into subsystems as a validated
    `Config` model.

Boundaries:
    - Pure Pydantic configuration models and synchronous TOML file loading;
      must not open network sockets, SQLite databases, or hardware devices.
    - Never stores secrets (API keys live in environment variables or the
      system keyring via `vesper.secrets`).

Feature flags:
    - Defines `[features]` (`Features`), gating Phase 2+ capabilities:
      `router`, `semantic_router`, `system_handlers`, `windows`, `files`,
      `scheduler`, `local_stt`, `command_session` (default `True`), and
      `conversation`, `input_injection`, `speaker_verify` (default `False`).

Concurrency:
    - Loaded synchronously during start-up before the daemon's `asyncio` tasks
      begin; treated as read-only thereafter.

Invariants:
    - `load_config()` expands `~` on every `Path` attribute in `Config`,
      `Wakeword`, `Api`, and `SpeakerConfig`.
    - Missing `~/.config/vesper/config.toml` falls back cleanly to model
      defaults.

Failure modes:
    - Invalid TOML raises `tomllib.TOMLDecodeError`; invalid field types or
      values raise `pydantic.ValidationError` at start-up (fail-fast).

Side effects:
    - `load_config()` reads `~/.config/vesper/config.toml` (or the caller's
      explicit `path`) from disk.

References:
    - Design v2.0.6 (Configuration), Phase 2 Guide v2.0.6 (§1, §9, §10, §12),
      ADR 0001, ADR 0005, ADR 0006.
"""

import tomllib
from pathlib import Path

from pydantic import BaseModel, Field


class Timeouts(BaseModel):
    """Turn and listening timeout budgets, all in seconds."""

    no_speech_s: float = 8.0  # nobody speaks after the cue
    follow_up_s: float = 15.0  # waiting for a reply to ask_user
    hard_cap_s: float = 30.0  # longest single utterance
    turn_s: float = 90.0  # whole turn, agent included


class Wakeword(BaseModel):
    """Wake-word detection thresholds, adaptive-stride bounds, and clip logging.

    `slow_ms` and `fast_ms` are in milliseconds; `debounce_s` and
    `near_miss_interval_s` are in seconds.
    """

    model: Path = Path("~/.local/share/vesper/hey_vesper.onnx")
    threshold: float = 0.5
    debounce_s: float = 2.0
    slow_ms: float = 65.0
    fast_ms: float = 50.0
    save_clips: bool = True
    log_dir: Path = Path("~/.local/state/vesper/wake")
    cue_wav: Path = Path("~/.local/share/vesper/cue.wav")
    tick_wav: Path = Path("~/.local/share/vesper/tick.wav")
    near_miss_threshold: float = 0.3
    near_miss_interval_s: float = 10.0
    max_clips: int = 300


class Llm(BaseModel):
    """Local OpenAI-compatible LLM server settings (`[llm]`).

    `request_timeout_s` is in seconds; defaults target local `llama-server`
    on `127.0.0.1:8080` (ADR 0001).
    """

    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "qwen3.5-9b"  # the name llama-server reports; verify with /v1/models
    temperature: float = 0.2
    request_timeout_s: float = 60.0


class Api(BaseModel):
    """Local loopback HTTP/WebSocket API settings (`[api]`)."""

    host: str = "127.0.0.1"
    port: int = 8765
    token_file: Path = Path("~/.local/state/vesper/token")
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8765"]
    )


class Features(BaseModel):
    """All Phase 2+ capabilities sit behind a flag that stays off until its step passes."""

    router: bool = True
    semantic_router: bool = True
    system_handlers: bool = True
    windows: bool = True
    files: bool = True
    scheduler: bool = True
    local_stt: bool = True
    command_session: bool = True
    conversation: bool = False  # behind a flag even after G2
    input_injection: bool = False  # spike only
    speaker_verify: bool = False  # spike only


class FilesConfig(BaseModel):
    """Filesystem safety roots, deny lists, media dirs, and fuzzy-pick thresholds.

    `working_set_ttl_s` is in seconds; `pick_hi`, `pick_margin`, and
    `pick_floor` are `rapidfuzz` scores in `[0, 100]`.
    """

    allowed_roots: list[str] = Field(
        default_factory=lambda: [
            "~/Documents",
            "~/Downloads",
            "~/Pictures",
            "~/Music",
            "~/Videos",
            "~/Desktop",
        ]
    )
    deny_paths: list[str] = Field(
        default_factory=lambda: [
            "~/.ssh",
            "~/.gnupg",
            "~/.local/share/keyrings",
            "~/.mozilla",
            "~/.config/google-chrome",
            "~/.config/vesper",
            "~/.local/share/vesper",
            "~/.local/state/vesper",
        ]
    )
    deny_names: list[str] = Field(
        default_factory=lambda: [
            ".env",
            "id_rsa*",
            "id_ed25519*",
            "*.pem",
            "*.key",
            "*.kdbx",
        ]
    )
    music_dirs: list[str] = Field(default_factory=lambda: ["~/Music"])
    video_dirs: list[str] = Field(default_factory=lambda: ["~/Videos"])
    working_set_ttl_s: float = 120.0
    bookmarks_enabled: bool = False
    pick_hi: float = 90.0
    pick_margin: float = 10.0
    pick_floor: float = 60.0


class AliasesConfig(BaseModel):
    """User-defined spoken aliases for applications and websites (`[aliases]`)."""

    apps: dict[str, str] = Field(default_factory=dict)
    sites: dict[str, str] = Field(default_factory=dict)


class RouterConfig(BaseModel):
    """Tier-2 semantic router thresholds and embedding model path (`[router]`).

    `accept` and `ask` are cosine-similarity thresholds calibrated on
    `Xenova/bge-small-en-v1.5` (ADR 0006).
    """

    accept: float = 0.89  # semantic: run the intent (calibrated on bge-small-en-v1.5)
    ask: float = 0.79  # semantic: numbered "did you mean"; below this, fall through
    embed_model: str = "models/embed/bge-small-en-v1.5"


class SessionConfig(BaseModel):
    """Idle, safety-cap, and context-rollover settings for conversation and command sessions."""

    idle_s: float = 600.0
    command_idle_s: float = 20.0
    command_max_s: float = 600.0  # 10-minute safety cap for command session
    conversation_idle_s: float = 8.0  # follow-up window when features.conversation=true
    max_session_tokens: int = 50_000  # approximate rollover ceiling (~70% of -c)


class PromptsConfig(BaseModel):
    """Interactive confirmation and candidate-selection timeouts, in seconds."""

    confirm_s: float = 15.0
    select_s: float = 15.0


class SchedulerConfig(BaseModel):
    """Reminder delivery grace period and unacknowledged repeat policy (`[scheduler]`).

    `grace_s` and `repeat_s` are in seconds.
    """

    grace_s: float = 3600.0  # fire a missed notify job this late, then mark it missed
    repeat_s: float = 120.0  # repeat an unacknowledged reminder
    repeat_max: int = 5


class DesktopConfig(BaseModel):
    """Desktop-environment backend override and web search URL template (`[desktop]`)."""

    override: str = ""  # e.g. "kde"; empty means detect from XDG_CURRENT_DESKTOP
    search_url: str = "https://duckduckgo.com/?q={q}"


class VolumeConfig(BaseModel):
    """Audio volume safety ceiling (`[volume]`), in percent (`0`–`100`)."""

    max_percent: int = 100


class SttConfig(BaseModel):
    """Local VAD, closed-grammar Vosk, and offline Whisper STT settings (`[stt]`).

    `hangover_ms` is in milliseconds; `confidence_floor` is in `[0.0, 1.0]`;
    `replay_pace_factor` of `0.0` sends buffered audio in a burst.
    """

    vad: str = "silero"  # silero | webrtc
    hangover_ms: float = 300.0
    silero_model: str = "models/vad/silero_vad.onnx"
    vosk_model: str = "models/vosk-model-small-en-us-0.15"
    whisper_model: str = "base"
    whisper_dir: str = "models/whisper"
    confidence_floor: float = 0.7
    max_phrases: int = 800
    replay_pace_factor: float = 0.0  # 0 = burst; >0 = Nx real time


class SpeakerConfig(BaseModel):
    """Local speaker-verification model, voiceprint path, and thresholds (`[speaker]`).

    `min_audio_s` is in seconds; `threshold` is cosine similarity (ADR 0005).
    """

    model: str = "models/speaker/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
    voiceprint_path: Path = Path("~/.local/state/vesper/voiceprint.npz")
    threshold: float = 0.45  # calibrated on real-voice EER eval (ADR 0005)
    min_audio_s: float = 1.0


class Config(BaseModel):
    """Root Vesper configuration aggregating all TOML sections."""

    timeouts: Timeouts = Field(default_factory=Timeouts)
    wakeword: Wakeword = Field(default_factory=Wakeword)
    llm: Llm = Field(default_factory=Llm)
    api: Api = Field(default_factory=Api)
    features: Features = Field(default_factory=Features)
    files: FilesConfig = Field(default_factory=FilesConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    prompts: PromptsConfig = Field(default_factory=PromptsConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    desktop: DesktopConfig = Field(default_factory=DesktopConfig)
    volume: VolumeConfig = Field(default_factory=VolumeConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    speaker: SpeakerConfig = Field(default_factory=SpeakerConfig)
    aliases: AliasesConfig = Field(default_factory=AliasesConfig)
    device_index: int = -1
    state_dir: Path = Path("~/.local/state/vesper")
    data_dir: Path = Path("~/.local/share/vesper")


def load_config(path: Path | None = None) -> Config:
    """Load and validate Vesper's TOML configuration file.

    Args:
        path: Optional explicit TOML path; defaults to
            `~/.config/vesper/config.toml`. When the file does not exist,
            returns default `Config()`.

    Returns:
        Validated `Config` with `~` expanded on `Path` fields in `Config`,
        `Wakeword`, `Api`, and `SpeakerConfig`.

    Raises:
        tomllib.TOMLDecodeError: If the TOML file is malformed.
        pydantic.ValidationError: If any field fails schema validation.
    """
    path = path or Path("~/.config/vesper/config.toml").expanduser()
    raw = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    cfg = Config(**raw)
    for section in (cfg, cfg.wakeword, cfg.api, cfg.speaker):
        for name, value in section:
            if isinstance(value, Path):
                setattr(section, name, value.expanduser())
    return cfg
