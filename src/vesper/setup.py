"""Machine provisioning helpers for `llama-server`, audio assets, and systemd units.

Layer:
    Core / Setup. Invoked by `vesperctl setup` during workstation or laptop
    onboarding to install a pinned `llama-server` binary, copy the wake-word
    model and cue WAV, and install user systemd units.

Boundaries:
    - CLI provisioning only; never imported by the running daemon's hot path.
    - Downloads only SHA-256-verified release archives pinned in `LLAMA_ASSETS`.

Feature flags:
    - None.

Concurrency:
    - Synchronous CLI workflow (blocking HTTP streaming, tar extraction, and
      `systemctl --user daemon-reload`).

Invariants:
    - Every downloaded `llama.cpp` archive is SHA-256 verified before any file
      is extracted into `bin_dir`.
    - Only `llama-server` and its sibling `.so` libraries are extracted.

Failure modes:
    - Raises `ValueError` on unsupported backend or SHA-256 mismatch,
      `FileNotFoundError` on missing binaries/unit templates, `httpx.HTTPError`
      on download failure, and `RuntimeError` if `systemctl` exits non-zero.

Side effects:
    - Network HTTPS download from GitHub releases (unless `from_local` is
      given), filesystem writes under `~/.local/share/vesper` and
      `~/.config/systemd/user`, and `systemctl --user daemon-reload`.

References:
    - `docs/setup.md`, ADR 0001.
"""

import hashlib
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import httpx

from .audio.cue import generate_cue_wav
from .config import Config, load_config

LLAMA_CPP_TAG = "b12864"
LLAMA_RELEASE_BASE = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}"
)
# Pinned upstream Linux x64 release archives and SHA256 digests from ggml-org/llama.cpp.
LLAMA_ASSETS: dict[str, tuple[str, str]] = {
    "vulkan": (
        f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-vulkan-x64.tar.gz",
        "6a683ced94f085a81f85fbf323addf0a8bedef02fab8b965ed72db91a4a2e944",
    ),
    "cpu": (
        f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-x64.tar.gz",
        "adc3beb07284b42ebbaa836c3e894801d21e47a7a7e9497b34fc51f07fe1db03",
    ),
}

DEFAULT_DATA_DIR = Path("~/.local/share/vesper")
DEFAULT_SYSTEMD_DIR = Path("~/.config/systemd/user")
SYSTEMD_UNITS = ("llama-server.service", "vesperd.service")
REPO_PLACEHOLDER = "%h/Projects/jarvis"


def repo_root() -> Path:
    """Return the repository root directory containing `src/vesper`."""
    return Path(__file__).resolve().parents[2]


def verify_sha256(path: Path, expected_hex: str) -> None:
    """Verify that `path`'s SHA-256 digest matches `expected_hex`.

    Raises:
        ValueError: If the computed digest does not match `expected_hex`.
    """
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual.lower() != expected_hex.lower():
        raise ValueError(
            f"SHA256 mismatch for {path.name}: expected {expected_hex}, got {actual}"
        )


def _is_runtime_artifact(name: str) -> bool:
    return name == "llama-server" or name.endswith(".so") or ".so." in name


def extract_llama_archive(archive_path: Path, bin_dir: Path) -> Path:
    """Extract llama-server and its sibling .so shared libraries into bin_dir."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    server_path: Path | None = None
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            base = Path(member.name).name
            if not base or not _is_runtime_artifact(base):
                continue
            dest = bin_dir / base
            if dest.exists() or dest.is_symlink():
                dest.unlink()
            if member.issym():
                link_target = Path(member.linkname).name
                if link_target and _is_runtime_artifact(link_target):
                    dest.symlink_to(link_target)
            elif member.isfile():
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
                dest.chmod(0o755 if base == "llama-server" else 0o644)
                if base == "llama-server":
                    server_path = dest
    if server_path is None:
        raise FileNotFoundError(f"llama-server binary not found in {archive_path.name}")
    return server_path


def download_llama(
    backend: str,
    bin_dir: Path,
    *,
    force: bool = False,
    client: httpx.Client | None = None,
) -> Path:
    """Download, verify, and extract a pinned `llama-server` release archive.

    Args:
        backend: Asset key in `LLAMA_ASSETS` (`"vulkan"` or `"cpu"`).
        bin_dir: Destination directory for `llama-server` and shared libs.
        force: Replace an existing binary if `True`.
        client: Optional `httpx.Client` for testing.

    Returns:
        Path to the installed `llama-server` executable.

    Raises:
        ValueError: If `backend` is unsupported or SHA-256 verification fails.
        httpx.HTTPStatusError: If the download request fails.
    """
    if backend not in LLAMA_ASSETS:
        raise ValueError(
            f"Unsupported backend {backend!r}; choose from {sorted(LLAMA_ASSETS)}"
        )
    target = bin_dir / "llama-server"
    if (target.exists() or target.is_symlink()) and not force:
        print(f"llama-server already present at {target} (use --force to replace)")
        return target

    filename, expected_sha256 = LLAMA_ASSETS[backend]
    url = f"{LLAMA_RELEASE_BASE}/{filename}"
    print(f"Downloading {filename} ({backend}) from {LLAMA_CPP_TAG}...")

    owns_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=120.0)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / filename
            with http.stream("GET", url) as resp:
                resp.raise_for_status()
                with archive.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        f.write(chunk)
            verify_sha256(archive, expected_sha256)
            return extract_llama_archive(archive, bin_dir)
    finally:
        if owns_client:
            http.close()


def link_local_llama(source: Path, bin_dir: Path, *, force: bool = False) -> Path:
    """Symlink an existing local `llama-server` binary into `bin_dir`.

    Args:
        source: Path to the `llama-server` executable or its parent directory.
        bin_dir: Destination directory for the symlink.
        force: Replace an existing target if `True`.

    Returns:
        Path to the created or existing symlink in `bin_dir`.

    Raises:
        FileNotFoundError: If `llama-server` does not exist at `source`.
    """
    src = source.expanduser().resolve()
    binary = src / "llama-server" if src.is_dir() else src
    if not binary.is_file():
        raise FileNotFoundError(f"llama-server binary not found at {binary}")

    bin_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / "llama-server"
    if target.exists() or target.is_symlink():
        if not force:
            print(f"llama-server already present at {target} (use --force to replace)")
            return target
        target.unlink()
    target.symlink_to(binary)
    print(f"Linked {target} -> {binary}")
    return target


def install_assets(
    cfg: Config, root: Path, *, force: bool = False
) -> dict[str, Path | None]:
    """Copy the wake-word ONNX model (if present) and generate the wake cue WAV.

    Args:
        cfg: Loaded Vesper configuration providing destination paths.
        root: Repository root containing `models/wakeword/hey_vesper.onnx`.
        force: Overwrite existing destination assets if `True`.

    Returns:
        Mapping with `"wakeword"` and `"cue_wav"` destination paths (or `None`
        if the wake model source file is absent).
    """
    installed: dict[str, Path | None] = {"wakeword": None, "cue_wav": None}
    src_model = root / "models" / "wakeword" / "hey_vesper.onnx"
    dst_model = cfg.wakeword.model.expanduser()
    if src_model.exists():
        if dst_model.exists() and src_model.resolve() == dst_model.resolve():
            print(f"Wake model already configured at {dst_model}")
        elif force or not dst_model.exists():
            dst_model.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_model, dst_model)
            print(f"Installed wake model to {dst_model}")
        else:
            print(f"Wake model already present at {dst_model}")
        installed["wakeword"] = dst_model
    else:
        print(f"Wake model source not found at {src_model}; skipping")

    dst_cue = cfg.wakeword.cue_wav.expanduser()
    if force or not dst_cue.exists():
        generate_cue_wav(dst_cue)
        print(f"Generated wake cue at {dst_cue}")
    else:
        print(f"Wake cue already present at {dst_cue}")
    installed["cue_wav"] = dst_cue
    return installed


def install_systemd_units(
    root: Path,
    systemd_dir: Path,
    *,
    force: bool = False,
    reload: bool = True,
) -> list[Path]:
    """Install user systemd unit templates and optionally reload systemd.

    Replaces `REPO_PLACEHOLDER` in `vesperd.service` with `root`.

    Args:
        root: Repository root containing `deploy/systemd/`.
        systemd_dir: Target user systemd unit directory.
        force: Overwrite existing unit files if `True`.
        reload: Run `systemctl --user daemon-reload` after writing units.

    Returns:
        List of destination unit file paths.

    Raises:
        FileNotFoundError: If a required template is missing in `deploy/systemd/`.
        RuntimeError: If `systemctl --user daemon-reload` exits non-zero.
    """
    src_dir = root / "deploy" / "systemd"
    systemd_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in SYSTEMD_UNITS:
        src = src_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Missing systemd unit template: {src}")
        dst = systemd_dir / name
        if dst.exists() and not force:
            print(f"Systemd unit already present at {dst} (use --force to overwrite)")
            written.append(dst)
            continue
        content = src.read_text(encoding="utf-8")
        if name == "vesperd.service":
            content = content.replace(REPO_PLACEHOLDER, str(root))
        dst.write_text(content, encoding="utf-8")
        print(f"Installed systemd unit to {dst}")
        written.append(dst)
    if reload:
        res = subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"systemctl --user daemon-reload exited with code {res.returncode}"
            )
    return written


def run_setup(
    *,
    backend: str = "vulkan",
    from_local: Path | None = None,
    force: bool = False,
    install_systemd: bool = True,
    cfg: Config | None = None,
    root: Path | None = None,
    data_dir: Path | None = None,
    systemd_dir: Path | None = None,
) -> int:
    """Run the end-to-end Vesper machine setup workflow.

    Installs or symlinks `llama-server`, provisions the wake model and cue WAV,
    and optionally installs user systemd units.

    Returns:
        Process exit code (`0` on success).
    """
    cfg = cfg or load_config()
    root = (root or repo_root()).resolve()
    bin_dir = (data_dir or DEFAULT_DATA_DIR).expanduser() / "bin"
    unit_dir = (systemd_dir or DEFAULT_SYSTEMD_DIR).expanduser()

    if from_local is not None:
        link_local_llama(from_local, bin_dir, force=force)
    else:
        download_llama(backend, bin_dir, force=force)

    install_assets(cfg, root, force=force)

    if install_systemd:
        install_systemd_units(root, unit_dir, force=force, reload=True)

    print("Setup complete.")
    return 0
