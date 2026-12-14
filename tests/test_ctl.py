import configparser
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx

from vesper.clients import ctl

SYSTEMD_DIR = Path("deploy/systemd")


def test_systemd_units_parse_and_have_required_directives():
    for name in ("vesperd.service", "llama-server.service"):
        path = SYSTEMD_DIR / name
        assert path.exists(), f"missing {path}"
        parser = configparser.ConfigParser(interpolation=None)
        parser.read(path, encoding="utf-8")
        assert parser["Service"]["Restart"] == "on-failure"

    vesperd = configparser.ConfigParser(interpolation=None)
    vesperd.read(SYSTEMD_DIR / "vesperd.service", encoding="utf-8")
    assert vesperd["Unit"]["PartOf"] == "graphical-session.target"
    assert vesperd["Install"]["WantedBy"] == "graphical-session.target"
    assert "graphical-session.target" in vesperd["Unit"]["After"]
    assert "pipewire-pulse.service" in vesperd["Unit"]["After"]
    assert "llama-server.service" in vesperd["Unit"]["Wants"]
    assert "vesper.daemon" in vesperd["Service"]["ExecStart"]
    assert "PYTHONUNBUFFERED=1" in vesperd["Service"]["Environment"]

    llama = configparser.ConfigParser(interpolation=None)
    llama.read(SYSTEMD_DIR / "llama-server.service", encoding="utf-8")
    assert llama["Install"]["WantedBy"] == "default.target"
    exec_start = llama["Service"]["ExecStart"]
    assert "%h/.local/share/vesper/bin/llama-server" in exec_start
    assert "--jinja" in exec_start
    assert "--host 127.0.0.1" in exec_start
    assert "--port 8080" in exec_start


def test_ctl_service_commands_invoke_systemctl_and_journalctl(monkeypatch):
    calls: list[list[str]] = []

    def fake_run(cmd, check=False):
        calls.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert ctl.main(["start"]) == 0
    assert ctl.main(["stop"]) == 0
    assert ctl.main(["stop", "--all"]) == 0
    assert ctl.main(["restart"]) == 0
    assert ctl.main(["logs"]) == 0
    assert ctl.main(["logs", "-n", "50", "--no-follow"]) == 0

    assert calls == [
        ["systemctl", "--user", "start", "vesperd.service"],
        ["systemctl", "--user", "stop", "vesperd.service"],
        ["systemctl", "--user", "stop", "vesperd.service", "llama-server.service"],
        ["systemctl", "--user", "restart", "vesperd.service"],
        ["journalctl", "--user", "-u", "vesperd.service", "-f"],
        ["journalctl", "--user", "-u", "vesperd.service", "-n", "50"],
    ]


def test_ctl_service_propagates_nonzero_exit_code(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, check=False: SimpleNamespace(returncode=3)
    )
    assert ctl.main(["restart"]) == 3


def test_ctl_status_handles_unreachable_daemon(monkeypatch, capsys):
    def boom(url, timeout=2):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "get", boom)
    rc = ctl.main(["status"])
    assert rc == 1
    assert "not reachable" in capsys.readouterr().err


def test_ctl_setup_routes_arguments(monkeypatch):
    seen: list[dict] = []

    def fake_setup(**kw):
        seen.append(kw)
        return 0

    monkeypatch.setattr(ctl, "run_setup", fake_setup)
    assert ctl.main(["setup", "--backend", "cpu", "--force", "--no-systemd"]) == 0
    assert ctl.main(["setup", "--from-local", "/opt/llama/bin"]) == 0
    assert seen == [
        {
            "backend": "cpu",
            "from_local": None,
            "force": True,
            "install_systemd": False,
        },
        {
            "backend": "vulkan",
            "from_local": Path("/opt/llama/bin"),
            "force": False,
            "install_systemd": True,
        },
    ]


def test_ctl_format_event_plain_and_color():
    ev = {"seq": 7, "type": "answer", "turn_id": "abc123", "data": {"text": "hi"}}
    plain = ctl._format_event(ev, color=False)
    colored = ctl._format_event(ev, color=True)
    assert "answer" in plain and "abc123" in plain and "\033[" not in plain
    assert "\033[" in colored and colored.endswith("\033[0m")


def test_ctl_secret_set_check_delete(monkeypatch, capsys):
    import getpass
    import io
    import sys

    import keyring
    from keyring.errors import PasswordDeleteError

    store: dict[tuple[str, str], str] = {}

    def fake_get(svc, name):
        return store.get((svc, name))

    def fake_set(svc, name, val):
        store[(svc, name)] = val

    def fake_delete(svc, name):
        if (svc, name) not in store:
            raise PasswordDeleteError("not found")
        del store[(svc, name)]

    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.setattr(keyring, "get_password", fake_get)
    monkeypatch.setattr(keyring, "set_password", fake_set)
    monkeypatch.setattr(keyring, "delete_password", fake_delete)

    # Missing initially
    assert ctl.main(["secret", "check", "sarvam"]) == 1
    assert "missing" in capsys.readouterr().err

    # Set via interactive getpass (value must never be echoed)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(getpass, "getpass", lambda _p: "sk-super-secret-value")
    assert ctl.main(["secret", "set", "sarvam"]) == 0
    out = capsys.readouterr()
    assert "sk-super-secret-value" not in out.out
    assert "sk-super-secret-value" not in out.err
    assert store[("vesper", "sarvam")] == "sk-super-secret-value"

    # Check reports keyring
    assert ctl.main(["secret", "check", "sarvam"]) == 0
    assert "set (keyring)" in capsys.readouterr().out

    # Env var takes precedence in check
    monkeypatch.setenv("SARVAM_API_KEY", "env-key")
    assert ctl.main(["secret", "check", "sarvam"]) == 0
    assert "set (env)" in capsys.readouterr().out
    monkeypatch.delenv("SARVAM_API_KEY")

    # Empty stdin rejected
    monkeypatch.setattr(sys, "stdin", io.StringIO("   \n"))
    assert ctl.main(["secret", "set", "sarvam"]) == 1
    assert "must not be empty" in capsys.readouterr().err

    # Delete succeeds once, fails second time
    assert ctl.main(["secret", "delete", "sarvam"]) == 0
    assert "Deleted" in capsys.readouterr().out
    assert ctl.main(["secret", "delete", "sarvam"]) == 1
    assert "No secret" in capsys.readouterr().err
