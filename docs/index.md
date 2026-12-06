# Vesper Code Reference

Vesper is a local, always-on voice assistant daemon for Linux / KDE Plasma (Wayland). The Python package is `vesper` (`src/vesper/`).

This site combines the generated static API reference for `src/vesper` with the project's docstring conventions, design documents, implementation guides, and Architecture Decision Records (ADRs).

## Navigating this site

- **[Docstring Conventions](docstring-conventions.md)** — the Google-style standard, model-facing docstring rules, and tooling (`ruff` `D`, `interrogate`, `mkdocstrings` static analysis).
- **Architecture** — Mermaid diagrams derived directly from the code:
  - [Daemon State Machine](architecture/daemon-state-machine.md)
  - [Event Flow: Microphone to Protocol Events](architecture/event-flow.md)
  - [Single Tool-Call Path](architecture/tool-call-path.md)
  - [Router Tiers and Fall-Through](architecture/router-tiers.md)
- **API Reference** — generated statically from `src/vesper` via `mkdocs-gen-files` and `mkdocstrings` (`allow_inspection: false`, so building the docs never imports PySide6, loads ONNX models, or touches audio hardware).
- **Design & Planning** — Design v2.0.6, Implementation Plan v2.0.6, Phase 1/2 Guides, reports, and setup notes. Treat the design docs as intent and the code in `src/vesper` as truth.
- **ADRs** — Architecture Decision Records `0001`–`0006` covering the local LLM, Wayland popup, file index and KWin window backend, Wayland input injection, speaker verification, and local router/STT models.

## Local commands

```bash
make docs         # build the static site with --strict
make docs-serve   # serve locally with live reload
make docs-check   # run ruff D, interrogate, and mkdocs build --strict
```
