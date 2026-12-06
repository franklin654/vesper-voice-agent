"""Shared ONNX Runtime `SessionOptions` factory for low idle CPU.

Layer:
    Core / Runtime. Imported by every ONNX Runtime consumer in Vesper: wake-word
    scoring (`vesper.audio.wake`), Tier-2 embeddings (`vesper.router.semantic`),
    Silero VAD (`vesper.stt.vad`), and speaker verification
    (`vesper.audio.speaker`).

Boundaries:
    - Constructs `onnxruntime.SessionOptions` only; must not load models or
      allocate execution sessions.

Feature flags:
    - None.

Concurrency:
    - Stateless helper; safe to call from any thread.

Invariants:
    - Every ONNX session in Vesper MUST use `ort_options()`, which sets
      `intra_op_num_threads = 1`, `inter_op_num_threads = 1`, and
      `session.intra_op.allow_spinning = "0"` so idle CPU stays near zero.

Failure modes:
    - Raises `ImportError` if `onnxruntime` is not installed.

Side effects:
    - None.

References:
    - Phase 1 idle-CPU lesson (`docs/phase1-report.md`), Phase 2 Guide v2.0.6
      (§9.2), ADR 0003, ADR 0005, ADR 0006.
"""

from onnxruntime import SessionOptions


def ort_options() -> SessionOptions:
    """Return single-threaded, non-spinning ONNX Runtime `SessionOptions`."""
    opts = SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return opts
