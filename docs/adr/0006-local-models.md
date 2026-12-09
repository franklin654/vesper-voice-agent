# ADR 0006: Local Models for Tier-2 Router & Offline Speech (Phase 2 Steps 9 & 10)

**Date:** 2026-12-06 (Part 1); 2026-12-09 (Part 2 finalized on Dev PC)  
**Status:** accepted (Step 9 embedding model & Step 10 VAD/STT/replay decisions finalized)  
**Machines:** Kubuntu 26.04.1 LTS laptop (Ryzen 9 5900HS, 38 GiB RAM, KDE Plasma 6 / Wayland) & Garuda Linux Dev PC (Ryzen 9 7900X, RTX 4070 Ti Super, 64 GiB RAM)

---

## Part 1: Tier-2 Semantic Router Embedding Model (Step 9)

### Context

Vesper's Tier-2 semantic router catches natural paraphrases of safe/reversible intents (e.g., `"lower the speaker level"`, `"could you drop the sound a bit"`) without invoking the LLM. It runs on CPU through ONNX Runtime using `tokenizers` + `numpy` (no `transformers` dependency) with shared single-threaded session options (`src/vesper/ort.py`: `intra_op_num_threads=1`, `inter_op_num_threads=1`, `session.intra_op.allow_spinning="0"`) on a dedicated 1-thread executor (`embed_pool`).

Requirements (Phase 2 Guide §9):
- Utterance embedding latency `< 30 ms` at p95 on the laptop.
- No rise in idle CPU (`~0.00` extra cores).
- **Zero wrong actions** on negatives and confusable pairs on an untouched 30% held-out split after calibrating `router.accept` and `router.ask` on the 70% split.

### Calibration Dataset

`fixtures/router/utterances.yaml` (built before threshold selection; 0 verbatim duplicates with Tier-1 intent examples):
- **290 positives:** 29 Tier-2-eligible intents × 10 paraphrases each (including confusable pairs: volume vs brightness, pause vs stop, up vs down, mute vs unmute, Wi-Fi/Bluetooth on vs off).
- **75 negatives:** open questions, chat, command-word traps (e.g. `"pause for a second and think about the question"`, `"what does mute mean in music theory"`), and destructive/entity phrases (`"shut down the entire computer immediately"`, `"close this application window right away"`).
- Deterministic stratified split: **70% calibration (255 utterances: 203 pos, 52 neg)** / **30% held-out (110 utterances: 87 pos, 23 neg)**.

### Model Comparison (Measured on Laptop via `scripts/calibrate_router.py`)

| Model (ONNX int8 quantized) | Licence | Size | Pooling / Prefix | Load | Index (199 ex) | Embed p50 / p95 | Idle CPU | Calibrated `accept` / `ask` (70% split) | Held-out Direct OK | Held-out **Wrong Actions** | Held-out Ask Pos / Neg | Held-out Neg Fallthrough |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Xenova/all-MiniLM-L6-v2` | Apache-2.0 | 23.0 MB | mean / none | 117 ms | 348 ms | 2.15 / 2.87 ms | 0.0000 cores | 0.84 / 0.59 | 8/87 (9.2%) | **0** | 63 / 2 (of 23) | 21/23 (91.3%) |
| **`Xenova/bge-small-en-v1.5`** | **MIT** | **34.0 MB** | **CLS / none** | **167 ms** | **656 ms** | **3.85 / 4.64 ms** | **0.0000 cores** | **0.89 / 0.79** | **21/87 (24.1%)** | **0** | **54 / 0 (of 23)** | **23/23 (100.0%)** |
| `Xenova/multilingual-e5-small` | MIT | 118.3 MB | mean / `query: ` + `passage: ` | 850 ms | 687 ms | 4.62 / 5.90 ms | 0.0000 cores | 0.85 / 0.73 | 7/87 (8.0%) | 1 | 75 / 22 (of 23) | 0/23 (0.0%) |

### Decision

Adopt **`Xenova/bge-small-en-v1.5`** (`onnx/model_quantized.onnx`, MIT licence, **CLS pooling**, **no query/passage prefix**, 384-dim L2-normalized vectors) with calibrated thresholds:
- `router.accept = 0.89` (with `min_margin = 0.05`)
- `router.ask = 0.79`
- `router.embed_model = "models/embed/bge-small-en-v1.5"`

### Consequences

- **Zero wrong actions** on the untouched 30% held-out split (`0/110`), with **100% (23/23)** of held-out negatives falling cleanly through to the agent without triggering false `"did you mean?"` prompts.
- **86.2% (75/87)** of unseen paraphrases either execute directly (`24.1%`) or surface the exact target in the top-3 `select` prompt (`62.1%`), with `13.8%` safely falling through to the LLM agent.
- **4.64 ms p95** embedding latency (6.5× below the 30 ms budget) and **0.0000 cores** idle CPU overhead.
- Intent example embeddings are cached in SQLite (`intent_embeddings` table, keyed by `(model_id, text_hash)`) so daemon restarts avoid re-embedding unchanged examples.

---

## Part 2: Local VAD, Closed-Grammar Recognizer & Offline Speech (Step 10)

**Status:** accepted (Part A built on laptop; Part B calibrated on Dev PC against all 67 recorded WAVs in `fixtures/manifest.jsonl` + live Sarvam replay-vs-streaming spike; `[features].local_stt = true`).

### Verified Python 3.13 Wheels & Models

| Component | Package / Version | Model / Artefact | Size | Timing |
| --- | --- | --- | ---: | --- |
| VAD (Selected) | `onnxruntime` (`ort_options()`) | `models/vad/silero_vad.onnx` (`threshold=0.4`, `hangover_ms=300`) | 2.2 MB | Laptop: **0.283 / 0.331 ms**; Dev PC: **0.193 / 0.240 ms** per 80 ms frame |
| VAD (Candidate B) | `webrtcvad-wheels` | Built-in WebRTC VAD (4 × 20 ms) | — | Laptop: **0.009 / 0.014 ms**; Dev PC: **0.007 / 0.011 ms** per 80 ms frame |
| Closed-grammar STT (Selected) | `vosk==0.3.45` | `models/vosk-model-small-en-us-0.15` | ~40 MB zip | Dev PC load **149 ms**, 67-WAV decode **36.5 ms p50 / 54.6 ms p95** |
| Closed-grammar STT (Candidate B) | `vosk==0.3.45` | `models/vosk-model-small-en-in-0.4` | ~36 MB zip | Dev PC load **135 ms**, 67-WAV decode **33.3 ms p50 / 51.8 ms p95** |
| Offline open STT (Selected) | `faster-whisper==1.2.1` (`ctranslate2==4.9.2`) | `base` int8 (`models/whisper/`, CPU, 2 threads) | ~145 MB | Laptop 3 s: **727 ms**; Dev PC 67-WAV: **288 ms p50 / 803 ms p95** (load **410 ms**) |
| Combined Idle CPU | Silero + Vosk + Whisper loaded | — | — | **0.0000 cores** |

### Quiet-Microphone Conditioning (`CausalSoftAgc`)

The 67 real-microphone fixtures in `fixtures/audio/thomas/` were recorded at `-30` to `-42 dBFS` (`median speech_rms = 100.4` on 50 cm quiet at 46 dB SNR; `median speech_rms = 216.0` on 150 cm fan at 21 dB SNR). Raw un-leveled frames caused `SileroVad` (`threshold=0.5`) to miss 8/67 speech onsets, Vosk to fall below Kaldi's MFCC energy floor, and Whisper WER to rise +5.2%. Adding a zero-lookahead `CausalSoftAgc` (`target_rms=3000`, `max_gain=20`, peak-limited `<= 28000`; already-loud mics pass through at `1.0x` untouched) plus fixing `_VoskSession` to accumulate mid-utterance `AcceptWaveform() == True` `Result()` chunks resolved all three issues simultaneously.

### 1. VAD Comparison (67 WAVs with `CausalSoftAgc`)

| VAD Config | Missed Starts | Missed Ends | `end_delay` p50 / p95 | Clipped First | Clipped Last | Frame p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `SileroVad(th=0.4, hangover=200ms)` | 0 | 0 | 224 / 256 ms | 4 | 4 | 0.193 / 0.250 ms |
| **`SileroVad(th=0.4, hangover=300ms)`** | **0** | **0** | **320 / 352 ms** | **3** | **4** | **0.193 / 0.240 ms** |
| `SileroVad(th=0.5, hangover=300ms)` | 0 | 0 | 320 / 352 ms | 4 | 3 | 0.193 / 0.240 ms |
| `SileroVad(th=0.5, hangover=400ms)` | 0 | 0 | 416 / 448 ms | 4 | 4 | 0.193 / 0.219 ms |
| `WebRtcVad(aggr=2, hangover=300ms)` | 0 | 2 | 416 / 2592 ms | 23 | 22 | 0.007 / 0.011 ms |
| `WebRtcVad(aggr=3, hangover=300ms)` | 0 | 0 | 668 / 2428 ms | 5 | 3 | 0.007 / 0.011 ms |

**Decision:** **`SileroVad(threshold=0.4, hangover_ms=300.0)`** — `0/67` missed starts, `0/67` missed ends, tight `320 ms p50 / 352 ms p95` endpoint delay (vs `WebRtcVad`'s 2.4–2.6 s p95 tail under 150 cm fan noise and 22–23 clipped clips at `aggr=2`), at only `0.19 ms` per 80 ms frame and `0.0000` idle CPU.

### 2. Closed-Grammar Recognizer & `confidence_floor` Calibration (`make eval-audio`, 67 WAVs)

| Model | `confidence_floor` | Routed OK | Wrong Actions | Local Hits | Cloud Miss Rate | `speech_end -> routed` p50 / p95 | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `vosk-model-small-en-in-0.4` | `0.70` | 67/67 (100.0%) | **0** | 13 | 80.6% | 8.0 / 9.0 ms | Missing desktop lexicon (`firefox`, `wifi`, `bluetooth`, `unmute`, `konsole`); mapped `"open Firefox"` → `"open file"` |
| `vosk-model-small-en-us-0.15` | `0.50` | 67/67 (100.0%) | **0** | 18 | 73.1% | 5.0 / 38.0 ms | Full desktop tech lexicon |
| `vosk-model-small-en-us-0.15` | `0.60`–`0.65` | 67/67 (100.0%) | **0** | 19 | 71.6% | 5.0 / 37.0 ms | Stable plateau |
| **`vosk-model-small-en-us-0.15`** | **`0.70`** | **67/67 (100.0%)** | **0** | **19** | **71.6%** | **5.0 / 38.0 ms** | **Selected:** 6/7 apps, 6/7 media, 5/9 system, 1/10 files, 1/9 reminders locally; 9/9 Telugu-English cleanly fall through to Sarvam |
| `vosk-model-small-en-us-0.15` | `0.75` | 67/67 (100.0%) | **0** | 19 | 71.6% | 5.0 / 44.0 ms | Identical local hits |
| `vosk-model-small-en-us-0.15` | `0.80`–`0.90` | 67/67 (100.0%) | **0** | 18 | 73.1% | 5.0 / 39.5 ms | Drops 1 noisy hit |

**Decision:** **`models/vosk-model-small-en-us-0.15`** with **`stt.confidence_floor = 0.70`** and **`stt.max_phrases = 800`** (with single-slot commands prioritized ahead of 2-slot file×folder cross-products in `build_phrases()`). Post-`speech_end` local decode + Tier-1 routing is **`5.0 ms p50 / 38.0 ms p95`** (well under the 500 ms Tier-1 budget even after adding the 300 ms VAD hangover and handler execution).

### 3. Offline Open-Speech Recognizer (`faster-whisper base` int8, CPU 2 threads)

| Fixture Split | Clips (`n`) | WER (raw) | WER (with `CausalSoftAgc`) | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| English `50cm-quiet` | 51 | 26.3% | **21.1%** | **288 / 803 ms** |
| English `150cm-fan` | 7 | 24.2% | **21.2%** | **290 ms** |
| Mixed Telugu-English (`tel-01`..`tel-08`) | 9 | 116.3% (vs `expected_en`) | **116.3%** (vs `expected_en`) | **801 ms** |

**Decision:** Keep **`faster-whisper base` int8** (`models/whisper/`) as the offline fallback when Sarvam is unreachable or the circuit breaker is open. As expected by Guide §10.2, mixed Telugu-English is not usable offline under `language="en"` — the popup and TUI explicitly display `"Offline: basic commands only"` whenever `health(component="stt", status="degraded")` is active.

### 4. Live Sarvam Replay-vs-Streaming Spike (Guide §10.3)

Tested live against `saaras:v4` (`mode="translate"`, `language_code="auto"`) across 12 open-ended English and Telugu-English WAVs (`agent-01`..`agent-07`, `web-02`, `tel-01`, `tel-02`, `tel-04`, `tel-06`):

- **Unused early-open socket:** Opened in `89–118 ms` (hidden behind the 273 ms wake chime), idled `1.5 s` with zero audio frames sent, and closed cleanly with zero errors.
- **Finalization fix discovered live:** Sending `RealtimeEnd()` (`ws.send_realtime_end(RealtimeEnd())`) right after replaying `buffered_frames + silence_frames` forces immediate server-side finalization on every clip (without `RealtimeEnd()`, clips whose trailing energy sat near Sarvam's server-side VAD threshold stalled until `hard_cap_s`). Additionally, `replay_and_finish(..., already_ended=True)` caps its wait to `no_speech_s` (8 s) rather than `hard_cap_s` (30 s).

| Mode | Clips (`n`) | `speech_end -> cloud_final` p50 | p95 | max | Transcript Parity vs Streaming |
| --- | ---: | ---: | ---: | ---: | --- |
| Live streaming (`1x` real-time) | 11 | 720 ms | 1237 ms | 1237 ms | Baseline |
| **`replay_burst` (`pace_factor=0.0` + `RealtimeEnd`)** | **11 (+ `tel-06` AGC = 12/12)** | **424 ms** | **647 ms** | **647 ms** | **100% identical** (English + `tel-01`, `tel-02`, `tel-04`, `tel-06` in `439 ms`) |
| `replay_4x` (`pace_factor=4.0` + `RealtimeEnd`) | 11 | 1107 ms | 1465 ms | 1465 ms | 100% identical |
| `replay_2x` (`pace_factor=2.0` + `RealtimeEnd`) | 11 | 1837 ms | 2571 ms | 2571 ms | 100% identical |

**Decision:** **Accept local-first burst replay (`stt.replay_pace_factor = 0.0` + `RealtimeEnd()`, Option A).** Burst replay is **296 ms faster at p50** and **590 ms faster at p95** than 1× streaming on the same clips (and within `+357 ms` of Phase 1's `290 ms` p95 `stt_finalize` — well inside Guide §10.3's `<= +500 ms` threshold), with zero truncation and zero audio leaving the device on local hits. Option B (early streaming) is not needed.

### Locked `[stt]` Defaults & Feature Flag

```toml
[features]
local_stt = true

[stt]
vad = "silero"
hangover_ms = 300.0
silero_model = "models/vad/silero_vad.onnx"
vosk_model = "models/vosk-model-small-en-us-0.15"
whisper_model = "base"
whisper_dir = "models/whisper"
confidence_floor = 0.7
max_phrases = 800
replay_pace_factor = 0.0
```
