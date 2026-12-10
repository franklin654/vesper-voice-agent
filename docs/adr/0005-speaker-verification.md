# ADR 0005: Local Speaker Verification

- **Status:** **Accepted — GO (optional opt-in for Phase 3)**; `[features].speaker_verify` remains `false` in Phase 2
- **Date:** 2026-12-06 (Part A architecture & benchmarks on laptop); 2026-12-10 (finalized with real-voice EER/FRR calibration on Dev PC)
- **Context:** Phase 2 Guide §12.2; Design v2.0.6 ("Risk classes" & "Security and privacy")
- **Target environments:** Laptop (Ryzen 9 5900HS, 38 GiB RAM, Kubuntu 26.04.1 LTS) & Dev PC (Ryzen 9 7900X, RTX 4070 Ti Super, 64 GiB RAM, Garuda Linux), Python 3.13, `onnxruntime` with `ort_options()`

---

## Decision

1. **Selected model — GO:** **`3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`** (3D-Speaker CAM++, Apache 2.0 code & weights, 29.60 MB, 512-dim embedding), running locally via ONNX Runtime with `src/vesper/ort.py` (`ort_options()`: `intra_op=1`, `inter_op=1`, `allow_spinning="0"`).
2. **Calibrated operating threshold:** **`[speaker].threshold = 0.45`** cosine similarity (updated from provisional `0.55`), giving:
   - **0.00% EER** and **0.00% FRR @ 1% FAR** on fresh 3.5 s voice recordings (`pos_min = 0.7497`, `neg_max = 0.2703`, TV mic `max = 0.0471` — **+0.48 separation margin**, well inside the Go criterion of **FRR @ 1% FAR ≤ 5%**).
   - **0.00% FAR** across all 65 negative clips (60 Creative-Commons multi-speaker clips across 15+ speakers + 5 real mic-recorded TV/YouTube clips) AND **0.00% FRR** on cross-session 150 cm far-field + fan recordings (`min = 0.5013`).
3. **Feature flag stays `false` in Phase 2:**
   - `src/vesper/audio/speaker.py` (`SpeakerVerifier`, pure-NumPy Kaldi-compatible 80-dim Fbank extractor, `0600` averaged-embedding voiceprint storage).
   - `src/vesper/handlers/dispatcher.py` calls `verify_speaker(turn)` on `risk == "destructive"` handlers **only** when `features.speaker_verify` is `true` (default `false`; zero model load and zero behaviour change when off).
   - `vesperctl voiceprint delete` and `vesperctl voiceprint status` in `src/vesper/clients/ctl.py`.

---

## Candidate Model Comparison

Both models were downloaded from `k2-fsa/sherpa-onnx` (`speaker-recongition-models` release) into gitignored `models/speaker/` and evaluated via `spikes/speaker_verify.py` (`benchmark --runs 25` and `eval`) using `ort_options()`:

### 1. Speed, Footprint & Idle CPU

| Model | License (Code / Weights) | Size | Dim | Laptop 3 s p50 / p95 | Dev PC 3 s p50 / p95 | Steady-State Idle CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`** (3D-Speaker CAM++) | **Apache 2.0 / Apache 2.0** | 29.60 MB | 512 | **52.47 / 93.29 ms** | **30.13 / 31.80 ms** | **0.0000 cores** |
| `wespeaker_en_voxceleb_resnet34_LM.onnx` (WeSpeaker ResNet34-LM) | Apache 2.0 / CC BY 4.0 (VoxCeleb) | 26.53 MB | 256 | 139.04 / 172.35 ms | 83.21 / 84.15 ms | 0.0000 cores |

### 2. Real-Voice Verification Accuracy (Dev PC Recordings)

Dataset (gitignored under `fixtures/audio/speaker_eval/`):
- **Enrollment (`enroll/`, `n=10`):** 10 fresh 3.5 s 16 kHz mono WAVs of the user's voice.
- **Held-out self (`pos/`, `n=10`):** 10 fresh 3.5 s WAVs of the user's voice.
- **Negatives (`neg/`, `n=65`):** 45 LibriSpeech `test-clean` (CC BY 4.0, 15 distinct speakers) + 15 `sherpa-onnx` `sr-data` (Apache 2.0) + **5 real mic-recorded TV/YouTube clips** (`tv-01`..`tv-05`).
- **Cross-session stress check (`fixtures/audio/thomas/`, recorded 1 month earlier at `-38 dBFS`):** 59 `50cm-quiet` WAVs (including 1-word commands padded with ~3 s silence) + 8 `150cm-fan` far-field WAVs.

| Model | Fresh EER (`10 pos / 65 neg`) | Fresh FRR @ 1% FAR | Fresh Self min / med | CC Neg med / max | TV Mic med / max | Cross-Session `150cm-fan` min / med | Cross-Session `50cm-quiet` med | Combined All-77 EER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`** | **0.00%** | **0.00%** | **0.7497 / 0.8405** | 0.0320 / 0.2703 | **-0.0387 / 0.0471** | **0.5013 / 0.6350** | **0.5604** | **2.84%** |
| `wespeaker_en_voxceleb_resnet34_LM.onnx` | 0.00% | 0.00% | 0.7672 / 0.8562 | 0.0508 / 0.2770 | 0.0072 / 0.0364 | 0.4835 / 0.6125 | 0.0200 *(collapses on quiet `-38 dBFS`)* | 53.55% |

### Threshold Operating Curve for CAM++

| Threshold | Fresh Self FRR (`n=10`) | Cross-Session `150cm-fan` FRR (`n=8`) | All Negatives FAR (`n=65`, CC + TV) |
| ---: | ---: | ---: | ---: |
| `0.40` | 0.0% | 0.0% | 0.0% |
| **`0.45` (selected)** | **0.0%** | **0.0%** | **0.0%** |
| `0.50` | 0.0% | 0.0% | 0.0% |
| `0.55` | 0.0% | 12.5% | 0.0% |

### Why CAM++ Wins Decisively
- **2.6×–2.8× faster** (`30.1 ms` p50 Dev PC / `52.5 ms` p50 laptop vs `83.2 ms` / `139.0 ms`).
- **Gain-invariant across microphones:** Because CAM++ uses normalized float samples (`normalize_samples=True`) + CMN, it stays accurate on quiet `-38 dBFS` cross-session recordings (`0.56` median) and 150 cm fan noise (`0.50–0.72`), whereas WeSpeaker (`normalize_samples=False`) collapses to `0.02` median on quiet audio (`53.55%` combined EER).
- **Clean Apache 2.0** license for both toolkit and pre-trained weights (WeSpeaker VoxCeleb weights inherit CC BY 4.0).
- **Huge margin against TV/media audio:** All 5 real mic-recorded TV/YouTube clips scored `≤ 0.0471`, more than `0.40` below the `0.45` threshold.

---

## Biometric Privacy & Security Properties

- **Minimal storage:** `SpeakerVerifier.enroll()` averages and L2-normalizes the enrollment embeddings and writes **only** `{embedding, model_name, num_clips}` atomically to `~/.local/state/vesper/voiceprint.npz` with strict **`0600`** file permissions (readable/writable only by the owning user). Raw enrollment audio is never stored by the verifier.
- **Local-only, zero logging:** Embeddings and `Turn.audio_pcm` (`repr=False`) never leave the machine and are never logged. Only `{turn_id, ok, score, reason}` is logged when verification runs.
- **User deletion:** `vesperctl voiceprint delete` immediately removes the local voiceprint file (works even when `vesperd` is stopped).
- **Fail-closed on voice turns when enabled:** If `features.speaker_verify = true` and a voice turn attempts a destructive handler with no enrolled voiceprint, missing audio, or audio shorter than `speaker.min_audio_s` (1.0 s), the dispatcher refuses with `"speaker not verified"` before opening confirmation.

---

## Explicit Security Limitation (Anti-Spoofing)

**A recording of your voice played back over a speaker is NOT stopped by this verification check.** Speaker embeddings measure vocal-tract similarity, not liveness or replay artifacts. This check is designed solely to reduce accidental destructive actions triggered by TV/video audio or another person in the room, and **never replaces explicit destructive confirmation**.
