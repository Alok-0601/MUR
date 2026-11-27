# Murmur -- BackchannelGate: Reducing False Agent Interruptions in Hindi Voice AI

> **Status: Setup complete; official evaluation pending.**
> The benchmark is designed to evaluate voice agent turn-taking using verified public Hindi speech.
> **Note on methodology:** It uses verified public speech with constructed offline overlap timing; it is not a live conversation study.
> No official metrics or claims are reported until a verified live-Gnani run completes.

---

## What This Project Is

In conversational voice AI systems, a spoken acknowledgment (backchannel) such as *"हाँ"* (haan) or *"हूँ"* (hmm) indicates that the user is listening and the agent should **continue talking**. An interruption indicates that the user wants the agent to **yield the floor (stop speaking)**.

Energy-based Voice Activity Detection (VAD) baselines often yield prematurely on every user sound (**False-Stop**). The Murmur project compares three turn-taking policies:

1. **P1: VAD-only Baseline:** Yields 200ms after speech energy onset.
2. **P2: Min-Words Baseline:** Yields after streaming STT produces $\ge 2$ words.
3. **P3: BackchannelGate:** Suppresses interruptions for backchannel tokens while stopping for objections or prolonged overlap.

---

## Data Provenance & Corpus Realities

### Verified Public Speech: Mozilla Common Voice Hindi
- **Corpus:** Mozilla Common Voice (Hindi)
- **License:** [Creative Commons CC0 1.0 Universal (Public Domain Dedication)](https://creativecommons.org/publicdomain/zero/1.0/)
- **Source:** [https://commonvoice.mozilla.org/hi](https://commonvoice.mozilla.org/hi)
- **Local Storage:** `data/public/common_voice_hi/`
- **Clip Manifest & SHA-256 Checksums:** `data/public/common_voice_hi/manifest.json`

### Empirical Finding on Public Backchannels
Mozilla Common Voice is a read-speech corpus consisting of full sentence reading prompts. An audit of thousands of corpus entries confirmed that **zero standalone conversational backchannel clips** (e.g. isolated *"हाँ"*, *"हूँ"*, *"जी"*, *"अच्छा"*) exist in Common Voice Hindi. 

Under our strict integrity rules, **no synthesized, TTS, or fabricated clips are permitted** to substitute for missing public data. Consequently, standalone backchannel evaluation requires authentic conversational corpora (such as open conversational dialog datasets) or verified natural recordings.

---

## Benchmark Design & Guardrails

The public-data synthetic-overlap benchmark is constructed as follows:
- **Agent Prompt:** Pre-recorded agent prompt in `data/agent.wav` (16 kHz mono).
- **User Stem:** Authentic public speech clips from Mozilla Common Voice Hindi.
- **Overlap Mixtures:** 13-second conversational audio mixtures in `data/public_mixtures/`.
- **Integrity Guardrails (`scripts/run_benchmarks.py`):**
  - Rejects synthetic or generated source audio labelled as public.
  - Rejects missing clip provenance.
  - Rejects missing live Gnani raw responses.
  - Rejects offline or template STT in official mode.
  - Rejects event timestamps that exceed audio duration.
  - Rejects mixture checksum mismatches.
  - Rejects speaker leakage between dev and test sets.

---

## Reproducible Commands

### 1. Environment Setup

```powershell
pip install soundfile sounddevice numpy scipy matplotlib statsmodels pytest silero-vad torch websockets
```

### 2. Verify Manifest and Integrity Tests

Run the integrity guardrail test suite:
```powershell
python -m pytest tests/ -v
```

### 3. Run Live Gnani STT (Official Mode)

Official evaluation requires live streaming to the Gnani API using credentials provided via the environment variable in your local session:

```powershell
$env:GNANI_API_KEY = "<your-key-here>"
python scripts/run_stt.py
```
> **Security:** Never commit or hardcode API keys. The script reads only `$env:GNANI_API_KEY` at runtime.

### 4. Non-Official Local Debug Mode (Oracle)

For testing state machine logic locally without streaming to external APIs:
```powershell
python scripts/run_stt.py --oracle-debug
```
*Note: Debug mode writes exclusively to `results/oracle_debug/` and cannot generate official benchmark results.*

### 5. Run Official Benchmark Guard

```powershell
python scripts/run_benchmarks.py
```
Validates all guardrails, checks speaker split disjointness, and outputs official results only when live verified Gnani outputs are present.

---

## License

- Source code: MIT License.
- Public audio: Mozilla Common Voice Hindi under Creative Commons CC0 1.0 Universal.
