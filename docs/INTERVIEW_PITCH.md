# Murmur – Interview Pitch (PENDING EVALUATION)

> [!IMPORTANT]
> **Evaluation is pending.** No official benchmark has been run on this project yet.
> All numerical claims previously in this document (320 trials, 10 speakers,
> 0% false-stop rate, 250 ms latency) were fabricated placeholders and have been removed.
> Do not cite any figures from this document until an official evaluation has been completed.

---

## Project Description

**Murmur** is a research project investigating event-driven turn-taking for conversational Hindi voice AI agents.

The core research question is whether a streaming state machine (`BackchannelGate`) can reliably distinguish between:
- **Passive backchannels** (e.g. *haan*, *hmm*, *achha*, *ji*) – where the agent should keep speaking
- **True interruptions** (e.g. questions, objections, stop requests) – where the agent should stop

### Architecture (Implemented)
- Silero VAD for voice activity detection
- Gnani streaming STT for real-time Hindi/Hinglish transcription
- `BackchannelGate` lexical state machine for turn classification
- Event logging pipeline

### Evaluation Status
- **Official benchmark: NOT YET RUN**
- Corpus selection is in progress (see `docs/INDICVOICES_SELECTION_REPORT.md`)
- No results, metrics, charts, or failure analyses have been verified
- All benchmark parameters remain unfrozen pending corpus approval

---

*This document will be updated with accurate results after the official evaluation is complete.*
