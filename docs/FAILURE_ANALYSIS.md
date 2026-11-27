# Murmur – Failure Mode Analysis (PENDING EVALUATION)

> [!IMPORTANT]
> **No official evaluation has been run yet.** This document previously contained
> fabricated failure-mode descriptions presented as if they were observed experimental
> results. Those sections have been removed.
>
> Do not treat any content in this document as an observed finding until an
> official evaluation has been completed and this document is updated with
> authenticated results.

---

## Purpose

This document will record failure modes and edge cases observed during the official
BackchannelGate evaluation, once the benchmark pipeline is built and authenticated
audio data has been approved.

## Anticipated Analysis Dimensions

When evaluation runs, failure analysis will cover:

1. **False stops on passive backchannels** – cases where the agent stopped speaking
   during a listening token (haan, ji, achha, hmm).
2. **Missed stops on genuine interruptions** – cases where the agent did not stop
   during a barge-in or objection.
3. **Lexical ambiguity failures** – tokens that appear on both the backchannel
   and interruption lists depending on prosody.
4. **VAD onset failures** – cases where quiet or whispery speech was missed by VAD.
5. **Watchdog timeout false stops** – cases where prolonged but passive vocalisation
   triggered the overlap watchdog.

## Status

| Section | Status |
|---------|--------|
| Official evaluation run | ❌ Not yet |
| Verified failure examples | ❌ None |
| Latency measurements | ❌ Not measured |
| Speaker-disjoint test results | ❌ Not yet |

---

*This document will be populated with authentic, verified findings after official evaluation.*
