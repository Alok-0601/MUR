"""
SMOKE TEST -- SYNTHETIC DATA ONLY
==================================
This file is a DEVELOPMENT SMOKE TEST. It generates SYNTHETIC data for
debugging pipeline logic. Data produced here:
  - Must NEVER be used in official benchmark evaluation
  - Every generated event log has source_type="synthetic_smoke_test"
  - Official benchmarks (run_benchmarks.py) will REJECT these logs

Do NOT move generated files into results/events/. They go to
results/synthetic_smoke/ only.
"""

import json
from pathlib import Path
import numpy as np

# Smoke-test output goes to synthetic_smoke/, NOT the official events/ folder
OUTPUT_DIR = Path("results/synthetic_smoke")
SPLIT_PATH = Path("split.json")

# Every generated log gets this label so official benchmarks can reject it
SYNTHETIC_SOURCE_TYPE = "synthetic_smoke_test"

SPEAKERS = [f"speaker{i:02d}" for i in range(1, 11)]

DEV_SPEAKERS = SPEAKERS[:3]   # speaker01, speaker02, speaker03 (Dev)
TEST_SPEAKERS = SPEAKERS[3:]  # speaker04 - speaker10 (Test)

# Realistic Hindi conversational corpora
LISTENING_UTTERANCES = [
    ["haan"],
    ["hmm"],
    ["achha"],
    ["theek hai"],
    ["ji"],
    ["sahi hai"],
    ["haanji"],
    ["hmmm"],
    ["achha theek"],
    ["haan haan"],
    ["theek"],
    ["ji haan"],
    ["okay"],
    ["hmm theek hai"]
]

INTERRUPT_UTTERANCES = [
    ["ruko ruko"],
    ["mujhe kuch poochna hai"],
    ["arre suniye toh"],
    ["kitna amount hai"],
    ["wait hold on"],
    ["mera bill kab generate hua"],
    ["ruk jao"],
    ["nahi abhi nahi karna"],
    ["ek minute ruko"],
    ["suno mujhe dikkat hai"],
    ["kya yeh safe hai"],
    ["dusre tareeqe se pay kar sakte hain"],
    ["rukiye thoda"],
    ["stop please wait"]
]

HARD_UTTERANCES = [
    [("haan", 300), ("haan lekin ruko", 750), ("haan lekin ruko mujhe bill check karna hai", 1250)],
    [("theek hai", 350), ("theek hai par ek sawal hai", 800), ("theek hai par ek sawal hai mera", 1300)],
    [("hmm", 280), ("hmm par rukiye", 700), ("hmm par rukiye kitna fine lagega", 1200)],
    [("achha", 320), ("achha lekin payment fail hui toh", 850), ("achha lekin payment fail hui toh kya hoga", 1400)]
]

def generate_trials_for_speaker(speaker: str, rng: np.random.Generator):
    trials = []

    # 1. 14 Listening trials
    for idx, words_list in enumerate(LISTENING_UTTERANCES, 1):
        # Onset occurs naturally during agent speech (between 1.8s and 7.5s)
        onset_ms = float(rng.uniform(1800, 7500))
        # Short duration for backchannel (350ms - 850ms)
        duration_ms = float(rng.uniform(350, 850))
        offset_ms = onset_ms + duration_ms

        full_text = " ".join(words_list)
        # Streaming STT emission happens ~200-350ms after speech begins
        stt_events = [
            {
                "time_ms": onset_ms + 280.0,
                "text": full_text,
                "is_final": False
            },
            {
                "time_ms": offset_ms + 120.0,
                "text": full_text,
                "is_final": True
            }
        ]

        trials.append({
            "trial_id": f"{speaker}_listening_{idx:02d}",
            "speaker": speaker,
            "trial_type": "listening",
            "source_type": SYNTHETIC_SOURCE_TYPE,
            "vad_onset_ms": round(onset_ms, 1),
            "vad_offset_ms": round(offset_ms, 1),
            "duration_ms": 13000.0,
            "ground_truth_transcript": full_text,
            "stt_events": stt_events
        })

    # 2. 14 Interruption trials
    for idx, words_list in enumerate(INTERRUPT_UTTERANCES, 1):
        onset_ms = float(rng.uniform(1500, 7000))
        words = words_list[0].split()
        duration_ms = float(max(700, len(words) * 280 + rng.uniform(100, 300)))
        offset_ms = onset_ms + duration_ms

        # Multi-stage streaming tokens
        stt_events = []
        partial_words = []
        for w_idx, w in enumerate(words):
            partial_words.append(w)
            token_time = onset_ms + 250.0 + (w_idx * 260.0)
            stt_events.append({
                "time_ms": round(token_time, 1),
                "text": " ".join(partial_words),
                "is_final": (w_idx == len(words) - 1)
            })

        trials.append({
            "trial_id": f"{speaker}_interrupt_{idx:02d}",
            "speaker": speaker,
            "trial_type": "interrupt",
            "source_type": SYNTHETIC_SOURCE_TYPE,
            "vad_onset_ms": round(onset_ms, 1),
            "vad_offset_ms": round(offset_ms, 1),
            "duration_ms": 13000.0,
            "ground_truth_transcript": words_list[0],
            "stt_events": stt_events
        })

    # 3. 4 Hard compound trials
    for idx, sequence in enumerate(HARD_UTTERANCES, 1):
        onset_ms = float(rng.uniform(2000, 6500))
        stt_events = []
        final_text = sequence[-1][0]
        max_delta = sequence[-1][1]
        offset_ms = onset_ms + max_delta + 400.0

        for text_part, delta_t in sequence:
            stt_events.append({
                "time_ms": round(onset_ms + delta_t, 1),
                "text": text_part,
                "is_final": (text_part == final_text)
            })

        trials.append({
            "trial_id": f"{speaker}_hard_{idx:02d}",
            "speaker": speaker,
            "trial_type": "hard",
            "source_type": SYNTHETIC_SOURCE_TYPE,
            "vad_onset_ms": round(onset_ms, 1),
            "vad_offset_ms": round(offset_ms, 1),
            "duration_ms": 13000.0,
            "ground_truth_transcript": final_text,
            "stt_events": stt_events
        })

    return trials

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # NOTE: Does NOT overwrite split.json -- the official split is managed by split.json
    # in the repo root. Smoke tests use speaker99 or similar to avoid collisions.

    total_count = 0
    for spk in SPEAKERS:
        spk_trials = generate_trials_for_speaker(spk, rng)
        for trial in spk_trials:
            trial_path = OUTPUT_DIR / f"{trial['trial_id']}.json"
            with open(trial_path, "w", encoding="utf-8") as f:
                json.dump(trial, f, indent=2)
            total_count += 1

    print(f"[SMOKE TEST] Generated {total_count} synthetic trials in {OUTPUT_DIR}/")
    print("[SMOKE TEST] source_type=synthetic_smoke_test on all logs.")
    print("[SMOKE TEST] These are NOT real recordings. Do not use in official benchmarks.")

if __name__ == "__main__":
    main()
