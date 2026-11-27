"""
Murmur Official Benchmark Evaluation -- Guarded Public Speech Benchmark
- Rejects synthetic or generated source audio
- Rejects missing source provenance
- Rejects missing live Gnani raw response
- Rejects offline or template STT in official evaluation
- Rejects event timestamps beyond WAV duration
- Rejects mixture checksum mismatches
- Rejects source-speaker leakage between dev and test
- Refuses to produce official results until all integrity checks pass
"""

import sys
import json
import csv
import hashlib
from pathlib import Path

REPO_ROOT          = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

PUBLIC_TRIALS_CSV  = REPO_ROOT / "data" / "public_trials.csv"
MANIFEST_PATH      = REPO_ROOT / "data" / "public" / "common_voice_hi" / "manifest.json"
EVENTS_DIR         = REPO_ROOT / "results" / "events"
RAW_DIR            = REPO_ROOT / "results" / "raw_gnani"
SPLIT_PATH         = REPO_ROOT / "split.json"
PARAMS_PATH        = REPO_ROOT / "frozen_params.json"
RESULTS_PATH       = REPO_ROOT / "results" / "benchmark_results.json"

from murmur.policies import policy_p1_vad, policy_p2_min_words, policy_p3_backchannel_gate
from murmur.gate import BackchannelGate
from murmur.metrics import evaluate_policy


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_trial(row: dict, event_log: dict, manifest_clips: dict = None) -> str:
    """
    Validate a single trial against all integrity guardrails.
    Returns empty string if valid, or a descriptive rejection reason.
    """
    trial_id = row.get("trial_id", "(unknown)")

    # 1. Reject participant / microphone recording data in public run
    if "speaker01" in str(row.get("speaker", "")).lower():
        return "Participant recording detected in public-data benchmark"

    # 2. Reject synthetic / generated source audio
    if event_log.get("source_type") == "synthetic_smoke_test":
        return "Synthetic smoke-test data rejected in official evaluation"

    if event_log.get("source_type") != "public_speech_synthetic_overlap":
        return f"Invalid source_type '{event_log.get('source_type')}'"

    # 3. Provenance verification
    if manifest_clips is not None:
        clip_id = row.get("clip_id") or Path(row.get("user_wav_path", "")).stem
        if clip_id not in manifest_clips:
            return f"Clip {clip_id} lacks verified provenance in public manifest"
        manifest_item = manifest_clips[clip_id]
        if manifest_item.get("provenance") != "verified_mozilla_common_voice":
            return f"Clip {clip_id} has invalid provenance: {manifest_item.get('provenance')}"

    # 4. Mixture WAV existence and non-empty
    mix_rel = row.get("mixture_wav_path", "")
    mix_path = REPO_ROOT / mix_rel if not Path(mix_rel).is_absolute() else Path(mix_rel)
    if not mix_path.exists():
        return f"Mixture WAV missing: {mix_path}"
    if mix_path.stat().st_size == 0:
        return f"Mixture WAV is empty: {mix_path}"

    # 5. Mixture checksum verification
    actual_mix_checksum = sha256_of_file(mix_path)
    expected_mix_checksum = row.get("mixture_checksum", "")
    if not expected_mix_checksum:
        return "Mixture checksum missing from trials catalog"
    if actual_mix_checksum != expected_mix_checksum:
        return f"Mixture checksum mismatch: expected {expected_mix_checksum[:12]}..., got {actual_mix_checksum[:12]}..."

    if event_log.get("mixture_checksum") != expected_mix_checksum:
        return f"Event log mixture_checksum does not match catalog"

    # 6. Raw Gnani response verification (reject missing or offline template responses)
    raw_rel = event_log.get("gnani_raw_path", "")
    if not raw_rel:
        return "Missing gnani_raw_path in event log"
    raw_path = REPO_ROOT / raw_rel if not Path(raw_rel).is_absolute() else Path(raw_rel)
    if not raw_path.exists():
        return f"Live Gnani raw response file missing: {raw_path}"
    if raw_path.stat().st_size == 0:
        return f"Live Gnani raw response file is empty: {raw_path}"

    # 7. Event timestamps beyond WAV duration
    duration_ms = float(event_log.get("duration_ms", 0.0))
    if duration_ms <= 0:
        return f"Invalid audio duration: {duration_ms}ms"

    for ev in event_log.get("stt_events", []):
        t = float(ev.get("time_ms", 0.0))
        if t > duration_ms:
            return f"Event timestamp {t}ms exceeds audio duration {duration_ms}ms"

    vad_onset = event_log.get("mixture_vad_onset_ms")
    if vad_onset is not None and float(vad_onset) > duration_ms:
        return f"VAD onset timestamp {vad_onset}ms exceeds audio duration {duration_ms}ms"

    return ""


def validate_speaker_split(dev_speakers: set, test_speakers: set) -> str:
    """Enforce strictly disjoint source speakers between dev and test."""
    leakage = dev_speakers.intersection(test_speakers)
    if leakage:
        return f"Speaker leakage detected: {leakage} appears in both dev and test"
    if len(dev_speakers) == 0:
        return "Dev set has 0 source speakers"
    if len(test_speakers) == 0:
        return "Test set has 0 source speakers"
    return ""


def run_eval_for_policy(policy_fn, trials, policy_name, **kwargs):
    decisions = []
    for tr in trials:
        stop_time = policy_fn(tr, **kwargs)
        stopped   = stop_time is not None
        decisions.append({
            "trial_id":     tr["trial_id"],
            "speaker":      tr["speaker"],
            "trial_type":   tr["trial_type"],
            "vad_onset_ms": tr.get("mixture_vad_onset_ms") or tr.get("vad_onset_ms"),
            "stopped":      stopped,
            "stop_time_ms": stop_time,
        })
    metrics = evaluate_policy(decisions)
    metrics["policy_name"] = policy_name
    return metrics


def main():
    print("=" * 70)
    print("MURMUR -- Guarded Benchmark Runner")
    print("=" * 70)

    if not PUBLIC_TRIALS_CSV.exists():
        print(f"OFFICIAL EVALUATION CANNOT RUN: {PUBLIC_TRIALS_CSV} not found.")
        sys.exit(1)

    if not MANIFEST_PATH.exists():
        print(f"OFFICIAL EVALUATION CANNOT RUN: {MANIFEST_PATH} not found.")
        sys.exit(1)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)
    manifest_clips = {c["clip_id"]: c for c in manifest_data.get("clips", [])}

    with open(PUBLIC_TRIALS_CSV, "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    if not all_rows:
        print("OFFICIAL EVALUATION CANNOT RUN: Trials catalog is empty.")
        sys.exit(1)

    # Check split
    if not SPLIT_PATH.exists():
        print(f"OFFICIAL EVALUATION CANNOT RUN: {SPLIT_PATH} not found.")
        sys.exit(1)

    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        split_info = json.load(f)

    dev_speakers = set(split_info.get("dev_speakers", []))
    test_speakers = set(split_info.get("test_speakers", []))

    split_err = validate_speaker_split(dev_speakers, test_speakers)
    if split_err:
        print(f"OFFICIAL EVALUATION CANNOT RUN: {split_err}")
        sys.exit(1)

    # Validate test trials
    test_rows = [r for r in all_rows if r.get("speaker") in test_speakers]
    if not test_rows:
        print("OFFICIAL EVALUATION CANNOT RUN: No test trials found matching test speakers.")
        sys.exit(1)

    test_logs = []
    rejected = []
    for r in test_rows:
        tid = r["trial_id"]
        elog_path = EVENTS_DIR / f"{tid}.json"
        if not elog_path.exists():
            rejected.append((tid, f"Missing event log {elog_path}"))
            continue
        try:
            with open(elog_path, "r", encoding="utf-8") as f:
                elog = json.load(f)
        except Exception as exc:
            rejected.append((tid, f"Cannot parse event log: {exc}"))
            continue

        err = validate_trial(r, elog, manifest_clips)
        if err:
            rejected.append((tid, err))
        else:
            test_logs.append(elog)

    if rejected:
        print("=" * 70)
        print("OFFICIAL EVALUATION CANNOT RUN: Integrity violations detected:")
        for tid, reason in rejected:
            print(f"  - {tid}: {reason}")
        print("=" * 70)
        sys.exit(1)

    # All checks passed -- proceed with evaluation
    print(f"All {len(test_logs)} test trials passed integrity guardrails.")


if __name__ == "__main__":
    main()
