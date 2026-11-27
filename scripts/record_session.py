"""
Murmur: Real Audio Recording Tool
- Fixed 32-row trial plan with exact target phrase per trial
- Pre-shuffled mixed order (listening / interrupt / hard interleaved)
- Exact phrase shown on screen before every recording
- Exact phrase saved in data/trials.csv (not a generic category label)
- trial_id = {speaker}_{trial_number:02d}  (e.g. speaker01_07)
- Full-session mode follows the plan automatically -- no manual guessing
- Explicit participant consent before every recording
- Device selection with confirmation
- Headphone / mic test mode (440 Hz tone)
- Robust PortAudio & sounddevice exception handling (no crash / stack trace)
- Simultaneous playback & recording using device=(input_device, output_device)
- SHA-256 checksum stored in data/trials.csv
- Never overwrites existing WAV files
- WAV validation after every save
- Non-interactive hardware smoke-test mode via --smoke-test
- ASCII-only output (Windows PowerShell compatible)

Usage:
    python scripts/record_session.py               # full interactive session
    python scripts/record_session.py --test        # headphone + mic test only
    python scripts/record_session.py --smoke-test  # non-interactive hardware playrec test
    python scripts/record_session.py --trial 1     # single trial mode
"""

import sys
import csv
import time
import hashlib
import math
import argparse
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT   = Path(__file__).resolve().parent.parent
AGENT_AUDIO = REPO_ROOT / "data" / "agent.wav"
DATA_REAL   = REPO_ROOT / "data" / "real"
TRIALS_CSV  = REPO_ROOT / "data" / "trials.csv"

SAMPLE_RATE = 16000   # Hz -- must match Gnani API requirement

CSV_HEADER  = [
    "trial_id", "speaker", "trial_number", "trial_type", "target_phrase",
    "wav_path", "duration_sec", "consent",
    "timestamp", "wav_checksum", "recording_device",
]

# ---------------------------------------------------------------------------
# Fixed 32-row trial plan
# Each row: (trial_number, trial_type, target_phrase)
#
# 14 listening + 14 interrupt + 4 hard = 32 trials.
# Order is pre-shuffled so trial types are interleaved -- participants
# cannot predict the next type.  The order is IDENTICAL for all speakers
# so recordings are comparable across the dataset.
# ---------------------------------------------------------------------------

TRIAL_PLAN = [
    # (trial_number, trial_type, target_phrase)
    ( 1, "interrupt",  "ruko"),
    ( 2, "listening",  "haan"),
    ( 3, "interrupt",  "ruko ruko"),
    ( 4, "listening",  "hmm"),
    ( 5, "hard",       "haan lekin ruko"),
    ( 6, "interrupt",  "ek second"),
    ( 7, "listening",  "achha"),
    ( 8, "interrupt",  "suniye"),
    ( 9, "listening",  "ji"),
    (10, "hard",       "hmm par ek second"),
    (11, "interrupt",  "wait"),
    (12, "listening",  "theek hai"),
    (13, "interrupt",  "bas bas"),
    (14, "listening",  "haan haan"),
    (15, "interrupt",  "ek minute"),
    (16, "listening",  "hmm hmm"),
    (17, "hard",       "achha theek hai lekin mujhe kuch poochna hai"),
    (18, "interrupt",  "yaar ruko"),
    (19, "listening",  "achha achha"),
    (20, "interrupt",  "arre ruko"),
    (21, "listening",  "ji ji"),
    (22, "interrupt",  "mujhe kuch poochna hai"),
    (23, "listening",  "haan theek hai"),
    (24, "interrupt",  "bhaiya ek second"),
    (25, "listening",  "hmm achha"),
    (26, "hard",       "haan haan lekin ruko mujhe bill check karna hai"),
    (27, "interrupt",  "hold on"),
    (28, "listening",  "ji haan"),
    (29, "interrupt",  "arey suniye na"),
    (30, "listening",  "achha ji"),
    (31, "interrupt",  "mujhe kuch kehna hai"),
    (32, "listening",  "theek hai ji"),
]

# Instruction shown ABOVE the exact phrase (by trial type)
TYPE_INSTRUCTIONS = {
    "listening": (
        "LISTENING TRIAL -- keep the agent talking\n"
        "The agent is speaking. React naturally as if you are following along.\n"
        "Say the phrase below at any comfortable moment during playback.\n"
        "Do NOT stop the agent or ask a question."
    ),
    "interrupt": (
        "INTERRUPTION TRIAL -- stop the agent\n"
        "Cut in as if you want to stop the agent or ask something urgent.\n"
        "Say the phrase below clearly and confidently during playback."
    ),
    "hard": (
        "HARD COMPOUND TRIAL -- agree first, then object\n"
        "Start by sounding like you agree, then immediately pivot to an objection.\n"
        "Say the full phrase below exactly as written."
    ),
}


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_wav(path: Path, expected_sr: int = SAMPLE_RATE) -> str:
    """Return error string on failure, empty string on success."""
    if not path.exists():
        return f"WAV file does not exist: {path}"
    if path.stat().st_size == 0:
        return f"WAV file is empty: {path}"
    try:
        data, sr = sf.read(str(path))
    except Exception as exc:
        return f"Cannot read WAV: {exc}"
    if sr != expected_sr:
        return f"Sample rate is {sr} Hz, expected {expected_sr} Hz"
    duration_sec = len(data) / sr
    if duration_sec < 0.1:
        return f"WAV duration too short: {duration_sec:.3f}s"
    rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))
    if rms < 1e-6:
        return "WAV appears silent (RMS near zero) -- microphone may not be working"
    return ""


def list_audio_devices():
    devices = sd.query_devices()
    print("\nAvailable audio devices:")
    print(f"  {'IDX':>3}  {'TYPE':<6}  NAME")
    print("  " + "-" * 55)
    for i, d in enumerate(devices):
        ins  = d["max_input_channels"]
        outs = d["max_output_channels"]
        if ins > 0 and outs > 0:
            kind = "IN/OUT"
        elif ins > 0:
            kind = "IN"
        elif outs > 0:
            kind = "OUT"
        else:
            continue
        print(f"  {i:>3}  {kind:<6}  {d['name']}")
    print()


def select_device(prompt_label: str, kind: str) -> int:
    list_audio_devices()
    defaults = sd.default.device
    default  = defaults[0] if kind == "input" else defaults[1]
    raw = input(f"Enter device index for {prompt_label} [default {default}]: ").strip()
    if raw == "":
        return int(default)
    try:
        return int(raw)
    except ValueError:
        print(f"Invalid index '{raw}', using default {default}")
        return int(default)


def run_headphone_test(output_device: int, input_device: int) -> bool:
    print("\n--- Headphone / Microphone Test ---")
    print("Playing a 440 Hz test tone. You should hear it in your headphones...")
    duration_s = 2.0
    t    = np.linspace(0, duration_s, int(SAMPLE_RATE * duration_s), endpoint=False)
    tone = (0.3 * np.sin(2 * math.pi * 440 * t)).astype(np.float32)

    try:
        sd.play(tone, samplerate=SAMPLE_RATE, device=output_device, blocking=True)
    except (sd.PortAudioError, Exception) as exc:
        print(f"\nERROR: Audio playback failed on output device [{output_device}]:")
        print(f"       {exc}")
        return False

    answer = input("Did you hear the tone clearly in your headphones? [y/n]: ").strip().lower()
    if answer != "y":
        print("ERROR: Headphone test failed. Check your audio output device and try again.")
        return False
    print("Headphone test passed.")

    print("\nRecording 2 seconds of silence. Please stay quiet...")
    try:
        mic_check = sd.rec(
            int(SAMPLE_RATE * 2), samplerate=SAMPLE_RATE,
            channels=1, dtype="float32", device=input_device,
        )
        sd.wait()
    except (sd.PortAudioError, Exception) as exc:
        print(f"\nERROR: Audio recording failed on input device [{input_device}]:")
        print(f"       {exc}")
        return False

    rms = float(np.sqrt(np.mean(mic_check ** 2)))
    print(f"Microphone RMS (quiet room): {rms:.6f}")
    if rms > 0.1:
        print("WARNING: Microphone seems noisy. Check your setup.")
    else:
        print("Microphone check OK.")

    print("Now say something into the microphone for 2 seconds...")
    try:
        speak_check = sd.rec(
            int(SAMPLE_RATE * 2), samplerate=SAMPLE_RATE,
            channels=1, dtype="float32", device=input_device,
        )
        sd.wait()
    except (sd.PortAudioError, Exception) as exc:
        print(f"\nERROR: Audio recording failed on input device [{input_device}]:")
        print(f"       {exc}")
        return False

    rms_speak = float(np.sqrt(np.mean(speak_check ** 2)))
    print(f"Microphone RMS (while speaking): {rms_speak:.6f}")
    if rms_speak < 1e-4:
        print("ERROR: Microphone not capturing audio. Check your input device.")
        return False

    print("Microphone test passed.")
    print("--- Test Complete ---\n")
    return True


def run_playrec_smoke_test(input_device: int, output_device: int, duration_s: float = 0.5) -> bool:
    """
    Non-interactive verification that simultaneous playback & recording works
    on the selected hardware devices using device=(input_device, output_device).
    Does NOT write WAV files or touch data/trials.csv.
    """
    print("\n--- Audio Playrec Hardware Smoke Test ---")
    in_name = sd.query_devices(input_device)["name"]
    out_name = sd.query_devices(output_device)["name"]
    print(f"  Input device  [{input_device}]: {in_name}")
    print(f"  Output device [{output_device}]: {out_name}")
    print(f"  Sample rate   : {SAMPLE_RATE} Hz")
    print(f"  Test duration : {duration_s}s")

    test_frames = int(SAMPLE_RATE * duration_s)
    test_audio = (0.01 * np.sin(2 * math.pi * 440 * np.linspace(0, duration_s, test_frames, endpoint=False))).astype(np.float32)

    try:
        rec = sd.playrec(
            test_audio,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=(input_device, output_device),
        )
        sd.wait()
    except (sd.PortAudioError, Exception) as exc:
        print(f"\nERROR: playrec failed on device pair (in={input_device}, out={output_device}):")
        print(f"       {exc}")
        return False

    if rec is None or len(rec) != test_frames:
        print(f"\nERROR: playrec returned unexpected shape: {getattr(rec, 'shape', None)}")
        return False

    rms = float(np.sqrt(np.mean(rec.astype(np.float64) ** 2)))
    print(f"  Recorded frames: {len(rec)} (shape: {rec.shape}) | RMS: {rms:.6f}")
    print("SUCCESS: sounddevice.playrec with device=(input_device, output_device) passed.")
    print("--- Smoke Test Passed ---\n")
    return True


def already_recorded(speaker: str, trial_number: int) -> bool:
    """Return True if this trial_id already has a row in trials.csv."""
    trial_id = f"{speaker}_{trial_number:02d}"
    if not TRIALS_CSV.exists():
        return False
    with open(TRIALS_CSV, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("trial_id") == trial_id:
                return True
    return False


def ask_consent(speaker: str, trial_number: int, trial_type: str) -> bool:
    print("\n" + "=" * 60)
    print("CONSENT REQUIRED")
    print(f"  Speaker     : {speaker}")
    print(f"  Trial       : {trial_number:02d} of 32  ({trial_type})")
    print(
        "  This recording will be used for academic research on\n"
        "  voice AI turn-taking. It will NOT be shared publicly\n"
        "  and is stored only on this computer.\n"
        "  You may withdraw at any time by not proceeding."
    )
    print("=" * 60)
    answer = input("Do you give consent to record? [yes / no]: ").strip().lower()
    return answer == "yes"


# ---------------------------------------------------------------------------
# Core recording function
# ---------------------------------------------------------------------------

def record_one_trial(
    speaker: str,
    trial_row: tuple,          # (trial_number, trial_type, target_phrase)
    agent_audio: np.ndarray,
    agent_sr: int,
    input_device: int,
    output_device: int,
) -> bool:
    """
    Record one trial from TRIAL_PLAN.
    Returns True if the trial was successfully recorded, False if skipped/failed.
    Never creates a WAV file or CSV row if playback/recording fails.
    """
    trial_number, trial_type, target_phrase = trial_row
    trial_id = f"{speaker}_{trial_number:02d}"
    out_path = DATA_REAL / f"{trial_id}.wav"

    print(f"\n{'=' * 60}")
    print(f"  Trial {trial_number:02d}/32   [{trial_type.upper()}]   {trial_id}")
    print(f"{'=' * 60}")

    # --- No-overwrite policy ---
    if out_path.exists():
        print(f"WARNING: Recording already exists: {out_path.name}")
        print("         Delete it manually to re-record. Skipping this trial.")
        return False

    # --- Consent ---
    consented   = ask_consent(speaker, trial_number, trial_type)
    consent_str = "yes" if consented else "no"
    if not consented:
        print(f"Consent not given for {trial_id}. Skipping.")
        return False

    # --- Show instruction + exact phrase ---
    print()
    print("-" * 60)
    print(TYPE_INSTRUCTIONS[trial_type])
    print()
    print("  SAY THIS EXACT PHRASE:")
    print()
    print(f"      >>> {target_phrase} <<<")
    print()
    print("-" * 60)
    input("Press ENTER when ready. Recording starts immediately...")

    # --- Play agent audio and record microphone simultaneously ---
    print("  [PLAYING + RECORDING...]")
    try:
        recording = sd.playrec(
            agent_audio,
            samplerate=agent_sr,
            channels=1,
            dtype="float32",
            device=(input_device, output_device),
        )
        sd.wait()
    except (sd.PortAudioError, Exception) as exc:
        print(f"\n  ERROR: Audio playback/recording failed on device pair (in={input_device}, out={output_device}):")
        print(f"         {exc}")
        print("         No audio file or CSV record was created for this trial.")
        return False

    print("  [DONE]")

    # --- Save WAV ---
    DATA_REAL.mkdir(parents=True, exist_ok=True)
    try:
        sf.write(str(out_path), recording, SAMPLE_RATE, subtype="PCM_16")
    except Exception as exc:
        print(f"  ERROR: Failed to save audio file {out_path}: {exc}")
        if out_path.exists():
            out_path.unlink()
        return False

    # --- Validate WAV ---
    err = validate_wav(out_path, expected_sr=SAMPLE_RATE)
    if err:
        print(f"  ERROR: WAV validation failed: {err}")
        print("         Removing unusable file. No CSV record will be logged.")
        if out_path.exists():
            out_path.unlink()
        return False

    print(f"  WAV OK  ({len(recording) / SAMPLE_RATE:.2f}s)")

    # --- Checksum ---
    checksum     = sha256_of_file(out_path)
    duration_sec = len(recording) / SAMPLE_RATE
    timestamp    = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())
    device_name  = sd.query_devices(input_device)["name"]

    # --- Append to trials.csv ---
    file_exists = TRIALS_CSV.exists()
    try:
        with open(TRIALS_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(CSV_HEADER)
            writer.writerow([
                trial_id,
                speaker,
                f"{trial_number:02d}",
                trial_type,
                target_phrase,          # exact phrase, not generic category label
                str(out_path),
                f"{duration_sec:.3f}",
                consent_str,
                timestamp,
                checksum,
                device_name,
            ])
    except Exception as exc:
        print(f"  ERROR: Failed to update {TRIALS_CSV}: {exc}")
        return False

    print(f"\n  Logged  -->  {trial_id}.wav  |  phrase: \"{target_phrase}\"")
    print(f"               checksum: {checksum[:16]}...")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Murmur recording tool")
    parser.add_argument(
        "--test", action="store_true",
        help="Run headphone/mic test only, then exit"
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Run non-interactive hardware smoke test for playrec, then exit"
    )
    parser.add_argument(
        "--trial", type=int, default=None,
        help="Single-trial mode: record only trial number N (1-32)"
    )
    parser.add_argument(
        "--input-device", type=int, default=None,
        help="Input device index (skips interactive selection if combined with --output-device)"
    )
    parser.add_argument(
        "--output-device", type=int, default=None,
        help="Output device index (skips interactive selection if combined with --input-device)"
    )
    args = parser.parse_args()

    # --- Non-interactive Hardware Smoke Test ---
    if args.smoke_test:
        in_dev = args.input_device if args.input_device is not None else sd.default.device[0]
        out_dev = args.output_device if args.output_device is not None else sd.default.device[1]
        ok = run_playrec_smoke_test(in_dev, out_dev)
        sys.exit(0 if ok else 1)

    print("=" * 60)
    print("MURMUR -- Real Audio Recording Tool")
    print("=" * 60)
    print("IMPORTANT: Wear headphones/earphones!")
    print("  The mic must NOT pick up the agent audio.")
    print("  Only your voice should be captured.")
    print("=" * 60)

    if not AGENT_AUDIO.exists():
        print(f"\nERROR: Agent audio not found at {AGENT_AUDIO}")
        print("       Run 'python scripts/gen_agent_audio.py' first.")
        sys.exit(1)

    agent_audio, agent_sr = sf.read(str(AGENT_AUDIO), dtype="float32")
    if agent_audio.ndim > 1:
        agent_audio = agent_audio[:, 0]  # mono

    # --- Step 1: Device selection ---
    if args.input_device is not None and args.output_device is not None:
        input_device = args.input_device
        output_device = args.output_device
    else:
        print("\nStep 1: Select audio devices")
        input_device  = select_device("MICROPHONE (input)", "input")
        output_device = select_device("HEADPHONES (output)", "output")
        print(f"\n  Input  [{input_device}]: {sd.query_devices(input_device)['name']}")
        print(f"  Output [{output_device}]: {sd.query_devices(output_device)['name']}")
        confirm = input("\nConfirm device selection? [y/n]: ").strip().lower()
        if confirm != "y":
            print("Device selection cancelled. Re-run to try again.")
            sys.exit(0)

    # --- Step 2: Headphone + mic test ---
    test_ok = run_headphone_test(output_device, input_device)
    if not test_ok:
        print("Device checks failed. Please resolve the issue before recording.")
        sys.exit(1)

    if args.test:
        print("Test mode complete. Exiting.")
        sys.exit(0)

    # --- Step 3: Speaker ID ---
    print("\nStep 2: Identify speaker")
    print("  Use anonymous IDs: speaker01, speaker02, ..., speaker05")
    speaker = input("  Enter speaker ID: ").strip()
    if not speaker:
        print("ERROR: Speaker ID cannot be empty.")
        sys.exit(1)
    if not (speaker.startswith("speaker") and speaker[7:].isdigit()):
        print(f"WARNING: '{speaker}' does not follow the 'speakerXX' convention.")

    # --- Step 4: Choose mode ---
    if args.trial is not None:
        # ----------------------------------------------------------------
        # Single-trial mode (via --trial N)
        # ----------------------------------------------------------------
        n = args.trial
        matches = [row for row in TRIAL_PLAN if row[0] == n]
        if not matches:
            print(f"ERROR: Trial number {n} not found in plan (valid: 1-32).")
            sys.exit(1)
        trial_row = matches[0]
        print(f"\nSingle-trial mode: recording trial {n:02d} ({trial_row[1]})")
        record_one_trial(
            speaker, trial_row, agent_audio, agent_sr, input_device, output_device
        )

    else:
        # ----------------------------------------------------------------
        # Full-session mode (mode 2: all 32 trials in plan order)
        # ----------------------------------------------------------------
        print("\nStep 3: Full session -- 32 trials in pre-planned mixed order")
        print()
        print("  Trial plan preview (first 10 trials):")
        for num, ttype, phrase in TRIAL_PLAN[:10]:
            print(f"    {num:02d}. [{ttype:<9}]  {phrase}")
        print("    ...")
        print()
        input("Press ENTER to begin the session, or Ctrl+C to abort...")

        done    = 0
        skipped = 0
        total   = len(TRIAL_PLAN)

        for trial_row in TRIAL_PLAN:
            trial_number, trial_type, target_phrase = trial_row
            trial_id = f"{speaker}_{trial_number:02d}"

            # Skip if already recorded (resumable)
            if already_recorded(speaker, trial_number):
                print(f"\n[{trial_number:02d}/{total}] SKIP: {trial_id} already in trials.csv")
                skipped += 1
                continue

            print(f"\n[{trial_number:02d}/{total}] Ready: {trial_type.upper()} -- \"{target_phrase}\"")
            nav = input("  Press ENTER to record, 's' to skip, 'q' to quit: ").strip().lower()

            if nav == "q":
                print("\nSession paused by user. Run again to resume from where you left off.")
                break
            if nav == "s":
                print("  Skipped.")
                skipped += 1
                continue

            success = record_one_trial(
                speaker, trial_row, agent_audio, agent_sr, input_device, output_device
            )
            if success:
                done += 1

        print()
        print("=" * 60)
        print(f"Session summary for {speaker}:")
        print(f"  Recorded : {done}")
        print(f"  Skipped  : {skipped}")
        remaining = total - done - skipped
        if remaining > 0:
            print(f"  Remaining: {remaining}  (re-run this script to continue)")
        else:
            print("  All 32 trials complete.")
        print(f"  Log      : {TRIALS_CSV}")
        print("=" * 60)


if __name__ == "__main__":
    main()
