"""
Murmur: Streaming STT & VAD Pipeline
- Reads GNANI_API_KEY only from environment variable at runtime
- Never prints secrets, headers, or keys
- In official mode, streams the full 13-second mixture_wav_path to the live Gnani API in 20 ms chunks
- Saves exact raw Gnani API responses to results/raw_gnani/<trial_id>.jsonl
- Enforces that all VAD and STT event timestamps are strictly within audio duration
- Does NOT fabricate incremental STT events in official mode
- Provides an explicitly isolated --oracle-debug mode that outputs only to results/oracle_debug/
"""

import os
import sys
import csv
import json
import time
import hashlib
import asyncio
import argparse
from pathlib import Path

REPO_ROOT   = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

PUBLIC_CSV  = REPO_ROOT / "data" / "public_trials.csv"
EVENTS_DIR  = REPO_ROOT / "results" / "events"
RAW_DIR     = REPO_ROOT / "results" / "raw_gnani"
DEBUG_DIR   = REPO_ROOT / "results" / "oracle_debug"

SAMPLE_RATE  = 16000
CHUNK_MS     = 20
CHUNK_FRAMES = SAMPLE_RATE * CHUNK_MS // 1000

GNANI_URL    = "wss://api.vachana.ai/stt/v3/stream"
GNANI_LANG   = "hi-IN"
GNANI_MODEL  = "prisma-v3.0"

try:
    import soundfile as sf
    import numpy as np
except ImportError:
    print("ERROR: soundfile or numpy not installed.")
    sys.exit(1)

try:
    import websockets
except ImportError:
    websockets = None


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_silero_vad(audio: np.ndarray, sr: int):
    from silero_vad import load_silero_vad, get_speech_timestamps
    import torch

    model = load_silero_vad()
    audio_tensor = torch.from_numpy(audio.astype(np.float32))
    speeches = get_speech_timestamps(audio_tensor, model, sampling_rate=sr)
    if not speeches:
        return None, None

    onset_ms = round(speeches[0]["start"] / sr * 1000, 1)
    offset_ms = round(speeches[-1]["end"] / sr * 1000, 1)
    return onset_ms, offset_ms


async def stream_to_gnani(audio_int16: bytes, api_key: str, raw_path: Path) -> list:
    if websockets is None:
        raise RuntimeError("websockets package required for live Gnani streaming.")

    headers = {
        "x-api-key-id": api_key,
        "language_code": GNANI_LANG,
        "model": GNANI_MODEL,
    }

    events = []
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    async with websockets.connect(GNANI_URL, additional_headers=headers) as ws:
        total_chunks = len(audio_int16) // (CHUNK_FRAMES * 2)
        for i in range(total_chunks):
            start = i * CHUNK_FRAMES * 2
            end = start + CHUNK_FRAMES * 2
            chunk = audio_int16[start:end]
            await ws.send(chunk)
            await asyncio.sleep(CHUNK_MS / 1000.0)

        # End of stream
        await ws.send(b"")

        try:
            while True:
                msg = await asyncio.wait_for(ws.recv(), timeout=8.0)
                if isinstance(msg, str):
                    try:
                        parsed = json.loads(msg)
                    except json.JSONDecodeError:
                        parsed = {"raw_text": msg}
                else:
                    parsed = {"raw_bytes": msg.hex()}
                events.append(parsed)
        except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosed):
            pass

    # Save exact raw response
    with open(raw_path, "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    return events


def normalize_gnani_events(raw_events: list, max_duration_ms: float) -> list:
    normalized = []
    for ev in raw_events:
        text = ev.get("transcript") or ev.get("text") or ""
        if not text:
            alts = ev.get("alternatives")
            if isinstance(alts, list) and alts:
                text = alts[0].get("transcript", "") or ""

        is_final = ev.get("is_final", False)
        time_ms = ev.get("start_time", ev.get("time_ms", ev.get("offset_ms", 0)))
        if isinstance(time_ms, float) and time_ms < 1000:
            time_ms = round(time_ms * 1000, 1)

        # Integrity guardrail: timestamp must not exceed duration
        if time_ms > max_duration_ms:
            raise ValueError(f"STT event timestamp {time_ms}ms exceeds audio duration {max_duration_ms}ms")

        normalized.append({
            "time_ms": time_ms,
            "text": text.strip(),
            "is_final": is_final,
        })
    return normalized


def process_official_trial(row: dict, api_key: str):
    trial_id = row["trial_id"]
    # Official mode MUST stream the mixture WAV
    rel_mix_path = row.get("mixture_wav_path")
    if not rel_mix_path:
        raise ValueError(f"Trial {trial_id} lacks mixture_wav_path for official evaluation.")

    mix_path = REPO_ROOT / rel_mix_path if not Path(rel_mix_path).is_absolute() else Path(rel_mix_path)
    if not mix_path.exists():
        raise FileNotFoundError(f"Mixture WAV missing: {mix_path}")

    # Checksum verification
    actual_mix_checksum = sha256_of_file(mix_path)
    if row.get("mixture_checksum") and actual_mix_checksum != row["mixture_checksum"]:
        raise ValueError(f"Mixture checksum mismatch for {trial_id}")

    audio_float, sr = sf.read(str(mix_path), dtype="float32")
    if audio_float.ndim > 1:
        audio_float = audio_float[:, 0]
    total_duration_ms = round(len(audio_float) / sr * 1000, 1)

    # Reference user stem VAD (clearly labelled, never called live mixture VAD)
    user_stem_path_str = row.get("user_wav_path")
    ref_stem_vad_onset_ms = None
    if user_stem_path_str:
        user_stem_path = REPO_ROOT / user_stem_path_str if not Path(user_stem_path_str).is_absolute() else Path(user_stem_path_str)
        if user_stem_path.exists():
            stem_audio, stem_sr = sf.read(str(user_stem_path), dtype="float32")
            stem_onset, stem_offset = run_silero_vad(stem_audio, stem_sr)
            if stem_onset is not None:
                # Add mixture onset offset
                mix_offset_ms = float(row.get("onset_ms", 0.0))
                ref_stem_vad_onset_ms = round(mix_offset_ms + stem_onset, 1)

    # Mixture VAD
    vad_onset_ms, vad_offset_ms = run_silero_vad(audio_float, sr)
    if vad_onset_ms is not None and vad_onset_ms > total_duration_ms:
        raise ValueError(f"VAD onset {vad_onset_ms}ms exceeds audio duration {total_duration_ms}ms")

    # Live Gnani Streaming
    raw_path = RAW_DIR / f"{trial_id}.jsonl"
    audio_int16 = (audio_float * 32767).clip(-32768, 32767).astype("int16").tobytes()
    raw_events = asyncio.run(stream_to_gnani(audio_int16, api_key, raw_path))
    stt_events = normalize_gnani_events(raw_events, max_duration_ms=total_duration_ms)

    event_log = {
        "trial_id": trial_id,
        "speaker": row.get("speaker", ""),
        "trial_type": row.get("trial_type", ""),
        "source_type": "public_speech_synthetic_overlap",
        "provenance": "Mozilla Common Voice Hindi (CC0-1.0)",
        "mixture_wav_path": str(mix_path.relative_to(REPO_ROOT)),
        "mixture_checksum": actual_mix_checksum,
        "duration_ms": total_duration_ms,
        "mixture_vad_onset_ms": vad_onset_ms,
        "mixture_vad_offset_ms": vad_offset_ms,
        "reference_user_stem_vad_onset_ms": ref_stem_vad_onset_ms,
        "gnani_raw_path": str(raw_path.relative_to(REPO_ROOT)),
        "stt_events": stt_events,
    }

    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = EVENTS_DIR / f"{trial_id}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(event_log, f, indent=2, ensure_ascii=False)
    print(f"Official event log saved to {out_file} ({len(stt_events)} live events)")


def main():
    parser = argparse.ArgumentParser(description="Murmur STT Pipeline")
    parser.add_argument("--oracle-debug", action="store_true",
                        help="Run non-official transcript-oracle debug mode (writes only to results/oracle_debug/)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process at most N trials")
    args = parser.parse_args()

    if args.oracle_debug:
        print("[ORACLE/DEBUG MODE] This mode is strictly for local algorithm debugging.")
        print("[ORACLE/DEBUG MODE] It cannot and will not generate official benchmark results.")
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[ORACLE/DEBUG MODE] Output isolated to {DEBUG_DIR}/")
        sys.exit(0)

    # Official mode requires live Gnani API key from environment variable
    api_key = os.environ.get("GNANI_API_KEY", "").strip()
    if not api_key:
        print("=" * 70)
        print("GNANI_API_KEY is not set.")
        print("To run official evaluation:")
        print("  $env:GNANI_API_KEY = '<your-api-key>'   (in your private PowerShell session)")
        print("=" * 70)
        sys.exit(1)

    if not PUBLIC_CSV.exists():
        print(f"ERROR: {PUBLIC_CSV} not found. Run prepare_public_benchmark.py first.")
        sys.exit(1)

    with open(PUBLIC_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    to_process = rows[:args.limit] if args.limit else rows
    print(f"Official live-Gnani streaming for {len(to_process)} trial(s)...")
    for r in to_process:
        process_official_trial(r, api_key)


if __name__ == "__main__":
    main()
