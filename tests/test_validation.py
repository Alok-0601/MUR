"""
Comprehensive Integrity & Guardrail Tests for Murmur Public Benchmark
Tests fail for:
1. Generated audio labelled as public
2. Missing provenance
3. Missing live Gnani raw response
4. Offline / template STT used in official mode
5. Event timestamps beyond WAV duration
6. Mixture checksum mismatch
7. Speaker leakage between dev and test
8. Participant recordings remaining in a public-data-only run
"""

import sys
import json
import hashlib
from pathlib import Path

import pytest
import soundfile as sf
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_benchmarks import validate_trial, validate_speaker_split


def make_valid_fixtures(tmp_path):
    """Helper creating a minimal valid public trial, event log, and manifest entry."""
    mix_file = tmp_path / "data" / "public_mixtures" / "mix_pub_01.wav"
    mix_file.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(mix_file), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
    mix_checksum = hashlib.sha256(mix_file.read_bytes()).hexdigest()

    raw_file = tmp_path / "results" / "raw_gnani" / "pub_01.jsonl"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_file.write_text('{"transcript": "ruko", "is_final": true, "start_time": 500}\n')

    row = {
        "trial_id": "pub_01",
        "clip_id": "cv_hi_test",
        "speaker": "cv_speaker_17",
        "trial_type": "interrupt",
        "mixture_wav_path": str(mix_file.relative_to(tmp_path)),
        "mixture_checksum": mix_checksum,
        "source_type": "public_speech_synthetic_overlap",
    }

    event_log = {
        "trial_id": "pub_01",
        "speaker": "cv_speaker_17",
        "trial_type": "interrupt",
        "source_type": "public_speech_synthetic_overlap",
        "mixture_checksum": mix_checksum,
        "duration_ms": 1000.0,
        "mixture_vad_onset_ms": 200.0,
        "gnani_raw_path": str(raw_file.relative_to(tmp_path)),
        "stt_events": [{"time_ms": 500.0, "text": "ruko", "is_final": True}],
    }

    manifest = {
        "cv_hi_test": {
            "clip_id": "cv_hi_test",
            "provenance": "verified_mozilla_common_voice",
            "license": "CC0-1.0",
        }
    }

    return row, event_log, manifest, mix_file, raw_file


class TestPublicBenchmarkGuardrails:

    def test_guardrail_1_generated_audio_labelled_as_public_fails(self, tmp_path, monkeypatch):
        """Guardrail 1: Reject synthetic smoke test or non-public audio."""
        monkeypatch.setattr("run_benchmarks.REPO_ROOT", tmp_path)
        row, elog, manifest, _, _ = make_valid_fixtures(tmp_path)

        elog["source_type"] = "synthetic_smoke_test"
        err = validate_trial(row, elog, manifest)
        assert err != "", "Expected rejection of synthetic_smoke_test"
        assert "synthetic" in err.lower()

    def test_guardrail_2_missing_provenance_fails(self, tmp_path, monkeypatch):
        """Guardrail 2: Reject clips with missing or unverified provenance in manifest."""
        monkeypatch.setattr("run_benchmarks.REPO_ROOT", tmp_path)
        row, elog, manifest, _, _ = make_valid_fixtures(tmp_path)

        # Clip not in manifest
        empty_manifest = {}
        err = validate_trial(row, elog, empty_manifest)
        assert err != ""
        assert "provenance" in err.lower()

        # Clip in manifest but marked synthetic
        fake_manifest = {"cv_hi_test": {"provenance": "tts_synthesized"}}
        err2 = validate_trial(row, elog, fake_manifest)
        assert err2 != ""
        assert "provenance" in err2.lower()

    def test_guardrail_3_missing_live_gnani_raw_response_fails(self, tmp_path, monkeypatch):
        """Guardrail 3: Reject trials when live Gnani raw response file is missing."""
        monkeypatch.setattr("run_benchmarks.REPO_ROOT", tmp_path)
        row, elog, manifest, _, raw_file = make_valid_fixtures(tmp_path)

        raw_file.unlink() # remove response file
        err = validate_trial(row, elog, manifest)
        assert err != ""
        assert "raw response" in err.lower() or "missing" in err.lower()

    def test_guardrail_4_offline_template_stt_fails_when_raw_response_empty(self, tmp_path, monkeypatch):
        """Guardrail 4: Reject trials when raw response file is empty / placeholder."""
        monkeypatch.setattr("run_benchmarks.REPO_ROOT", tmp_path)
        row, elog, manifest, _, raw_file = make_valid_fixtures(tmp_path)

        raw_file.write_text("") # empty file
        err = validate_trial(row, elog, manifest)
        assert err != ""
        assert "empty" in err.lower()

    def test_guardrail_5_event_timestamps_beyond_wav_duration_fails(self, tmp_path, monkeypatch):
        """Guardrail 5: Reject event logs with timestamps exceeding audio duration."""
        monkeypatch.setattr("run_benchmarks.REPO_ROOT", tmp_path)
        row, elog, manifest, _, _ = make_valid_fixtures(tmp_path)

        # Audio is 1000ms, event is at 1500ms
        elog["stt_events"].append({"time_ms": 1500.0, "text": "extra", "is_final": True})
        err = validate_trial(row, elog, manifest)
        assert err != ""
        assert "exceeds audio duration" in err.lower()

        # VAD onset beyond duration
        elog["stt_events"] = [{"time_ms": 500.0, "text": "ok", "is_final": True}]
        elog["mixture_vad_onset_ms"] = 1200.0
        err2 = validate_trial(row, elog, manifest)
        assert err2 != ""
        assert "exceeds audio duration" in err2.lower()

    def test_guardrail_6_mixture_checksum_mismatch_fails(self, tmp_path, monkeypatch):
        """Guardrail 6: Reject when mixture checksum does not match catalog."""
        monkeypatch.setattr("run_benchmarks.REPO_ROOT", tmp_path)
        row, elog, manifest, _, _ = make_valid_fixtures(tmp_path)

        row["mixture_checksum"] = "tampered_checksum" * 4
        err = validate_trial(row, elog, manifest)
        assert err != ""
        assert "checksum mismatch" in err.lower()

    def test_guardrail_7_speaker_leakage_between_dev_and_test_fails(self):
        """Guardrail 7: Reject when source speaker occurs in both dev and test."""
        dev = {"cv_speaker_16", "cv_speaker_18"}
        test = {"cv_speaker_16", "cv_speaker_17"} # cv_speaker_16 in both!
        err = validate_speaker_split(dev, test)
        assert err != ""
        assert "leakage" in err.lower()

        # Disjoint passes
        disjoint_err = validate_speaker_split({"cv_speaker_16"}, {"cv_speaker_17"})
        assert disjoint_err == ""

    def test_guardrail_8_participant_recordings_in_public_benchmark_fails(self, tmp_path, monkeypatch):
        """Guardrail 8: Reject participant recordings in public-data run."""
        monkeypatch.setattr("run_benchmarks.REPO_ROOT", tmp_path)
        row, elog, manifest, _, _ = make_valid_fixtures(tmp_path)

        row["speaker"] = "speaker01" # participant ID!
        err = validate_trial(row, elog, manifest)
        assert err != ""
        assert "participant" in err.lower() or "speaker01" in err.lower()
