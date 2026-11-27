"""
Unit tests for scripts/record_session.py
Tests:
- sounddevice.playrec is called with device=(input_device, output_device)
- Exception handling for PortAudioError and other exceptions
- No WAV file or CSV row is created when playrec fails
- Non-interactive hardware smoke-test function run_playrec_smoke_test
"""

import sys
import io
import csv
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
import numpy as np
import sounddevice as sd

# Setup paths
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import record_session


class TestRecordingCall:

    def test_playrec_receives_device_tuple(self, tmp_path, monkeypatch):
        """Verify sd.playrec is called with device=(input_device, output_device)."""
        monkeypatch.setattr(record_session, "DATA_REAL", tmp_path / "real")
        monkeypatch.setattr(record_session, "TRIALS_CSV", tmp_path / "trials.csv")
        monkeypatch.setattr(record_session, "ask_consent", lambda *args: True)
        monkeypatch.setattr("builtins.input", lambda *args: "")

        mock_playrec = MagicMock()
        mock_wait = MagicMock()
        # Return 1 second of dummy float32 audio
        sample_rate = 16000
        dummy_audio = np.ones((sample_rate, 1), dtype=np.float32) * 0.05
        mock_playrec.return_value = dummy_audio

        monkeypatch.setattr(sd, "playrec", mock_playrec)
        monkeypatch.setattr(sd, "wait", mock_wait)

        agent_audio = np.zeros(sample_rate, dtype=np.float32)
        trial_row = (1, "interrupt", "ruko")

        in_dev, out_dev = 1, 4
        success = record_session.record_one_trial(
            speaker="speaker_test",
            trial_row=trial_row,
            agent_audio=agent_audio,
            agent_sr=sample_rate,
            input_device=in_dev,
            output_device=out_dev,
        )

        assert success is True
        mock_playrec.assert_called_once()
        _, kwargs = mock_playrec.call_args
        assert kwargs.get("device") == (in_dev, out_dev)
        assert "input_device" not in kwargs
        assert "output_device" not in kwargs

        # Verify WAV was created and CSV was written
        wav_path = tmp_path / "real" / "speaker_test_01.wav"
        assert wav_path.exists()
        assert (tmp_path / "trials.csv").exists()

    def test_playrec_portaudio_error_creates_no_wav_or_csv(self, tmp_path, monkeypatch):
        """When sd.playrec raises PortAudioError, return False and do not create WAV or CSV."""
        real_dir = tmp_path / "real"
        csv_file = tmp_path / "trials.csv"
        monkeypatch.setattr(record_session, "DATA_REAL", real_dir)
        monkeypatch.setattr(record_session, "TRIALS_CSV", csv_file)
        monkeypatch.setattr(record_session, "ask_consent", lambda *args: True)
        monkeypatch.setattr("builtins.input", lambda *args: "")

        def failing_playrec(*args, **kwargs):
            raise sd.PortAudioError("Error opening input/output stream: Device unavailable [PaErrorCode -9996]")

        monkeypatch.setattr(sd, "playrec", failing_playrec)

        trial_row = (2, "listening", "haan")
        agent_audio = np.zeros(16000, dtype=np.float32)

        success = record_session.record_one_trial(
            speaker="speaker_test",
            trial_row=trial_row,
            agent_audio=agent_audio,
            agent_sr=16000,
            input_device=99,
            output_device=98,
        )

        assert success is False
        # Verify NO WAV file exists
        assert not (real_dir / "speaker_test_02.wav").exists()
        # Verify NO CSV was written
        assert not csv_file.exists()

    def test_playrec_type_error_caught_cleanly(self, tmp_path, monkeypatch):
        """When playrec raises any Exception/TypeError, it is caught without crashing."""
        real_dir = tmp_path / "real"
        csv_file = tmp_path / "trials.csv"
        monkeypatch.setattr(record_session, "DATA_REAL", real_dir)
        monkeypatch.setattr(record_session, "TRIALS_CSV", csv_file)
        monkeypatch.setattr(record_session, "ask_consent", lambda *args: True)
        monkeypatch.setattr("builtins.input", lambda *args: "")

        def bad_playrec(*args, **kwargs):
            raise TypeError("Stream.__init__() got an unexpected keyword argument 'input_device'")

        monkeypatch.setattr(sd, "playrec", bad_playrec)

        trial_row = (3, "interrupt", "ruko ruko")
        agent_audio = np.zeros(16000, dtype=np.float32)

        success = record_session.record_one_trial(
            speaker="speaker_test",
            trial_row=trial_row,
            agent_audio=agent_audio,
            agent_sr=16000,
            input_device=1,
            output_device=4,
        )

        assert success is False
        assert not (real_dir / "speaker_test_03.wav").exists()
        assert not csv_file.exists()


class TestSmokeTestFunction:

    def test_smoke_test_with_mocked_success(self, monkeypatch):
        mock_playrec = MagicMock()
        mock_wait = MagicMock()
        test_frames = int(16000 * 0.1)
        mock_playrec.return_value = np.zeros((test_frames, 1), dtype=np.float32)

        monkeypatch.setattr(sd, "playrec", mock_playrec)
        monkeypatch.setattr(sd, "wait", mock_wait)
        monkeypatch.setattr(sd, "query_devices", lambda idx: {"name": f"Dummy Device {idx}"})

        ok = record_session.run_playrec_smoke_test(input_device=1, output_device=4, duration_s=0.1)
        assert ok is True
        mock_playrec.assert_called_once()
        _, kwargs = mock_playrec.call_args
        assert kwargs["device"] == (1, 4)

    def test_smoke_test_with_mocked_failure(self, monkeypatch):
        def failing_playrec(*args, **kwargs):
            raise sd.PortAudioError("Mocked hardware error")

        monkeypatch.setattr(sd, "playrec", failing_playrec)
        monkeypatch.setattr(sd, "query_devices", lambda idx: {"name": f"Dummy Device {idx}"})

        ok = record_session.run_playrec_smoke_test(input_device=1, output_device=4, duration_s=0.1)
        assert ok is False
