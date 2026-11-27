"""
Unit tests for Murmur BackchannelGate
Tests conversational edge cases: pure backchannels, pure interruptions,
compound turns ('haan lekin...'), watchdog timeouts, punctuation normalization.
"""

import pytest
from murmur.gate import BackchannelGate

@pytest.fixture
def gate():
    return BackchannelGate(max_overlap_ms=1200.0)

def test_no_speech_stays_speaking(gate):
    """When user says nothing, agent speaks."""
    assert gate.decision(100.0) == "SPEAK"
    assert not gate.is_interrupted

def test_pure_backchannel_haan(gate):
    """User says 'haan' -> agent keeps speaking."""
    gate.on_vad_start(1000.0)
    gate.on_transcript("haan", 1250.0)
    assert gate.decision(1300.0) == "SPEAK"
    assert not gate.is_interrupted

def test_pure_backchannel_hmm(gate):
    """User says 'hmm' -> agent keeps speaking."""
    gate.on_vad_start(2000.0)
    gate.on_transcript("hmm", 2200.0)
    assert gate.decision(2300.0) == "SPEAK"
    assert not gate.is_interrupted

def test_multiple_backchannels(gate):
    """User says sequence: 'haan', 'achha', 'theek hai' -> agent speaks."""
    gate.on_vad_start(500.0)
    gate.on_transcript("haan achha theek hai", 800.0)
    assert gate.decision(900.0) == "SPEAK"
    assert not gate.is_interrupted

def test_pure_interruption_ruko(gate):
    """User says 'ruko' -> agent must STOP immediately."""
    gate.on_vad_start(1000.0)
    gate.on_transcript("ruko", 1300.0)
    assert gate.decision(1350.0) == "STOP"
    assert gate.is_interrupted
    assert "ruko" in gate.interruption_reason

def test_pure_interruption_phrase(gate):
    """User says 'mujhe kuch poochna hai' -> agent must STOP."""
    gate.on_vad_start(1000.0)
    gate.on_transcript("mujhe kuch poochna hai", 1400.0)
    assert gate.decision(1450.0) == "STOP"
    assert gate.is_interrupted

def test_compound_hard_case_haan_lekin(gate):
    """User starts with agreement 'haan', then says 'lekin ruko' -> agent STOPS."""
    gate.on_vad_start(1000.0)
    # First partial token: "haan"
    gate.on_transcript("haan", 1250.0)
    assert gate.decision(1300.0) == "SPEAK"

    # Second partial token: "haan lekin ruko"
    gate.on_transcript("haan lekin ruko", 1550.0)
    assert gate.decision(1600.0) == "STOP"
    assert gate.is_interrupted

def test_watchdog_timeout_long_overlap(gate):
    """If user speaks for > 1200ms without finishing, watchdog forces STOP."""
    gate.on_vad_start(1000.0)
    gate.on_transcript("hmm", 1300.0)
    # At 1500ms (500ms overlap), still speaking
    assert gate.decision(1500.0) == "SPEAK"
    # At 2201ms (1201ms overlap > 1200ms timeout), watchdog triggers STOP
    assert gate.decision(2201.0) == "STOP"
    assert gate.is_interrupted
    assert "max_overlap_timeout" in gate.interruption_reason

def test_empty_transcript_handling(gate):
    """Empty strings or whitespace should not crash or trigger false stops."""
    gate.on_vad_start(1000.0)
    gate.on_transcript("   ", 1200.0)
    assert gate.decision(1300.0) == "SPEAK"

def test_punctuation_and_casing_insensitivity(gate):
    """Normalization strips exclamation marks and handles mixed case."""
    gate.on_vad_start(1000.0)
    gate.on_transcript("HAAN!!!, hmm... ?", 1300.0)
    assert gate.decision(1350.0) == "SPEAK"
    assert not gate.is_interrupted

def test_english_loanwords(gate):
    """Common Hinglish loanwords like 'okay', 'yes', 'sure' act as backchannels."""
    gate.on_vad_start(1000.0)
    gate.on_transcript("okay yeah sure", 1200.0)
    assert gate.decision(1250.0) == "SPEAK"

def test_reset_functionality(gate):
    """Resetting the gate clears prior interruptions for a new turn."""
    gate.on_vad_start(1000.0)
    gate.on_transcript("ruko", 1200.0)
    assert gate.decision(1250.0) == "STOP"

    gate.reset()
    assert gate.decision(100.0) == "SPEAK"
    assert not gate.is_interrupted
    assert gate.vad_onset_ms is None
