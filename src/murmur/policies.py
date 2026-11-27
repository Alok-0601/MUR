"""
Murmur Turn-Taking Policies:
P1: VAD-only Baseline (naive energy/VAD threshold)
P2: Min-Words Baseline (heuristic word count threshold >= 2 words)
P3: BackchannelGate (lexical classification + duration watchdog)
"""

from typing import Dict, Any, Optional
import re
from murmur.gate import BackchannelGate

def policy_p1_vad(trial_event_log: Dict[str, Any], vad_delay_ms: float = 200.0) -> Optional[float]:
    """
    P1: VAD-only Baseline
    Yields fixed delay (default 200ms) after speech onset is detected.
    Returns: stop_time_ms or None.
    """
    vad_onset = trial_event_log.get("vad_onset_ms")
    if vad_onset is not None:
        return vad_onset + vad_delay_ms
    return None

def policy_p2_min_words(trial_event_log: Dict[str, Any], min_words: int = 2) -> Optional[float]:
    """
    P2: Min-Words Baseline
    Yields once the cumulative transcript contains >= min_words (default 2 words).
    Returns: stop_time_ms or None.
    """
    stt_events = trial_event_log.get("stt_events", [])
    for event in stt_events:
        text = event.get("text", "").strip()
        words = re.findall(r"\b[\w']+\b", text)
        if len(words) >= min_words:
            return event.get("time_ms")
    return None

def policy_p3_backchannel_gate(
    trial_event_log: Dict[str, Any],
    gate: Optional[BackchannelGate] = None
) -> Optional[float]:
    """
    P3: BackchannelGate Proposed Policy
    Evaluates streaming VAD and STT events through the BackchannelGate state machine.
    Returns: stop_time_ms or None.
    """
    if gate is None:
        gate = BackchannelGate()
    else:
        gate.reset()

    vad_onset = trial_event_log.get("vad_onset_ms")
    vad_offset = trial_event_log.get("vad_offset_ms")
    stt_events = trial_event_log.get("stt_events", [])
    trial_duration_ms = trial_event_log.get("duration_ms", 10000.0)

    if vad_onset is None:
        return None

    # Gather chronological event timeline
    timeline = []
    timeline.append((vad_onset, "vad_start", None))
    if vad_offset is not None:
        timeline.append((vad_offset, "vad_end", None))

    for ev in stt_events:
        timeline.append((ev["time_ms"], "stt", ev["text"]))

    # Sort events chronologically
    timeline.sort(key=lambda x: x[0])

    # Simulation tick at event timestamps and at regular intervals (every 20ms)
    event_idx = 0
    num_events = len(timeline)
    current_t = 0.0
    step_ms = 20.0

    while current_t <= trial_duration_ms:
        # Process any events occurring up to current_t
        while event_idx < num_events and timeline[event_idx][0] <= current_t:
            t, ev_type, payload = timeline[event_idx]
            if ev_type == "vad_start":
                gate.on_vad_start(t)
            elif ev_type == "vad_end":
                gate.on_vad_end(t)
            elif ev_type == "stt":
                gate.on_transcript(payload, t)
            event_idx += 1

        # Check gate decision
        if gate.decision(current_t) == "STOP":
            return gate.interruption_time_ms or current_t

        current_t += step_ms

    return None
