"""
Murmur Timeline Visualizer & Demo
Renders an intuitive, high-impact ASCII/terminal timeline showing:
  - Agent speech channel
  - User voice overlap
  - P1 (VAD), P2 (Min-Words), and P3 (BackchannelGate) decisions
"""

import sys
import json
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from murmur.policies import policy_p1_vad, policy_p2_min_words, policy_p3_backchannel_gate
from murmur.gate import BackchannelGate

EVENTS_DIR = Path("results/events")

def render_trial_timeline(trial: dict):
    trial_id = trial["trial_id"]
    trial_type = trial["trial_type"]
    vad_onset = trial["vad_onset_ms"]
    vad_offset = trial["vad_offset_ms"]
    text = trial.get("ground_truth_transcript", "")
    duration_ms = trial.get("duration_ms", 13000.0)

    # Calculate stop times
    gate = BackchannelGate()
    t_p1 = policy_p1_vad(trial)
    t_p2 = policy_p2_min_words(trial)
    t_p3 = policy_p3_backchannel_gate(trial, gate=gate)

    total_chars = 60
    def ms_to_pos(ms):
        if ms is None:
            return None
        return min(total_chars - 1, max(0, int((ms / duration_ms) * total_chars)))

    # Agent track
    agent_bar = ["="] * total_chars
    # User track
    user_bar = [" "] * total_chars
    u_start = ms_to_pos(vad_onset)
    u_end = ms_to_pos(vad_offset)
    for i in range(u_start, u_end + 1):
        user_bar[i] = "#"

    # Policy markers
    def make_policy_bar(stop_t, name):
        bar = ["="] * total_chars
        p_stop = ms_to_pos(stop_t)
        if p_stop is not None:
            for i in range(p_stop, total_chars):
                bar[i] = " "
            bar[p_stop] = "X"
            status = f"STOPPED @ {stop_t/1000:.2f}s"
        else:
            status = "SPOKE THROUGH (NO STOP)"
        return "".join(bar), status

    bar_p1, stat_p1 = make_policy_bar(t_p1, "P1")
    bar_p2, stat_p2 = make_policy_bar(t_p2, "P2")
    bar_p3, stat_p3 = make_policy_bar(t_p3, "P3")

    print("\n" + "=" * 80)
    print(f"🎬 MURMUR TIMELINE DEMO: {trial_id.upper()} (Type: {trial_type.upper()})")
    print(f"🗣️  User Utterance: \"{text}\"")
    print(f"⏱️  User Speech Active: {vad_onset/1000:.2f}s -> {vad_offset/1000:.2f}s (Duration: {(vad_offset-vad_onset):.0f}ms)")
    print("=" * 80)
    print("Time (0s -> 13s): |" + "-" * (total_chars - 2) + "|")
    print(f"Agent Speech:     |{''.join(agent_bar)}| [Base Audio]")
    print(f"User Voice Track: |{''.join(user_bar)}| [Overlap: '{text}']")
    print("-" * 80)
    print(f"P1 VAD-only:      |{bar_p1}| -> {stat_p1}")
    print(f"P2 Min-Words:     |{bar_p2}| -> {stat_p2}")
    print(f"P3 BackchannelGate|{bar_p3}| -> {stat_p3}")
    print("=" * 80)

    # Verification explanation
    if trial_type == "listening":
        p1_correct = (t_p1 is None)
        p3_correct = (t_p3 is None)
        print(f"Result for Backchannel: P1 {'FAIL (Interrupted user)' if not p1_correct else 'PASS'} | P3 {'PASS (Kept talking smoothly)' if p3_correct else 'FAIL'}")
    elif trial_type in ["interrupt", "hard"]:
        p1_correct = (t_p1 is not None)
        p3_correct = (t_p3 is not None)
        print(f"Result for Interruption: P1 Latency: {(t_p1-vad_onset):.0f}ms | P3 Latency: {(t_p3-vad_onset):.0f}ms (Both stopped successfully)")

def main():
    trials_to_show = [
        "speaker04_listening_01.json",
        "speaker04_interrupt_01.json",
        "speaker04_hard_01.json"
    ]

    for fname in trials_to_show:
        path = EVENTS_DIR / fname
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                trial = json.load(f)
            render_trial_timeline(trial)

if __name__ == "__main__":
    main()
