"""
Murmur BackchannelGate Engine
A deterministic, pure state machine for conversational turn-taking.
Decides whether an AI voice agent should yield (STOP) or continue talking (SPEAK)
during user conversational overlap in Hindi/Hinglish.
"""

from typing import Set, List, Optional, Tuple
import re

DEFAULT_BACKCHANNEL_LEXICON: Set[str] = {
    # Hindi/Hinglish affirmative vocalizations & particles
    "haan", "han", "ha", "haa",
    "hmm", "hm", "hmmm", "hmmmm",
    "achha", "accha", "acha",
    "theek", "thik", "theek hai", "thik hai",
    "sahi", "sahi hai", "hai",
    "ji", "ji haan", "haanji", "hanji",
    "okay", "ok", "k",
    "yes", "yeah", "yep", "sure"
}

class BackchannelGate:
    """
    Pure state machine for conversational turn-taking and barge-in gating.
    Decoupled from audio I/O and network APIs.
    """

    def __init__(
        self,
        backchannel_lexicon: Optional[Set[str]] = None,
        max_overlap_ms: float = 1200.0,
        vad_grace_period_ms: float = 200.0,
    ):
        """
        Args:
            backchannel_lexicon: Set of lowercase words recognized as passive backchannels.
            max_overlap_ms: Safety watchdog timeout (ms). If overlap exceeds this, yield.
            vad_grace_period_ms: Minimum duration (ms) to hold speech before deciding.
        """
        self.lexicon: Set[str] = (
            set(w.lower() for w in backchannel_lexicon)
            if backchannel_lexicon is not None
            else set(DEFAULT_BACKCHANNEL_LEXICON)
        )
        self.max_overlap_ms: float = max_overlap_ms
        self.vad_grace_period_ms: float = vad_grace_period_ms

        # State variables
        self.vad_onset_ms: Optional[float] = None
        self.vad_active: bool = False
        self.tokens: List[str] = []
        self.raw_transcripts: List[Tuple[float, str]] = []
        self.is_interrupted: bool = False
        self.interruption_reason: Optional[str] = None
        self.interruption_time_ms: Optional[float] = None

    def reset(self) -> None:
        """Reset gate state for a new conversational turn."""
        self.vad_onset_ms = None
        self.vad_active = False
        self.tokens.clear()
        self.raw_transcripts.clear()
        self.is_interrupted = False
        self.interruption_reason = None
        self.interruption_time_ms = None

    def on_vad_start(self, timestamp_ms: float) -> None:
        """Called when Voice Activity Detection detects user speech onset."""
        if not self.vad_active:
            self.vad_active = True
            if self.vad_onset_ms is None:
                self.vad_onset_ms = timestamp_ms

    def on_vad_end(self, timestamp_ms: float) -> None:
        """Called when Voice Activity Detection indicates user stopped speaking."""
        self.vad_active = False
        # If speech ended cleanly with only backchannels, clear active overlap
        if not self.is_interrupted:
            self.vad_onset_ms = None
            self.tokens.clear()

    def on_transcript(self, text: str, timestamp_ms: float) -> None:
        """
        Called when streaming STT emits a partial or final transcript hypothesis.
        """
        cleaned = text.strip().lower()
        if not cleaned:
            return

        self.raw_transcripts.append((timestamp_ms, cleaned))

        # Tokenize words, stripping punctuation
        words = re.findall(r"\b[\w']+\b", cleaned)
        self.tokens = words

        # Check for non-backchannel tokens
        for word in words:
            if not self._is_backchannel_word(word):
                if not self.is_interrupted:
                    self.is_interrupted = True
                    self.interruption_reason = f"non_backchannel_word: '{word}'"
                    self.interruption_time_ms = timestamp_ms
                return

    def _is_backchannel_word(self, word: str) -> bool:
        """Check if a word is recognized in the backchannel lexicon."""
        return word in self.lexicon

    def decision(self, current_time_ms: float) -> str:
        """
        Evaluates current state and returns:
          'STOP'  -> Agent should yield (barge-in triggered)
          'SPEAK' -> Agent should continue speaking (passive listening or no speech)
        """
        # 1. If explicit interruption detected (e.g. non-backchannel word)
        if self.is_interrupted:
            return "STOP"

        # 2. If VAD is actively active, check duration against safety timeout
        if self.vad_active and self.vad_onset_ms is not None:
            overlap_duration = current_time_ms - self.vad_onset_ms

            # Watchdog timeout: If talking continuously for too long (> max_overlap_ms), yield
            if overlap_duration >= self.max_overlap_ms:
                self.is_interrupted = True
                self.interruption_reason = f"max_overlap_timeout ({overlap_duration:.1f}ms >= {self.max_overlap_ms}ms)"
                self.interruption_time_ms = current_time_ms
                return "STOP"

            # Within grace period or within max_overlap with only backchannels:
            if self.tokens:
                all_backchannels = all(self._is_backchannel_word(w) for w in self.tokens)
                if all_backchannels:
                    return "SPEAK"

            return "SPEAK"

        # 3. No active speech or clean backchannel ended
        return "SPEAK"
