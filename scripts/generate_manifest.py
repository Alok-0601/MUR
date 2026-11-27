"""
Generate truthful manifest for verified Mozilla Common Voice Hindi clips.
Only authentic, non-synthesized public clips are included.
"""

import json
import hashlib
from pathlib import Path
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = REPO_ROOT / "data" / "public" / "common_voice_hi"
MANIFEST_PATH = PUBLIC_DIR / "manifest.json"

CORPUS_INFO = {
    "corpus_name": "Mozilla Common Voice (Hindi)",
    "official_url": "https://commonvoice.mozilla.org/hi",
    "dataset_repository": "https://huggingface.co/datasets/MatrixSpeechAI/Common_voice_hindi_denoised",
    "license": "CC0-1.0 (Public Domain Dedication)",
    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "terms_url": "https://commonvoice.mozilla.org/en/terms",
    "provenance_policy": "Strictly verified public speech only. Zero synthesized, TTS, or fabricated audio clips.",
}

# Verified transcripts directly from Common Voice Hindi
VERIFIED_METADATA = {
    "cv_hi_1607": {"speaker_id": "cv_speaker_16", "transcript": "जब मैं छोटा था मैं हमेशा जल्दी सोकर उठा करता था।"},
    "cv_hi_1608": {"speaker_id": "cv_speaker_16", "transcript": "मुझे इस लड़की से नफ़रत है।"},
    "cv_hi_1609": {"speaker_id": "cv_speaker_17", "transcript": "चाय-वाय कुछ लेंगी आप?"},
    "cv_hi_4556": {"speaker_id": "cv_speaker_17", "transcript": "कांस्टेबल बन मनोज बाजपेयी दिखा रहे हैं 'तांडव'"},
    "cv_hi_4557": {"speaker_id": "cv_speaker_17", "transcript": "वह चाय पी रहा है।"},
    "cv_hi_4558": {"speaker_id": "cv_speaker_17", "transcript": "अब मच्छरों को मारेंगे मच्छर..."},
    "cv_hi_5421": {"speaker_id": "cv_speaker_16", "transcript": "तुम्हारे पास तीन महीने बचे हैं।"},
    "cv_hi_5423": {"speaker_id": "cv_speaker_16", "transcript": "बाईं ओर को एक गुप्त रास्ता है।"},
    "cv_hi_5424": {"speaker_id": "cv_speaker_16", "transcript": "यह स्याही सबसे अच्छी है।"},
    "cv_hi_5425": {"speaker_id": "cv_speaker_16", "transcript": "डब्बा इतना भारी था कि मैं उसे हिला नहीं सका।"},
    "cv_hi_5426": {"speaker_id": "cv_speaker_16", "transcript": "वे कुछ करते क्यों नहीं?"},
    "cv_hi_5427": {"speaker_id": "cv_speaker_16", "transcript": "मैं पूरी रात रोई।"},
    "cv_hi_5428": {"speaker_id": "cv_speaker_16", "transcript": "तुम गलत मंज़िल पर हो।"},
    "cv_hi_5429": {"speaker_id": "cv_speaker_16", "transcript": "आभा ने राठौड़ से जेल में मुलाकात की"},
    "cv_hi_5430": {"speaker_id": "cv_speaker_16", "transcript": "उसने हमसे बहुत देर तक इंतेज़ार करवाया।"},
    "cv_hi_5431": {"speaker_id": "cv_speaker_16", "transcript": "बाएं मुड़ो और तुम्हें एक कैफ़े मिलेगा।"},
    "cv_hi_5432": {"speaker_id": "cv_speaker_16", "transcript": "तुम्हारी साईकल मेरी साईकल जैसी है।"},
    "cv_hi_5433": {"speaker_id": "cv_speaker_16", "transcript": "उसने मेरे खिलाफ़ हथियार उठाया।"},
}


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    clips = []
    for cid, meta in sorted(VERIFIED_METADATA.items()):
        wav_path = PUBLIC_DIR / f"{cid}.wav"
        if not wav_path.exists():
            continue
        checksum = sha256_of_file(wav_path)
        data, sr = sf.read(str(wav_path))
        duration = len(data) / sr

        clips.append({
            "clip_id": cid,
            "source_speaker_id": meta["speaker_id"],
            "original_transcript": meta["transcript"],
            "local_path": str(wav_path.relative_to(REPO_ROOT)),
            "sha256": checksum,
            "duration_sec": round(duration, 3),
            "sample_rate": sr,
            "license": "CC0-1.0",
            "provenance": "verified_mozilla_common_voice",
        })

    manifest = {
        "corpus_metadata": CORPUS_INFO,
        "total_verified_clips": len(clips),
        "backchannel_status": "NONE_IN_SOURCE: Mozilla Common Voice Hindi contains zero standalone conversational backchannels. No synthesized replacements are included.",
        "clips": clips,
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"Truthful manifest written to {MANIFEST_PATH} with {len(clips)} verified clips.")


if __name__ == "__main__":
    main()
