import json
from collections import defaultdict

with open("D:/MURMUR/scratch_candidates.json", "r", encoding="utf-8") as f:
    candidates = json.load(f)

# Group by speaker
by_spk = defaultdict(lambda: {"bc": [], "hard": [], "intr": []})
for c in candidates:
    by_spk[c["speaker"]][c["type"]].append(c)

print(f"Total distinct speakers in candidates: {len(by_spk)}")
for spk, data in by_spk.items():
    print(f"Speaker {spk}: bc={len(data['bc'])}, hard={len(data['hard'])}, intr={len(data['intr'])}")
