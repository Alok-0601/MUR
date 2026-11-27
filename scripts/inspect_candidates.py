import json

with open("D:/MURMUR/scratch_candidates.json", "r", encoding="utf-8") as f:
    candidates = json.load(f)

print(f"Total: {len(candidates)}")
by_type = {"bc": [], "hard": [], "intr": []}
for c in candidates:
    by_type[c["type"]].append(c)

print("\n--- SAMPLE HARD CLIPS ---")
for c in by_type["hard"][:10]:
    print(f"[{c['speaker']}] ({c['dur']}s) {c['txt']}")

print("\n--- SAMPLE BC CLIPS ---")
for c in by_type["bc"][:10]:
    print(f"[{c['speaker']}] ({c['dur']}s) {c['txt']}")

print("\n--- SAMPLE INTR CLIPS ---")
for c in by_type["intr"][:10]:
    print(f"[{c['speaker']}] ({c['dur']}s) {c['txt']}")
