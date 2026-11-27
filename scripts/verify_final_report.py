import json

with open("D:/MURMUR/data/indicvoices_selection_report.json", "r", encoding="utf-8") as f:
    clips = json.load(f)

print(f"Total clips: {len(clips)}")
assert len(clips) == 16, "Must have exactly 16 clips"

dev_spks = set()
test_spks = set()
cats_dev = {}
cats_test = {}

for c in clips:
    role = c["role"]
    spk = c["speaker_id"]
    cat = c["category"]
    dur = c["duration_sec"]
    assert dur <= 10.0, f"Duration exceeds 10s: {dur}"
    assert c["sha256"] and len(c["sha256"]) == 64, "Invalid sha256"
    assert c["transcript"], "Empty transcript"
    if role == "dev":
        dev_spks.add(spk)
        cats_dev[cat] = cats_dev.get(cat, 0) + 1
    else:
        test_spks.add(spk)
        cats_test[cat] = cats_test.get(cat, 0) + 1

overlap = dev_spks.intersection(test_spks)
print(f"Dev speakers ({len(dev_spks)}): {dev_spks}")
print(f"Test speakers ({len(test_spks)}): {test_spks}")
print(f"Overlap: {overlap}")
assert len(dev_spks) >= 4, "Must have >= 4 dev speakers"
assert len(test_spks) >= 4, "Must have >= 4 test speakers"
assert len(overlap) == 0, "Must have zero speaker overlap"

print(f"Dev categories: {cats_dev}")
print(f"Test categories: {cats_test}")

assert cats_dev.get("listening/backchannel", 0) + cats_test.get("listening/backchannel", 0) >= 6
assert cats_dev.get("interruption", 0) + cats_test.get("interruption", 0) >= 6
assert cats_dev.get("hard", 0) + cats_test.get("hard", 0) >= 4

for cat in ["listening/backchannel", "interruption", "hard"]:
    assert cats_dev.get(cat, 0) > 0, f"Missing {cat} in dev"
    assert cats_test.get(cat, 0) > 0, f"Missing {cat} in test"

print("\nALL CONSTRAINTS RIGOROUSLY VERIFIED!")
