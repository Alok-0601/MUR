import json

with open("D:/MURMUR/scratch_candidates.json", "r", encoding="utf-8") as f:
    all_candidates = json.load(f)

for c in all_candidates:
    if c["speaker"] == "S4259055000395106":
        print(c["row_idx"], c["type"], c["dur"], c["txt"])
