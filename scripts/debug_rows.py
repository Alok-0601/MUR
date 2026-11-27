import json

with open("D:/MURMUR/scratch_candidates.json", "r", encoding="utf-8") as f:
    all_candidates = json.load(f)

for c in all_candidates:
    if 890 <= c["row_idx"] <= 920:
        print(c["row_idx"], c["type"], c["speaker"], c["dur"], c["txt"])
