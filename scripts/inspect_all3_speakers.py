import json

with open("D:/MURMUR/scratch_candidates.json", "r", encoding="utf-8") as f:
    candidates = json.load(f)

# Speakers with all 3:
# S4258542300388489: bc=4, hard=2, intr=11
# S4259233400396632: bc=1, hard=1, intr=1
# S4259306700361366: bc=3, hard=4, intr=3
# S4259324300316987: bc=2, hard=1, intr=17
# S4259055000395106: bc=5, hard=1, intr=3
# S4258586100339539: bc=3, hard=1, intr=2
# S4259087000335811: bc=2, hard=4, intr=3
# S4258397100376712: bc=2, hard=4, intr=4
# S4258928600328567: bc=7, hard=1, intr=12
# S4257127200345621: bc=3, hard=5, intr=1
# S4258974100375578: bc=2, hard=1, intr=2
# S4259808400373915: bc=7, hard=3, intr=8

all_3_spks = [
    "S4258542300388489",
    "S4259233400396632",
    "S4259306700361366",
    "S4259324300316987",
    "S4259055000395106",
    "S4258586100339539",
    "S4259087000335811",
    "S4258397100376712",
    "S4258928600328567",
    "S4257127200345621",
    "S4258974100375578",
    "S4259808400373915",
]

print(f"There are {len(all_3_spks)} speakers who have bc, hard, AND intr!")

for spk in all_3_spks:
    print(f"\n================ SPEAKER {spk} ================")
    spk_clips = [c for c in candidates if c["speaker"] == spk]
    for t in ["bc", "hard", "intr"]:
        print(f"  --- TYPE: {t} ---")
        for c in spk_clips:
            if c["type"] == t:
                print(f"    ({c['dur']:.2f}s) [row {c['row_idx']}]: {c['txt']}")
