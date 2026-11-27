"""
Scan rows from ai4bharat/IndicVoices (hindi config, train split)
Filter candidate clips for:
1. listening/backchannel: short acknowledgements (हाँ, जी, हूँ, अच्छा, ठीक है, etc.), duration <= 5s
2. interruption: substantive statements, questions, objections (क्या, क्यों, कैसे, नहीं, रुको, सुनिए, लेकिन, etc.), duration <= 10s
3. hard: begins with an acknowledgement (हाँ, जी, अच्छा, ठीक है) and then shifts to an objection/question/substantive turn (लेकिन, पर, नहीं, क्या, क्यों, etc.), duration <= 12s
Output candidates grouped by speaker.
"""

import json, urllib.request, time
from huggingface_hub import get_token

TOKEN = get_token()
HEADERS = {"User-Agent": "Mozilla/5.0", "Authorization": f"Bearer {TOKEN}"}
DATASET = "ai4bharat/IndicVoices"
CONFIG  = "hindi"
REVISION = "c96f9088f138cf89d419da7e8e643e1f05c00a87"

def fetch_rows(offset=0, limit=200):
    params = f"dataset={DATASET}&config={CONFIG}&split=train&revision={REVISION}&offset={offset}&limit={limit}&token={TOKEN}"
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read()).get("rows", [])
    except Exception as e:
        print(f"Error at offset {offset}: {e}")
        return []

candidates = []
offset = 0
# Scan first 2000 rows
for batch in range(10):
    rows = fetch_rows(offset=offset, limit=200)
    if not rows:
        break
    for item in rows:
        row = item.get("row", {})
        txt = (row.get("text") or "").strip()
        dur = float(row.get("duration") or 0)
        speaker = row.get("speaker_id")
        audio_list = row.get("audio_filepath") or []
        if not audio_list or not isinstance(audio_list, list):
            continue
        audio_url = audio_list[0].get("src", "")
        if not audio_url:
            continue
        
        # Check criteria
        # 1. Backchannel
        bc_words = ["हाँ", "जी", "हूँ", "अच्छा", "ठीक है", "सही है", "अच्छा जी", "हाँ जी", "जी हाँ"]
        is_bc = any(txt == w or txt.startswith(w + " ") or txt.endswith(" " + w) for w in bc_words) and len(txt.split()) <= 4 and dur <= 5.0
        
        # 3. Hard: starts with acknowledgement followed by shift/objection/question
        shift_words = ["लेकिन", "पर", "नहीं", "मगर", "किंतु", "परंतु", "क्या", "क्यों", "कैसे", "रुको", "सुनो"]
        is_hard = False
        for bc in ["हाँ", "जी", "अच्छा", "ठीक है"]:
            if txt.startswith(bc):
                rem = txt[len(bc):].strip()
                if any(sw in rem for sw in shift_words) and len(rem.split()) >= 2 and dur <= 12.0:
                    is_hard = True
                    break
        
        # 2. Interruption: substantive question, objection, or command
        is_intr = False
        intr_markers = ["क्या", "क्यों", "कैसे", "नहीं", "रुको", "सुनिए", "मुझे", "आप", "बताइए", "बंद करो"]
        if not is_bc and not is_hard:
            if any(m in txt for m in intr_markers) and 3 <= len(txt.split()) <= 15 and dur <= 10.0:
                is_intr = True
                
        if is_bc:
            candidates.append({"type": "bc", "row_idx": item.get("row_idx", offset), "speaker": speaker, "dur": dur, "txt": txt, "url": audio_url})
        elif is_hard:
            candidates.append({"type": "hard", "row_idx": item.get("row_idx", offset), "speaker": speaker, "dur": dur, "txt": txt, "url": audio_url})
        elif is_intr:
            candidates.append({"type": "intr", "row_idx": item.get("row_idx", offset), "speaker": speaker, "dur": dur, "txt": txt, "url": audio_url})
            
    offset += 200
    time.sleep(0.5)

print(f"Total candidates: {len(candidates)}")
print(f"BC count: {len([c for c in candidates if c['type']=='bc'])}")
print(f"Hard count: {len([c for c in candidates if c['type']=='hard'])}")
print(f"Intr count: {len([c for c in candidates if c['type']=='intr'])}")

with open("D:/MURMUR/scratch_candidates.json", "w", encoding="utf-8") as f:
    json.dump(candidates, f, ensure_ascii=False, indent=2)
print("Saved to scratch_candidates.json")
