"""Check available splits for the IndicVoices hindi config."""
import json, urllib.request, urllib.error
from huggingface_hub import get_token

TOKEN = get_token()
HEADERS = {"User-Agent": "Mozilla/5.0", "Authorization": f"Bearer {TOKEN}"}
DATASET = "ai4bharat/IndicVoices"
CONFIG  = "hindi"
REV     = "c96f9088f138cf89d419da7e8e643e1f05c00a87"

for split in ("train", "validation", "test"):
    url = (
        f"https://datasets-server.huggingface.co/rows?dataset={DATASET}"
        f"&config={CONFIG}&split={split}&revision={REV}"
        f"&offset=0&limit=3&token={TOKEN}"
    )
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read())
            rows = data.get("rows", [])
            print(f"  split={split}  rows_returned={len(rows)}")
            if rows:
                r = rows[0]["row"]
                print(f"    sample keys: {list(r.keys())[:10]}")
                print(f"    language={r.get('language')}, speaker_id={r.get('speaker_id')}")
    except urllib.error.HTTPError as e:
        print(f"  split={split}  HTTP {e.code}: {e.reason}")
    except Exception as e:
        print(f"  split={split}  ERROR: {e}")
