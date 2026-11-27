"""
Check the actual row structure to see how audio URLs are exposed.
"""
import json, urllib.request
from huggingface_hub import get_token

TOKEN = get_token()
HEADERS = {"User-Agent": "Mozilla/5.0", "Authorization": f"Bearer {TOKEN}"}
DATASET = "ai4bharat/IndicVoices"
CONFIG  = "hindi"
REV     = "c96f9088f138cf89d419da7e8e643e1f05c00a87"

params = f"dataset={DATASET}&config={CONFIG}&split=train&revision={REV}&offset=0&limit=5&token={TOKEN}"
url    = f"https://datasets-server.huggingface.co/rows?{params}"
req    = urllib.request.Request(url, headers=HEADERS)
with urllib.request.urlopen(req, timeout=30) as resp:
    data = json.loads(resp.read())

for item in data.get("rows", []):
    row = item["row"]
    print("text   :", row.get("text"))
    print("lang   :", row.get("lang"))
    print("spkr   :", row.get("speaker_id"))
    print("dur    :", row.get("duration"))
    print("audio  :", row.get("audio"))
    print("audio_filepath:", row.get("audio_filepath"))
    print()
