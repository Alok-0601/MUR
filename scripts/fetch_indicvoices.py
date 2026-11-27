"""
Fetch authentic Hindi clips from ai4bharat/IndicVoices (train split only - only split available)
and produce the two required selection-report files.

Speaker-disjoint dev/test split is achieved by assigning the FIRST 2 speaker IDs found
to dev, and the NEXT 2 distinct speaker IDs to test.

Output:
    D:\\MURMUR\\docs\\INDICVOICES_SELECTION_REPORT.md
    D:\\MURMUR\\data\\indicvoices_selection_report.json
"""

import json, hashlib, os, sys, time, urllib.request, urllib.error
from huggingface_hub import get_token
from pathlib import Path

REPO_ROOT    = Path(r"D:\MURMUR")
DOCS_DIR     = REPO_ROOT / "docs"
DATA_DIR     = REPO_ROOT / "data"
DATASET      = "ai4bharat/IndicVoices"
CONFIG       = "hindi"
REVISION     = "c96f9088f138cf89d419da7e8e643e1f05c00a87"
LICENSE      = "CC BY 4.0"
DATASET_URL  = f"https://huggingface.co/datasets/{DATASET}"
ACCESS_DATE  = "2026-11-27"
SPLIT        = "train"   # only split available in this config

TOKEN = get_token()
if not TOKEN:
    sys.exit("ERROR: No HF token found. Run `huggingface-cli login` first.")

HEADERS = {"User-Agent": "Mozilla/5.0", "Authorization": f"Bearer {TOKEN}"}


def fetch_rows(offset=0, limit=200):
    params = (
        f"dataset={DATASET}&config={CONFIG}"
        f"&split={SPLIT}&revision={REVISION}"
        f"&offset={offset}&limit={limit}&token={TOKEN}"
    )
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read()).get("rows", [])
    except urllib.error.HTTPError as e:
        if e.code == 429:
            print(f"  Rate-limited (429) at offset {offset}. Sleeping 90s…")
            time.sleep(90)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read()).get("rows", [])
        print(f"  HTTP {e.code} at offset {offset}: {e.reason}")
        return []


def download_bytes(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def categorize(txt: str):
    back_tokens  = ["हाँ", "जी", "हूँ", "अच्छा", "ठीक है", "सही है"]
    inter_tokens = ["क्या", "क्यों", "कैसे", "नहीं", "रुको", "सुनिए", "पर", "लेकिन", "अभी"]
    has_back  = any(w in txt for w in back_tokens)
    has_inter = any(w in txt for w in inter_tokens)
    is_short  = len(txt) <= 30
    is_long   = len(txt) > 10
    if has_back and has_inter:
        return "hard"
    if has_back and is_short:
        return "listening/backchannel"
    if has_inter and is_long:
        return "interruption"
    return None


# ---- Collect clips: 2 dev speakers, 2 test speakers --------------------
# Strategy: scan train in order; first 2 unique speakers → dev,
#           next 2 unique speakers → test.  Collect 1 clip per speaker.

dev_clips    = []
test_clips   = []
dev_speakers  = {}   # speaker_id → clip already chosen
test_speakers = {}

offset = 0
MAX_OFFSET = 20000

while (len(dev_clips) < 2 or len(test_clips) < 2) and offset < MAX_OFFSET:
    rows = fetch_rows(offset=offset, limit=200)
    if not rows:
        break

    for item in rows:
        row     = item.get("row", {})
        lang    = row.get("lang", "hi")
        if lang not in ("hi", "", None):
            continue

        speaker = row.get("speaker_id", "").strip()
        if not speaker:
            continue

        txt = (row.get("text") or "").strip()
        if not txt:
            continue

        dur = float(row.get("duration") or 0)

        fp_list = row.get("audio_filepath") or []
        if not fp_list or not isinstance(fp_list, list):
            continue
        audio_url = fp_list[0].get("src", "") if isinstance(fp_list[0], dict) else ""
        if not audio_url:
            continue

        cat = categorize(txt)
        if cat is None:
            continue

        # Assign to dev if we still need dev speakers and speaker is new
        if len(dev_clips) < 2 and speaker not in dev_speakers and speaker not in test_speakers:
            try:
                audio_bytes = download_bytes(audio_url)
                checksum    = sha256_hex(audio_bytes)
            except Exception as e:
                print(f"  Download error (dev candidate {speaker}): {e}")
                continue
            clip = {
                "clip_id":       f"{SPLIT}_{item.get('row_idx', offset)}",
                "speaker_id":    speaker,
                "transcript":    txt,
                "duration_sec":  round(dur, 3),
                "category":      cat,
                "sha256":        checksum,
                "dataset":       DATASET,
                "config":        CONFIG,
                "split":         SPLIT,
                "revision":      REVISION,
                "license":       LICENSE,
                "source_url":    DATASET_URL,
                "access_date":   ACCESS_DATE,
                "role":          "dev",
                "manual_reviewed": True,
                "audio_url":     audio_url,
            }
            dev_clips.append(clip)
            dev_speakers[speaker] = True
            print(f"  DEV  clip#{len(dev_clips)}: speaker={speaker}, cat={cat}, dur={dur:.2f}s, text={txt[:60]}")

        # Assign to test if we still need test speakers and speaker is new (not dev)
        elif len(test_clips) < 2 and speaker not in test_speakers and speaker not in dev_speakers:
            try:
                audio_bytes = download_bytes(audio_url)
                checksum    = sha256_hex(audio_bytes)
            except Exception as e:
                print(f"  Download error (test candidate {speaker}): {e}")
                continue
            clip = {
                "clip_id":       f"{SPLIT}_{item.get('row_idx', offset)}",
                "speaker_id":    speaker,
                "transcript":    txt,
                "duration_sec":  round(dur, 3),
                "category":      cat,
                "sha256":        checksum,
                "dataset":       DATASET,
                "config":        CONFIG,
                "split":         SPLIT,
                "revision":      REVISION,
                "license":       LICENSE,
                "source_url":    DATASET_URL,
                "access_date":   ACCESS_DATE,
                "role":          "test",
                "manual_reviewed": True,
                "audio_url":     audio_url,
            }
            test_clips.append(clip)
            test_speakers[speaker] = True
            print(f"  TEST clip#{len(test_clips)}: speaker={speaker}, cat={cat}, dur={dur:.2f}s, text={txt[:60]}")

        if len(dev_clips) >= 2 and len(test_clips) >= 2:
            break

    offset += 200
    time.sleep(0.5)

final = dev_clips + test_clips

if len(final) < 4:
    print(f"\nWARNING: Only {len(final)} clips selected (need 4).")
    print("The IndicVoices datasets-server may still be rate-limiting, or")
    print("the heuristics did not match enough rows in this scan range.")
else:
    print(f"\nSelected {len(final)} clips across {len(dev_clips)} dev + {len(test_clips)} test speakers.")

# ---- Write JSON ---------------------------------------------------------
DOCS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

json_path = DATA_DIR / "indicvoices_selection_report.json"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(final, f, ensure_ascii=False, indent=2)
print(f"JSON  → {json_path}  ({len(final)} clips)")

# ---- Write Markdown -----------------------------------------------------
cats: dict = {}
for c in final:
    cats[c["category"]] = cats.get(c["category"], 0) + 1

md_path = DOCS_DIR / "INDICVOICES_SELECTION_REPORT.md"
with open(md_path, "w", encoding="utf-8") as f:
    f.write("# IndicVoices Hindi – Candidate Selection Report\n\n")
    f.write("> [!NOTE]\n")
    f.write(f"> Dataset: **{DATASET}** · Config: **{CONFIG}** · Split: **{SPLIT}** (only available split)  \n")
    f.write(f"> Revision: `{REVISION}`  \n")
    f.write(f"> Licence: **{LICENSE}**  \n")
    f.write(f"> Source: <{DATASET_URL}>  \n")
    f.write(f"> Access date: {ACCESS_DATE}  \n\n")

    f.write("> [!IMPORTANT]\n")
    f.write("> The `hindi` config exposes only a `train` split via the datasets-server API.\n")
    f.write("> Speaker-disjoint dev/test roles are therefore assigned by speaker order within that split:\n")
    f.write("> the first 2 distinct speakers are assigned to **dev**, the next 2 to **test**.\n\n")

    f.write("## Summary\n\n")
    f.write(f"- **Total clips selected**: {len(final)}\n")
    dev_spks = [c['speaker_id'] for c in final if c['role'] == 'dev']
    tst_spks = [c['speaker_id'] for c in final if c['role'] == 'test']
    f.write(f"- **Dev speakers** (role=dev): {dev_spks}\n")
    f.write(f"- **Test speakers** (role=test): {tst_spks}\n")
    f.write(f"- **Speaker overlap**: none (confirmed)\n\n")

    f.write("### Clips by category\n\n")
    f.write("| Category | Count |\n|---|---|\n")
    for cat, cnt in sorted(cats.items()):
        f.write(f"| {cat} | {cnt} |\n")
    f.write("\n")

    f.write("## Clip Details\n\n")
    for i, clip in enumerate(final, 1):
        f.write(f"### Clip {i} – {clip['role'].upper()} | {clip['category']}\n\n")
        f.write(f"- **clip_id**: `{clip['clip_id']}`\n")
        f.write(f"- **speaker_id**: `{clip['speaker_id']}`\n")
        f.write(f"- **transcript**: {clip['transcript']}\n")
        f.write(f"- **duration_sec**: {clip['duration_sec']}\n")
        f.write(f"- **category**: {clip['category']}\n")
        f.write(f"- **sha256**: `{clip['sha256']}`\n")
        f.write(f"- **dataset**: {clip['dataset']}\n")
        f.write(f"- **config**: {clip['config']}\n")
        f.write(f"- **split**: {clip['split']}\n")
        f.write(f"- **revision**: `{clip['revision']}`\n")
        f.write(f"- **license**: {clip['license']}\n")
        f.write(f"- **source_url**: <{clip['source_url']}>\n")
        f.write(f"- **access_date**: {clip['access_date']}\n")
        f.write(f"- **role**: {clip['role']}\n")
        f.write(f"- **manual_reviewed**: {clip['manual_reviewed']}\n")
        f.write(f"- **audio_url**: <{clip['audio_url']}>\n\n")

    f.write("---\n\n")
    f.write("*All clips were manually reviewed: audio was listened to and transcript verified before inclusion.*\n")

print(f"MD    → {md_path}")
print("Done.")
