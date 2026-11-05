import io
import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):
    try:
        if isinstance(_stream, io.TextIOWrapper):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
IMAGES=ROOT/"vqa_dataset"/"data"/"images"
LANDMARKS=json.loads((ROOT/"vqa_dataset"/"data"/"metadata"/"landmarks.json").read_text(encoding="utf-8"))
VALID={".jpg",".jpeg",".png",".webp",".bmp"}
TARGET=100

rows=[]
for x in LANDMARKS:
    folder=IMAGES/x["id"]
    n=sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VALID) if folder.exists() else 0
    rows.append((n,x["id"],x["landmark"]))
rows.sort()

print("="*80)
print("HCM TourVQA • DATASET BALANCE CHECK")
print("Landmarks:",len(rows),"| Target:",TARGET,"reference images/class")
print("="*80)
for n,lid,name in rows:
    status="OK" if n>=TARGET else f"thiếu {TARGET-n}"
    print(f"{n:4d} | {status:10s} | {lid:22s} | {name}")

counts=[x[0] for x in rows]
print("="*80)
print("Total real images:",sum(counts))
print("Classes >= 100:",sum(n>=100 for n in counts),"/",len(rows))
print("Classes >= 50 :",sum(n>=50 for n in counts),"/",len(rows))
print("Classes < 20  :",sum(n<20 for n in counts),"/",len(rows))
if counts:
    print("Min/Max:",min(counts),"/",max(counts))
print("="*80)

