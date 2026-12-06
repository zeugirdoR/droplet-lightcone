#!/usr/bin/env python3
"""Download raw official ERCOT 2021-2025 DAM & RTM annual zip archives to disk."""
import concurrent.futures
import os
import urllib.request

RAW_DIR = "/home/crod569/antigravity/simplification/experiments/grid_bess_158b/data/ercot_raw"
os.makedirs(RAW_DIR, exist_ok=True)

DOCS = [
    ("dam_2025.zip", "1177667469"),
    ("dam_2024.zip", "1065468714"),
    ("dam_2023.zip", "969803138"),
    ("dam_2022.zip", "886627599"),
    ("dam_2021.zip", "814918746"),
    ("rtm_2025.zip", "1177737535"),
    ("rtm_2024.zip", "1065471230"),
    ("rtm_2023.zip", "969805139"),
    ("rtm_2022.zip", "886632075"),
    ("rtm_2021.zip", "814922832"),
]


def dl(item):
    fname, doc_id = item
    url = f"https://www.ercot.com/misdownload/servlets/mirDownload?doclookupId={doc_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Academic Research SUNY Albany)"})
    with urllib.request.urlopen(req, timeout=90) as r:
        data = r.read()
    out = os.path.join(RAW_DIR, fname)
    with open(out, "wb") as f:
        f.write(data)
    return fname, len(data)


with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
    for fname, sz in ex.map(dl, DOCS):
        print(f"Saved {fname}: {sz:,} bytes")
