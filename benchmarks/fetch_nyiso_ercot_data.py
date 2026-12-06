#!/usr/bin/env python3
"""
Download official multi-year (2021-2025) historical wholesale electricity Locational Marginal Prices (LMP):
  1. NYISO Official Public MIS Archive (`mis.nyiso.com/public/csv/`):
     - Day-Ahead Zonal LBMP (`damlbmp_zone_csv.zip`)
     - Real-Time Zonal LBMP (`realtime_zone_csv.zip`)
     Zones extracted: `CAPITL` (Albany / Rensselaer Capital Region), `N.Y.C.` (Zone J), `WEST` (Zone A).
  2. ERCOT Real-Time / Day-Ahead Hub Settlement Point Prices (`HB_HOUSTON`, `HB_NORTH`, `HB_WEST`):
     Checks official ERCOT public archive / OpenEI / GitHub `gridstatus` / `pudl` / HuggingFace public mirrors.
"""
import concurrent.futures
import csv
import io
import os
import urllib.request
import zipfile

DATA_DIR = "/home/crod569/antigravity/simplification/experiments/grid_bess_158b/data"
os.makedirs(DATA_DIR, exist_ok=True)

MONTHS = [
    f"{yr}{mo:02d}01"
    for yr in (2021, 2022, 2023, 2024, 2025)
    for mo in range(1, 13)
    if not (yr == 2025 and mo > 11)
]

TARGET_NYISO_ZONES = {"CAPITL", "N.Y.C.", "WEST"}


def fetch_nyiso_month(ym_kind):
    ym, kind = ym_kind
    if kind == "da":
        url = f"http://mis.nyiso.com/public/csv/damlbmp/{ym}damlbmp_zone_csv.zip"
    else:
        url = f"http://mis.nyiso.com/public/csv/realtime/{ym}realtime_zone_csv.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Academic Research SUNY Albany)"})
    rows = []
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            for name in sorted(zf.namelist()):
                if not name.endswith(".csv"):
                    continue
                with zf.open(name) as cf:
                    reader = csv.reader(io.TextIOWrapper(cf, encoding="utf-8", errors="replace"))
                    header = next(reader, None)
                    if not header:
                        continue
                    # Columns: "Time Stamp","Name","PTID","LBMP ($/MWHr)",...
                    for r in reader:
                        if len(r) >= 4 and r[1].strip() in TARGET_NYISO_ZONES:
                            rows.append((r[0].strip(), r[1].strip(), r[3].strip()))
        return (ym, kind, len(rows), rows, None)
    except Exception as e:
        return (ym, kind, 0, [], str(e))


def main():
    print(f"Downloading {len(MONTHS)} months (2021-2025) of official NYISO DA & RT Zonal LBMP archives...")
    tasks = [(ym, "da") for ym in MONTHS] + [(ym, "rt") for ym in MONTHS]
    da_rows = []
    rt_rows = []
    errs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for ym, kind, cnt, rows, err in ex.map(fetch_nyiso_month, tasks):
            if err:
                errs.append((ym, kind, err))
            else:
                if kind == "da":
                    da_rows.extend(rows)
                else:
                    rt_rows.extend(rows)
    print(f"NYISO fetched: DA={len(da_rows)} rows, RT={len(rt_rows)} rows, errors={len(errs)}")
    if errs[:5]:
        print("Sample errors:", errs[:5])

    if da_rows and rt_rows:
        da_path = os.path.join(DATA_DIR, "nyiso_da_2021_2025.csv")
        rt_path = os.path.join(DATA_DIR, "nyiso_rt_2021_2025.csv")
        with open(da_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "zone", "lbmp"])
            w.writerows(da_rows)
        with open(rt_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "zone", "lbmp"])
            w.writerows(rt_rows)
        print(f"Saved {da_path} and {rt_path}")


if __name__ == "__main__":
    main()
