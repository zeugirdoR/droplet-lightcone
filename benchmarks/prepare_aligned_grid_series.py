#!/usr/bin/env python3
"""
Parse all 5 years (2021-2025) of official NYISO & ERCOT raw archives into clean, aligned
hourly Day-Ahead (`da`) + Real-Time (`rt_mean`, `rt_max`, `rt_min`, `rt_std`) series across
6 major US grid markets:
  - NYISO_CAPITL  (Albany / Rensselaer Capital Region, NY)
  - NYISO_NYC     (New York City Zone J)
  - NYISO_WEST    (Western NY Zone A)
  - ERCOT_HOUSTON (HB_HOUSTON)
  - ERCOT_NORTH   (HB_NORTH)
  - ERCOT_WEST    (HB_WEST)
"""
import concurrent.futures
import csv
import io
import json
import math
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict

DATA_DIR = "/home/crod569/antigravity/simplification/experiments/grid_bess_158b/data"
RAW_ERCOT = os.path.join(DATA_DIR, "ercot_raw")
TARGET_HUBS = {"HB_HOUSTON", "HB_NORTH", "HB_WEST"}


def parse_one_ercot_zip(fname):
    path = os.path.join(RAW_ERCOT, fname)
    is_dam = fname.startswith("dam_")
    records = []  # (market, yyyy_mm_dd, hour_0_23, price)
    with zipfile.ZipFile(path) as outer:
        raw_xlsx = outer.read(outer.namelist()[0])
    with zipfile.ZipFile(io.BytesIO(raw_xlsx)) as zf:
        shared = []
        for nm in zf.namelist():
            if nm.lower() == "xl/sharedstrings.xml":
                root = ET.fromstring(zf.read(nm))
                for si in root:
                    if si.tag.endswith("}si"):
                        shared.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t")))
                break

        sheet_files = sorted(
            [nm for nm in zf.namelist() if nm.lower().startswith("xl/worksheets/sheet") and nm.lower().endswith(".xml")],
            key=lambda s: int(re.search(r"(\d+)", s).group(1)),
        )
        for sname in sheet_files:
            root = ET.fromstring(zf.read(sname))
            sheet_data = None
            for ch in root:
                if ch.tag.endswith("}sheetData"):
                    sheet_data = ch
                    break
            if sheet_data is None:
                continue
            header = None
            for row_el in sheet_data:
                vals = []
                for c in row_el:
                    ctype = c.attrib.get("t", "")
                    v_txt = ""
                    for vch in c:
                        if vch.tag.endswith("}v") and vch.text is not None:
                            v_txt = vch.text
                            break
                    if ctype == "s" and v_txt != "":
                        vals.append(shared[int(v_txt)])
                    else:
                        vals.append(v_txt)
                if header is None:
                    header = [h.strip() for h in vals]
                    continue
                if not vals:
                    continue
                if is_dam:
                    # Delivery Date, Hour Ending ("01:00".."24:00"), Repeated Hour Flag, Settlement Point, Settlement Point Price
                    if len(vals) >= 5 and vals[3] in TARGET_HUBS and vals[2] != "Y":
                        dt_s = vals[0].strip()  # MM/DD/YYYY
                        he_s = vals[1].strip()  # "01:00"
                        try:
                            mm, dd, yyyy = dt_s.split("/")
                            hr = int(he_s.split(":")[0]) - 1
                            pr = float(vals[4])
                            if 0 <= hr <= 23:
                                records.append((vals[3], f"{yyyy}-{mm}-{dd}", hr, pr))
                        except Exception:
                            pass
                else:
                    # Delivery Date(0), Delivery Hour(1), Delivery Interval(2), Repeated Hour Flag(3), Settlement Point Name(4), Settlement Point Type(5), Settlement Point Price(6)
                    if len(vals) >= 7 and vals[4] in TARGET_HUBS and vals[3] != "Y":
                        dt_s = vals[0].strip()
                        try:
                            mm, dd, yyyy = dt_s.split("/")
                            hr = int(float(vals[1])) - 1
                            pr = float(vals[6])
                            if 0 <= hr <= 23:
                                records.append((vals[4], f"{yyyy}-{mm}-{dd}", hr, pr))
                        except Exception:
                            pass
    return fname, is_dam, records


def build_nyiso():
    zone_map = {
        "CAPITL": "NYISO_CAPITL",
        "N.Y.C.": "NYISO_NYC",
        "WEST": "NYISO_WEST",
    }
    da_dict = {}  # (mkt, yyyy-mm-dd, hr) -> da_price
    with open(os.path.join(DATA_DIR, "nyiso_da_2021_2025.csv"), "r") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 3 or row[1] not in zone_map:
                continue
            ts, zn, pr_s = row[0], zone_map[row[1]], row[2]
            # ts: "01/01/2021 00:00" or "01/01/2021 00:00:00"
            try:
                dpart, tpart = ts.split(" ")
                mm, dd, yyyy = dpart.split("/")
                hr = int(tpart.split(":")[0])
                da_dict[(zn, f"{yyyy}-{mm}-{dd}", hr)] = float(pr_s)
            except Exception:
                pass

    rt_lists = defaultdict(list)
    with open(os.path.join(DATA_DIR, "nyiso_rt_2021_2025.csv"), "r") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 3 or row[1] not in zone_map:
                continue
            ts, zn, pr_s = row[0], zone_map[row[1]], row[2]
            try:
                dpart, tpart = ts.split(" ")
                mm, dd, yyyy = dpart.split("/")
                hr = int(tpart.split(":")[0])
                rt_lists[(zn, f"{yyyy}-{mm}-{dd}", hr)].append(float(pr_s))
            except Exception:
                pass

    markets = defaultdict(list)
    for key in sorted(da_dict.keys()):
        rts = rt_lists.get(key)
        if not rts:
            continue
        zn, ymd, hr = key
        da_p = da_dict[key]
        m_rt = sum(rts) / len(rts)
        mx_rt = max(rts)
        mn_rt = min(rts)
        sd_rt = math.sqrt(sum((x - m_rt) ** 2 for x in rts) / len(rts))
        markets[zn].append((ymd, hr, round(da_p, 4), round(m_rt, 4), round(mx_rt, 4), round(mn_rt, 4), round(sd_rt, 4)))
    return markets


def main():
    print("1. Aligning NYISO 2021-2025 (5-min RT + Hourly DA)...")
    all_markets = build_nyiso()
    for k, v in all_markets.items():
        print(f"  {k}: {len(v):,} aligned hours ({v[0][0]} -> {v[-1][0]})")

    print("2. Parsing ERCOT 2021-2025 (15-min RTM + Hourly DAM) across 10 zip archives...")
    zfiles = sorted(os.listdir(RAW_ERCOT))
    ercot_da = {}
    ercot_rt = defaultdict(list)
    hub_map = {
        "HB_HOUSTON": "ERCOT_HOUSTON",
        "HB_NORTH": "ERCOT_NORTH",
        "HB_WEST": "ERCOT_WEST",
    }
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        for fname, is_dam, recs in ex.map(parse_one_ercot_zip, zfiles):
            print(f"  Parsed {fname}: {len(recs):,} hub records")
            if is_dam:
                for hub, ymd, hr, pr in recs:
                    ercot_da[(hub_map[hub], ymd, hr)] = pr
            else:
                for hub, ymd, hr, pr in recs:
                    ercot_rt[(hub_map[hub], ymd, hr)].append(pr)

    for key in sorted(ercot_da.keys()):
        rts = ercot_rt.get(key)
        if not rts:
            continue
        zn, ymd, hr = key
        da_p = ercot_da[key]
        m_rt = sum(rts) / len(rts)
        mx_rt = max(rts)
        mn_rt = min(rts)
        sd_rt = math.sqrt(sum((x - m_rt) ** 2 for x in rts) / len(rts))
        all_markets[zn].append((ymd, hr, round(da_p, 4), round(m_rt, 4), round(mx_rt, 4), round(mn_rt, 4), round(sd_rt, 4)))

    out_json = os.path.join(DATA_DIR, "aligned_nyiso_ercot_2021_2025.json")
    summary = {}
    for k in sorted(all_markets.keys()):
        v = all_markets[k]
        rts = [x[3] for x in v]
        mxs = [x[4] for x in v]
        summary[k] = {
            "hours": len(v),
            "start": v[0][0],
            "end": v[-1][0],
            "rt_mean": round(sum(rts) / len(rts), 2),
            "rt_max_5or15min": round(max(mxs), 2),
            "rt_min_5or15min": round(min(x[5] for x in v), 2),
            "spikes_gt_200": sum(1 for x in mxs if x > 200.0),
            "spikes_gt_1000": sum(1 for x in mxs if x > 1000.0),
        }
        print(f"  {k}: {summary[k]}")

    with open(out_json, "w") as f:
        json.dump({"summary": summary, "series": all_markets}, f)
    print(f"Saved {out_json}!")


if __name__ == "__main__":
    main()
