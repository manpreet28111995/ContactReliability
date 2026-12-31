
"""Resumable SatNOGS download: one connection, stops at the first HTTP 429 (no retries around the limit)."""
import os, json, time, datetime as dt, requests

SATS = [67683, 69015, 63235, 68980, 98332, 66673, 25544, 66681, 60237, 98194]   # ten most-observed satellites in the 1-2 Nov pilot (training period)
import datetime as _dt
_d = lambda day, h=0, m=0: _dt.datetime(2026, 11, day, h, m).strftime("%Y-%m-%dT%H:%M:%SZ")
# one window per UTC day (end padded by 30 min for passes that cross midnight; duplicates are removed by id at load time)
WINDOWS = [("01a", _d(1), _d(1, 10, 30))] + [(f"{k:02d}", _d(k), _d(k + 1, 0, 30)) for k in range(3, 15)]
KEEP = ["id","start","end","ground_station","norad_cat_id","transmitter_uuid","transmitter_mode","transmitter_baud",
        "transmitter_downlink_low","status","waterfall_status","station_lat","station_lng","station_alt",
        "rise_azimuth","set_azimuth","max_altitude","client_version","tle1","tle2"]
API = "https://network.satnogs.org/api/observations/"

def run(out):
    os.makedirs(out, exist_ok=True)
    sp = os.path.join(out, "state.json")
    state = json.load(open(sp)) if os.path.exists(sp) else {"done": [], "next": {}, "pages": 0, "rows": 0}
    s = requests.Session(); s.headers["User-Agent"] = "academic-research-download"
    log = lambda m: (print(m), open(os.path.join(out, "download.log"), "a").write(
        dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds") + " " + m + "\n"))
    pages = rows = 0; wait = None; fails = 0
    for w, a, b in WINDOWS:
        for sat in SATS:
            key = f"{sat}_{w}"
            if key in state["done"] or wait: continue
            url = state["next"].get(key)
            params = None if url else {"norad_cat_id": sat, "start": a, "end": b}
            url = url or API
            while url:
                try:
                    r = s.get(url, params=params, timeout=90)
                    if r.status_code == 429:
                        wait = int(r.headers.get("Retry-After", 3600)); break
                    r.raise_for_status(); data = r.json()
                except requests.RequestException as e:
                    fails += 1; log(f"error {type(e).__name__} on {key}")
                    if fails >= 5: wait = 600; break
                    time.sleep(15); continue
                bad = [x for x in data if x["norad_cat_id"] != sat]
                if bad: raise SystemExit("satellite filter not applied by the API; stopping")
                with open(os.path.join(out, f"sat_{sat}.jsonl"), "a") as fh:
                    for x in data: fh.write(json.dumps({k: x.get(k) for k in KEEP}) + "\n")
                pages += 1; rows += len(data)
                url = r.links.get("next", {}).get("url"); params = None
                if url: state["next"][key] = url
                else: state["done"].append(key); state["next"].pop(key, None)
                state["pages"] += 1; state["rows"] += len(data)
                json.dump(state, open(sp, "w"))
            if wait: break
        if wait: break
    left = len(SATS) * len(WINDOWS) - len(state["done"])
    import glob, gzip
    with gzip.open(os.path.join(os.path.dirname(os.path.abspath(out)), os.path.basename(out) + "_snapshot.jsonl.gz"), "wt") as z:
        for f in sorted(glob.glob(os.path.join(out, "sat_*.jsonl"))):
            z.write(open(f).read())
    log(f"batch pages={pages} rows={rows} total_rows={state['rows']} windows_left={left} retry_after_s={wait}")

if __name__ == "__main__":
    run(os.environ.get("SATNOGS_OUT", "data/raw"))
