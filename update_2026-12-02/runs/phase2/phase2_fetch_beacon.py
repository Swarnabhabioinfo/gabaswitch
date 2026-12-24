"""Phase 2: read the NIST Randomness Beacon 2.0 pulse that the frozen plan names, and save it as the plan says.

PLAN.md section 3.3 and PHASE2.md section 3. P is the outputValue of the FIRST pulse whose timeStamp is at or after
T = T_f + 24 h = 2026-12-03T14:28:26Z. This script:
  - refuses to run before T, and refuses if any output file already exists (nothing is overwritten);
  - reads NIST only (drand is used only if NIST is unavailable by the plan's rule, which this script does not decide);
  - asks for the pulse at the first whole minute at or after T, then walks the chain by pulse index until it holds a
    pulse with timeStamp >= T whose predecessor (pulse index - 1, same chain) has timeStamp < T;
  - saves both pulses byte for byte as served (results/exp75_beacon_pulse.json, results/exp75_beacon_pulse_prev.json);
  - logs every request (UTC time, address, HTTP status, error) to update_2026-12-02/runs/phase2/beacon_requests.jsonl
    (append-only, kept across runs) and, on success, writes all of them to results/exp75_beacon_attempts.json.
Requests carry no name, e-mail address or project detail.

usage: python3 -B -I phase2_fetch_beacon.py [--offline-test]
"""
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
BASE = "https://beacon.nist.gov/beacon/2.0"
T = dt.datetime(2026, 12, 3, 14, 28, 26, tzinfo=dt.timezone.utc)
OUT_PULSE = os.path.join(ROOT, "results/exp75_beacon_pulse.json")
OUT_PREV = os.path.join(ROOT, "results/exp75_beacon_pulse_prev.json")
OUT_ATT = os.path.join(ROOT, "results/exp75_beacon_attempts.json")
REQLOG = os.path.join(ROOT, "update_2026-12-02/runs/phase2/beacon_requests.jsonl")
UA = "Mozilla/5.0 (compatible; beacon-reader/1.0)"


def utc_now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def ts_of(p):
    return dt.datetime.fromisoformat(p["timeStamp"].replace("Z", "+00:00"))


def parse(raw):
    j = json.loads(raw.decode("utf-8"))
    return j.get("pulse", j)


class Net:
    def __init__(self, log_path):
        self.log_path = log_path
        self.session = []

    def get(self, url):
        rec = {"utc": utc_now(), "url": url, "http_status": None, "error": None}
        raw = None
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                rec["http_status"] = r.status
                raw = r.read()
        except urllib.error.HTTPError as e:
            rec["http_status"] = e.code
            rec["error"] = f"HTTPError {e.code} {e.reason}"
        except Exception as e:  # network down, timeout, TLS
            rec["error"] = f"{type(e).__name__}: {e}"
        self._log(rec)
        return raw

    def _log(self, rec):
        self.session.append(rec)
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        with open(self.log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


def first_minute_at_or_after(t):
    m = t.replace(second=0, microsecond=0)
    return m if m == t else m + dt.timedelta(minutes=1)


def locate(net):
    """Return (raw_pulse, pulse, raw_prev, prev) for the first pulse with timeStamp >= T, or raise RuntimeError."""
    ms = int(first_minute_at_or_after(T).timestamp() * 1000)
    raw = net.get(f"{BASE}/pulse/time/{ms}")
    if raw is None:
        raw = net.get(f"{BASE}/pulse/last")
    if raw is None:
        raise RuntimeError("no pulse could be read (time query and last pulse both failed)")
    p = parse(raw)
    # walk forward while the pulse is before T
    steps = 0
    while ts_of(p) < T:
        steps += 1
        if steps > 600:
            raise RuntimeError("walked forward 600 pulses without reaching T")
        nxt = net.get(f"{BASE}/chain/{p['chainIndex']}/pulse/{int(p['pulseIndex']) + 1}")
        if nxt is None:
            raise RuntimeError(f"could not read pulse {int(p['pulseIndex']) + 1} of chain {p['chainIndex']}")
        raw, p = nxt, parse(nxt)
    # walk back while the predecessor is also at or after T
    steps = 0
    while True:
        steps += 1
        if steps > 600:
            raise RuntimeError("walked back 600 pulses without finding a predecessor before T")
        if int(p["pulseIndex"]) <= 1:
            raise RuntimeError("the pulse is the first of a new chain; read the last pulse of the previous chain "
                               "by hand, as PHASE2.md section 3 says, and record it")
        q_raw = net.get(f"{BASE}/chain/{p['chainIndex']}/pulse/{int(p['pulseIndex']) - 1}")
        if q_raw is None:
            raise RuntimeError(f"could not read pulse {int(p['pulseIndex']) - 1} of chain {p['chainIndex']}")
        q = parse(q_raw)
        if ts_of(q) < T:
            return raw, p, q_raw, q
        raw, p = q_raw, q


def write_new(path, data):
    with open(path, "xb") as fh:  # fails if the file exists
        fh.write(data)


def main(net, offline=False):
    if not offline:
        if dt.datetime.now(dt.timezone.utc) < T:
            sys.exit(f"REFUSED: it is before {T.isoformat()}")
        for f in (OUT_PULSE, OUT_PREV, OUT_ATT):
            if os.path.exists(f):
                sys.exit(f"REFUSED: {f} exists; never overwritten")
    raw, p, q_raw, q = locate(net)
    ov = str(p["outputValue"]).strip()
    if len(ov) != 128 or any(c not in "0123456789abcdefABCDEF" for c in ov):
        raise RuntimeError("outputValue is not 128 hexadecimal characters")
    if int(q["pulseIndex"]) != int(p["pulseIndex"]) - 1 or q["chainIndex"] != p["chainIndex"]:
        raise RuntimeError("the predecessor is not pulse index - 1 of the same chain")
    summary = {"pulse": {k: p.get(k) for k in ("chainIndex", "pulseIndex", "timeStamp", "outputValue")},
               "previous": {k: q.get(k) for k in ("chainIndex", "pulseIndex", "timeStamp")},
               "T": T.strftime("%Y-%m-%dT%H:%M:%SZ")}
    if offline:
        return summary
    write_new(OUT_PULSE, raw)
    write_new(OUT_PREV, q_raw)
    all_req = [json.loads(ln) for ln in open(REQLOG)]
    write_new(OUT_ATT, (json.dumps(all_req, indent=1) + "\n").encode())
    print(json.dumps(summary, indent=1))
    print("saved:", OUT_PULSE, OUT_PREV, OUT_ATT)
    return summary


class FakeNet(Net):
    """Offline test: a chain whose pulses are one minute apart; optional gap and odd time-query behaviour."""
    def __init__(self, mode):
        super().__init__(log_path=os.devnull)
        self.mode = mode
        start = dt.datetime(2026, 12, 3, 14, 20, tzinfo=dt.timezone.utc)
        self.pulses = {}
        for i in range(1000, 1020):
            t = start + dt.timedelta(minutes=i - 1000)
            if mode == "gap" and t == dt.datetime(2026, 12, 3, 14, 29, tzinfo=dt.timezone.utc):
                continue
            self.pulses[i] = {"chainIndex": 2, "pulseIndex": i, "timeStamp": t.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                              "outputValue": f"{i:0128x}"}
        if mode == "gap":  # renumber so indices stay contiguous, as a real chain would
            vals = sorted(self.pulses.values(), key=lambda v: v["timeStamp"])
            self.pulses = {}
            for k, v in enumerate(vals):
                v = dict(v, pulseIndex=1000 + k)
                self.pulses[1000 + k] = v

    def _log(self, rec):
        self.session.append(rec)

    def get(self, url):
        self._log({"url": url})
        tail = url[len(BASE):]
        if tail.startswith("/pulse/time/"):
            if self.mode == "time404":
                return None
            ms = int(tail.rsplit("/", 1)[1])
            t = dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc)
            cands = [v for v in self.pulses.values() if ts_of(v) <= t] if self.mode == "time_before" else \
                [v for v in self.pulses.values() if ts_of(v) >= t]
            if not cands:
                return None
            v = max(cands, key=ts_of) if self.mode == "time_before" else min(cands, key=ts_of)
            if self.mode == "time_before":
                v = self.pulses[v["pulseIndex"] - 2]  # deliberately earlier than T
            return json.dumps({"pulse": v}).encode()
        if tail == "/pulse/last":
            v = self.pulses[max(self.pulses)]
            return json.dumps({"pulse": v}).encode()
        if tail.startswith("/chain/"):
            parts = tail.split("/")
            i = int(parts[4])
            return json.dumps({"pulse": self.pulses[i]}).encode() if i in self.pulses else None
        return None


if __name__ == "__main__":
    if "--offline-test" in sys.argv:
        for mode in ("exact", "time404", "time_before", "gap"):
            s = main(FakeNet(mode), offline=True)
            print(mode, s["pulse"]["timeStamp"], s["pulse"]["pulseIndex"], "prev", s["previous"]["timeStamp"])
        sys.exit(0)
    try:
        main(Net(REQLOG))
    except RuntimeError as e:
        print("STOPPED:", e)
        sys.exit(2)
