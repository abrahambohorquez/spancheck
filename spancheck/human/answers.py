"""Human answers from the viewer's log, and the human-time ledger.

The viewer writes one json line per answer: {item_id, answer, seconds, timestamp, session, kind, ...}. The queue's map
file (written by `spancheck queue`) links each item id to its ray and node indices: {id: {z, theta, iA, iB, kind,
band?}}. Map files from the original research scripts (`franja` instead of `band`) are accepted.
"""
import json
from collections import defaultdict
import os


def node_index(nodes):
    """(z, theta, i) -> node id."""
    return {(float(x["z"]), float(x["theta"]), int(x["i"])): k for k, x in enumerate(nodes)}


def read_answers(path, mapping, band, idx):
    """Last numeric answer per item -> list of dict(item, a, b, d, seg, t, kind), sorted by timestamp.

    d = answer + 1: the viewer asks how many sheets lie strictly between A and B; the winding difference is one more.
    band: keep only the items of this band (None = all)."""
    last = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                last[r["item_id"]] = r
    out = []
    for iid, r in last.items():
        m = mapping.get(iid)
        item_band = None if m is None else m.get("band", m.get("franja"))
        if m is None or (band and item_band not in (None, band)) or not str(r["answer"]).isdigit():
            continue
        a = idx.get((float(m["z"]), float(m["theta"]), int(m["iA"])))
        b = idx.get((float(m["z"]), float(m["theta"]), int(m["iB"])))
        if a is not None and b is not None:
            out.append(dict(item=iid, a=a, b=b, d=int(r["answer"]) + 1, seg=float(r.get("seconds") or 0),
                            t=r.get("timestamp", ""), kind=r.get("kind", m.get("kind"))))
    return sorted(out, key=lambda x: x["t"])


def ledger(path):
    """Human time from the viewer log: total, per session and per kind; practice (with feedback) is reported apart."""
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    sessions = defaultdict(lambda: dict(seconds=0.0, answers=0, start=None, end=None))
    kind = defaultdict(float)
    for r in rows:
        s = sessions[r.get("session", "?")]
        s["seconds"] += float(r.get("seconds") or 0)
        s["answers"] += 1
        t = r.get("timestamp")
        if t:
            s["start"] = min(filter(None, [s["start"], t]))
            s["end"] = max(filter(None, [s["end"], t]))
        kind[r.get("kind", "?")] += float(r.get("seconds") or 0)
    tut = path[:-6] + ".tutorial.jsonl" if path.endswith(".jsonl") else ""
    if os.path.exists(tut):
        with open(tut, encoding="utf-8") as fh:
            practice = sum(float(json.loads(x).get("seconds") or 0) for x in fh if x.strip())
    else:
        practice = 0.0
    total = sum(s["seconds"] for s in sessions.values())
    return dict(definition="seconds with an item on screen, summed over all answers (revisits included); practice "
                           "with feedback is reported separately",
                total_seconds=round(total, 1), total_hours=round(total / 3600, 4), answers=len(rows),
                items=len({r["item_id"] for r in rows}), seconds_by_kind={k: round(v, 1) for k, v in kind.items()},
                practice_seconds=round(practice, 1), sessions=dict(sessions))
