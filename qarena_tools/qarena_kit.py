"""qarena_kit: one client for the QArena workflow (standings, our submission windows, exact verify, compare, gated submit).

    python3 qarena_kit.py slots <board>                      # submissions left today / this 7-day window
    python3 qarena_kit.py top <board> [instance]             # current #1 and #2
    python3 qarena_kit.py check <board> <instance> <file>    # official local verify + compare with live #1
    python3 qarena_kit.py submit <board> <instance> <file> [note]   # verify, re-check live #1, respect limits, submit, poll

Limits enforced client-side (server is authoritative): 3 per board per UTC day, 5 per board per rolling 7 days.
Scores are compared exactly: hexfrac {"num","den"} values become Fractions; the board's "order" gives keys and directions.
"""
import datetime, glob, json, os, subprocess, sys, time, urllib.error, urllib.request
from fractions import Fraction

API = "https://qarena.ai/api/v0/"
UA = "axiom-forge/clearspring3"
USER = "clearspring3"
TOKEN = open(os.path.expanduser("~/.config/qarena/token")).read().strip()
H = {"Authorization": f"Bearer {TOKEN}", "User-Agent": UA}
VERIFIER_ROOTS = [os.path.expanduser("~/qarena_kiro_work/verif"), os.path.expanduser("~/qarena_asm_work/qarena_verifiers")]
DAILY, WEEKLY = 3, 5


def get(path, raw=False, timeout=60):
    url = path if path.startswith("http") else API + path
    data = urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=timeout).read()
    return data if raw else json.loads(data)


_boards = None
def boards():
    global _boards
    if _boards is None:
        _boards = get("boards")["boards"]
    return _boards


def val(x):
    if isinstance(x, dict) and "num" in x:
        return Fraction(int(x["num"], 16), int(x["den"], 16))
    return x


def better(a, b, order):
    """True iff score a strictly beats score b in the board's lexicographic order."""
    for k, d in order:
        x, y = val(a.get(k)), val(b.get(k))
        if x == y:
            continue
        if x is None or y is None:
            return False
        return x < y if d == "min" else x > y
    return False


def leaderboard(board, inst):
    return get(f"leaderboard/{board}/{inst}")


def my_submissions(board, since_days=8):
    """Our submissions on a board, newest first, scanning submission numbers downward."""
    lbs = [leaderboard(board, i) for i in boards()[board]["instances"][:1]]
    hi = max([x["number"] for lb in lbs for x in lb.get("record_progression", []) + lb.get("best_per_user", [])] + [1])
    cutoff = (datetime.datetime.utcnow() - datetime.timedelta(days=since_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out, miss, n = [], 0, hi + 60
    while n > 0 and miss < 60:
        try:
            s = get(f"submission/{board}/{n}", timeout=20)
        except Exception:
            s = None
        if s and "user" in s:
            miss = 0
            if s["created"] < cutoff:
                break
            if s["user"] == USER:
                out.append(s)
        else:
            miss += 1
        n -= 1
    return out


def slots(board):
    now = datetime.datetime.utcnow()
    subs = my_submissions(board)
    day = now.strftime("%Y-%m-%d")
    wk = (now - datetime.timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
    used_day = sum(1 for s in subs if s["created"].startswith(day))
    in_week = sorted(s["created"] for s in subs if s["created"] >= wk)
    nxt = None
    if len(in_week) >= WEEKLY:
        t0 = datetime.datetime.strptime(in_week[len(in_week) - WEEKLY], "%Y-%m-%dT%H:%M:%SZ")
        nxt = (t0 + datetime.timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"today_left": max(0, DAILY - used_day), "week_left": max(0, WEEKLY - len(in_week)), "next_weekly_free": nxt,
            "recent": [(s["instance"], s["created"], s["status"]) for s in subs[:10]]}


def verifier(board):
    for root in VERIFIER_ROOTS:
        g = glob.glob(f"{root}/{board}/*/verifiers/run_one.py")
        if g:
            return g[0]
    return None


def verify(board, inst, path, timeout=900):
    v = verifier(board)
    if not v:
        return {"status": "error", "detail": "no local verifier bundle"}
    r = subprocess.run(["python3", v, board, inst, path], capture_output=True, text=True, timeout=timeout)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"status": "error", "detail": (r.stdout + r.stderr)[-400:]}


def check(board, inst, path):
    res = verify(board, inst, path)
    lb = leaderboard(board, inst)["best_per_user"]
    top = lb[0] if lb else None
    win = res.get("status") == "accepted" and (top is None or top["user"] == USER or better(res["score"], top["score"], boards()[board]["order"]))
    return res, top, win


def submit(board, inst, path, note=None):
    res, top, win = check(board, inst, path)
    if res.get("status") != "accepted":
        return {"skipped": "local verify failed", "result": res}
    if top and top["user"] == USER and not better(res["score"], top["score"], boards()[board]["order"]):
        return {"skipped": "we already hold #1 with an equal or better file"}
    if not win:
        return {"skipped": "does not beat live #1", "top": top}
    sl = slots(board)
    if sl["today_left"] == 0 or sl["week_left"] == 0:
        return {"skipped": "rate limit", "slots": sl}
    req = urllib.request.Request(f"{API}submit/{board}/{inst}", data=open(path, "rb").read(), method="POST",
                                 headers=dict(H, **{"Content-Type": "application/json"}))
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=120).read())
    except urllib.error.HTTPError as e:
        return {"error": e.code, "body": e.read().decode()[:300]}
    sid = r.get("id")
    for _ in range(120):
        time.sleep(3)
        st = get(f"submission/{sid}")
        if st.get("status") not in ("queued", "pending", "running", "verifying"):
            if st.get("status") == "accepted" and note:
                try:
                    urllib.request.urlopen(urllib.request.Request(f"{API}submission/{sid}/note", data=json.dumps({"note": note}).encode(),
                                                                  method="POST", headers=dict(H, **{"Content-Type": "application/json"})), timeout=30)
                except Exception:
                    pass
            return {"id": sid, "status": st.get("status"), "score": st.get("score")}
    return {"id": sid, "status": "timeout"}


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "slots":
        print(json.dumps(slots(sys.argv[2]), indent=1))
    elif cmd == "top":
        insts = sys.argv[3:] or boards()[sys.argv[2]]["instances"]
        for i in insts:
            L = leaderboard(sys.argv[2], i)["best_per_user"]
            print(i, [(x["user"], {k: (float(val(v)) if isinstance(v, dict) else v) for k, v in x["score"].items()}) for x in L[:2]])
    elif cmd == "check":
        res, top, win = check(*sys.argv[2:5])
        print("WIN" if win else "no", res.get("status"), res.get("score"), "| #1", top and top["user"], top and top["score"])
    elif cmd == "submit":
        print(json.dumps(submit(*sys.argv[2:5], note=sys.argv[5] if len(sys.argv) > 5 else None), default=str)[:600])
