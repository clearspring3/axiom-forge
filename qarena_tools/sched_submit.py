"""Wait until a UTC time, re-check the leaderboard, then submit if we still beat #1 on the primary keys."""
import json, os, sys, time, urllib.request, subprocess, datetime
board, inst, path, when, note = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
T = open(os.path.expanduser("~/.config/qarena/token")).read().strip()
H = {"Authorization": f"Bearer {T}", "User-Agent": "axiom-forge/clearspring3"}
target = datetime.datetime.strptime(when, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
while datetime.datetime.now(datetime.timezone.utc) < target:
    time.sleep(60)
lb = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://qarena.ai/api/v0/leaderboard/{board}/{inst}", headers=H), timeout=30).read())
top = lb["best_per_user"][0]
print("top now", top["user"], top["score"], flush=True)
mine = json.load(open(sys.argv[6]))  # our score dict
order = [k for k, _ in json.load(open('/home/winterresearch/qarena_kiro_work/boards.json'))['boards'][board]['order']]
ts = tuple(top["score"][k] for k in order); ms = tuple(mine[k] for k in order)
if top["user"] == "clearspring3" or ms < ts:
    if top["user"] != "clearspring3":
        r = subprocess.run(["python3", os.path.expanduser("~/qarena_work/submit_qarena.py"), board, inst, path, note], capture_output=True, text=True)
        print(r.stdout, r.stderr, flush=True)
else:
    print("not better any more; skipped", flush=True)
