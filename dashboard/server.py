"""Tiny dashboard backend: GET /api/state aggregates every log on the pod.
A sampler thread keeps an hour of machine history; a scanner thread counts finished
teacher games straight from the .bin files (end-of-game records carry the final score)."""
import glob, json, os, re, shutil, subprocess, threading, time
from collections import deque
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

RUNS = os.environ.get("RUNS", "/root/runs")
DATA = os.environ.get("DATA", "/root/data")
HERE = os.path.dirname(os.path.abspath(__file__))
CG = "/sys/fs/cgroup"


def jsonl(path, tail=20000):
    try:
        lines = open(path).read().splitlines()[-tail:]
    except FileNotFoundError:
        return []
    out = []
    for l in lines:
        try:
            out.append(json.loads(l))
        except ValueError:
            pass                                  # a line being written right now
    return out


def jfile(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def read(path, cast=int):
    try:
        return cast(open(path).read().split()[0])
    except Exception:
        return None


def gpu():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip()
        n, u, mu, mt, p, t = [x.strip() for x in q.split(",")]
        return dict(name=n, util=float(u), mem_used=float(mu), mem_total=float(mt), power=float(p), temp=float(t))
    except Exception:
        return None


def cpu_quota():
    q, p = read(f"{CG}/cpu/cpu.cfs_quota_us"), read(f"{CG}/cpu/cpu.cfs_period_us")
    return q / p if q and p and q > 0 else os.cpu_count()


def memory():
    use, lim = read(f"{CG}/memory/memory.usage_in_bytes"), read(f"{CG}/memory/memory.limit_in_bytes")
    stat = {}
    try:
        for line in open(f"{CG}/memory/memory.stat"):
            k, v = line.split()
            stat[k] = int(v)
    except Exception:
        pass
    if use is None:
        return None
    work = use - stat.get("total_inactive_file", 0)          # what docker/k8s call the working set
    return dict(used=work, rss=stat.get("total_rss"), cache=stat.get("total_cache"), limit=lim)


PROCS = [("teacher_d4", re.compile(r"2048b? -d 4 .*-o /root/data/teacher")), ("teacher_d3", re.compile(r"2048b? -d 3 .*-o /root/data/teacher")),
         ("labellers", re.compile(r"2048b? .*-B ")),
         ("trainer", re.compile(r"reflex\.train")), ("evaluator", re.compile(r"reflex\.evaluate")),
         ("dagger", re.compile(r"reflex\.dagger")), ("watchdog", re.compile(r"watchdog\.py"))]


def procs():
    n = {k: 0 for k, _ in PROCS}
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            cmd = open(p, "rb").read().replace(b"\0", b" ").decode(errors="ignore")
        except Exception:
            continue
        for k, rx in PROCS:
            if rx.search(cmd):
                n[k] += 1
                break
    return n


# ---------------------------------------------------------------- machine history
HIST = deque(maxlen=720)                     # 5 s samples, one hour
_last = {}


def sample():
    t = time.time()
    use = read(f"{CG}/cpu/cpuacct.usage")    # ns of CPU time used by this container
    cores = None
    if use is not None and _last.get("use") is not None:
        cores = (use - _last["use"]) / 1e9 / (t - _last["t"])
    _last.update(use=use, t=t)
    g, m = gpu() or {}, memory() or {}
    du = shutil.disk_usage("/root")
    HIST.append(dict(t=t, gpu=g.get("util"), gmem=g.get("mem_used"), power=g.get("power"), temp=g.get("temp"),
                     cpu=cores, ram=m.get("used"), disk=du.used))


def sampler():
    while True:
        try:
            sample()
        except Exception:
            pass
        time.sleep(5)


# ---------------------------------------------------------------- teacher games from the data itself
POOLS = {"d3": f"{DATA}/teacher/*.bin", "d4": f"{DATA}/teacher4/*.bin"}
TEACH = {k: dict(games=0, scores=[], maxtile={}, states=0, files=0) for k in POOLS}
_offsets = {}


def scan_teacher(pool):
    import numpy as np
    rec = np.dtype([("ranks", "u1", 16), ("move", "u1"), ("vtype", "u1"), ("pad", "<u2"),
                    ("value", "<f4"), ("score", "<i4"), ("seed", "<u4")])
    T = TEACH[pool]
    files = sorted(glob.glob(POOLS[pool]))
    states = 0
    for f in files:
        size = os.path.getsize(f) // 32 * 32
        states += size // 32
        off = _offsets.get(f, 0)
        while off < size:                    # read new records in 64 MB chunks
            n = min(size - off, 1 << 26)
            raw = np.fromfile(f, dtype=rec, count=n // 32, offset=off)
            end = raw[raw["move"] == 255]
            T["scores"].extend(int(s) for s in end["score"])
            for t in end["ranks"].max(1):
                T["maxtile"][int(t)] = T["maxtile"].get(int(t), 0) + 1
            off += n
        _offsets[f] = off
    T.update(games=len(T["scores"]), files=len(files))
    T["states"] = states - T["games"]


def scanner():
    while True:
        for pool in POOLS:
            try:
                scan_teacher(pool)
            except Exception:
                pass
        time.sleep(20)


def pool_stats(T):
    s = sorted(T["scores"])
    n = len(s)
    rate = lambda k: sum(v for t, v in T["maxtile"].items() if t >= k) / n if n else None
    return dict(games=n, states=T["states"], files=T["files"],
                mean_score=sum(s) / n if n else None, median_score=s[n // 2] if n else None, max_score=s[-1] if n else None,
                **{f"rate_{2 ** k}": rate(k) for k in range(11, 17)})


def teacher():
    dag = glob.glob(f"{DATA}/dagger/*.bin")
    out = {k: pool_stats(T) for k, T in TEACH.items()}
    out["dagger"] = dict(states=sum(os.path.getsize(f) for f in dag) // 32, files=len(dag),
                         rounds=len({os.path.basename(f).split("_")[0] for f in dag}))
    return out


def state():
    train = []
    for f in sorted(glob.glob(f"{RUNS}/*/train.jsonl")):
        rows = jsonl(f)
        steps = [r for r in rows if "step" in r and "event" not in r]
        every = max(1, len(steps) // 700)
        evals = [r for r in steps if any(k.endswith("_val_acc") for k in r)]   # keep every held-out row
        thin = steps[::every] + steps[-1:]
        merged = {r["step"]: r for r in thin + evals}
        events = [r for r in rows if "event" in r]
        train.append(dict(run=f.split("/")[-2], rows=[merged[k] for k in sorted(merged)], events=events[-4:]))
    m = memory()
    du = shutil.disk_usage("/root")
    return dict(now=time.time(), budget=jfile(f"{RUNS}/budget.json"), gpu=gpu(),
                cpu=dict(quota=cpu_quota(), used=HIST[-1]["cpu"] if HIST else None, load=os.getloadavg()[0]),
                mem=m, disk=dict(used=du.used, total=du.total), procs=procs(), hist=list(HIST),
                teacher=teacher(), train=train, eval=jsonl(f"{RUNS}/eval.jsonl"), dagger=jsonl(f"{RUNS}/dagger.jsonl"),
                live=jfile(f"{RUNS}/live.json"), notes=jfile(f"{RUNS}/notes.json"),
                wrap_up=os.path.exists(f"{RUNS}/WRAP_UP"))


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=HERE, **k)

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/api/state"):
            body = json.dumps(state()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()


if __name__ == "__main__":
    threading.Thread(target=sampler, daemon=True).start()
    threading.Thread(target=scanner, daemon=True).start()
    port = int(os.environ.get("PORT", 8000))
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
