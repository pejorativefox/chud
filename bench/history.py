#!/usr/bin/env python3
"""chud speed history across commits, with llama.cpp as the baseline.

Subcommands (data lives in ~/.cache/chud-bench, override with CHUD_BENCH_DIR):
  build    export every commit with `git archive` and build it (CPU only)
  history  short benchmark (~3.5k-token prompt + 512 generated tokens) per profile
           and commit, plus llama.cpp at the closest settings          (GPU)
  depth    decode/prefill speed vs context depth at the newest commit,
           chud --serve against llama-server                           (GPU)
  report   write history.csv and depth.csv from results.jsonl
  plan     list what `history` / `depth` would run, and an estimate (no GPU)

Every chud commit runs with the settings it shipped with (its own profile JSON or
run script): older builds used more VRAM, so today's cache sizes would not fit
them. Each GPU run samples VRAM/GTT from sysfs and flags spills to system memory.
GPU subcommands refuse to start while another chud or llama.cpp process is alive.
"""
import argparse, concurrent.futures as cf, json, os, re, shutil, subprocess, sys
import threading, time, urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("CHUD_BENCH_DIR", Path.home() / ".cache/chud-bench"))
SRC = DATA / "src"            # one exported + built tree per commit
RESULTS = DATA / "results.jsonl"
LOGS = DATA / "logs"
PROMPTS = DATA / "prompts"

MODELS = Path.home() / "models"
IQ2 = MODELS / "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
IQ3 = MODELS / "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
EXL3 = MODELS / "Qwen4-35B-A3B-EXL3-16GB"
# ~/models/llama.cpp-bin (build 12649) cannot load Qwen4 ("unknown pre-tokenizer type: qwen4");
# b12977 is the build ~/models/run-qwen4-35b.sh uses.
LLAMA_SERVER = MODELS / "UD-IQ3_XXS/llama.cpp-b12977-vulkan/llama-b12977/llama-server"

FIRST = "2b128c5"   # first commit that runs Qwen4 (b912ac3 is the plan only)
LAST = "d7fc4cd"

# min_commit: oldest commit that supports the profile.
# files: where that profile's settings live over time (newest wins).
# default: settings for commits older than every file above.
PROFILES = {
    "iq2-128k": dict(model=IQ2, ctx=131072, min_commit=FIRST, llama_model=IQ2,
                     files=["run-qwen4-128k.sh", "profiles/qwen4-iq2-128k.json"], default_cache=3072),
    "iq2-256k": dict(model=IQ2, ctx=262144, min_commit="fa07913", llama_model=IQ2,
                     files=["run-qwen4-256k.sh", "profiles/qwen4-iq2-256k.json"], default_cache=2816),
    "iq3-256k": dict(model=IQ3, ctx=262144, min_commit="fa07913", llama_model=IQ3,
                     files=["run-qwen4-iq3.sh", "profiles/qwen4-iq3-256k.json"], default_cache=2560),
    "exl3-128k": dict(model=EXL3, ple=IQ2, ctx=131072, min_commit="97f7810", llama_model=IQ2,
                      files=["run-qwen4-exl3.sh", "profiles/qwen4-exl3-128k.json"], default_cache=3584),
    "exl3-256k": dict(model=EXL3, ple=IQ2, ctx=262144, min_commit="a037abc", llama_model=IQ2,
                      files=["run-qwen4-exl3-256k.sh", "profiles/qwen4-exl3-256k.json"], default_cache=2816),
}

GEN_TOKENS = 512
SHORT_PROMPT_CHARS = 13000      # ~3.5k tokens of README text
INSTRUCTION = ("Rewrite the following document as a detailed technical tutorial, "
               "covering every section in order:\n\n")
CHUD_PORT, LLAMA_PORT = 18095, 18094


# ---------------------------------------------------------------- helpers
def git(*a, cwd=REPO):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout


def commits():
    out = git("log", "--reverse", "--format=%h|%ad|%s", "--date=iso-strict", f"{FIRST}^..{LAST}")
    return [dict(zip(("sha", "date", "subject"), l.split("|", 2))) for l in out.splitlines()]


def is_ancestor(a, b):
    return subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=REPO).returncode == 0


def file_at(sha, path):
    r = subprocess.run(["git", "show", f"{sha}:{path}"], cwd=REPO, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def has_flag(sha, flag):
    src = file_at(sha, "src/main.odin") or ""
    return f'"{flag}"' in src


def settings_at(sha, prof):
    """Cache size and prefill chunk the profile shipped with at this commit."""
    p = PROFILES[prof]
    cache, chunk, source = p["default_cache"], None, "default"
    for f in p["files"]:
        txt = file_at(sha, f)
        if not txt:
            continue
        m = (re.search(r'"moe_cache_mib"\s*:\s*(\d+)', txt) or re.search(r"MOE_CACHE_MIB:-(\d+)", txt)
             or re.search(r"--moe-cache-mib\s+(\d+)", txt))
        if m:
            cache, source = int(m.group(1)), f
        c = re.search(r'"prefill_chunk"\s*:\s*(\d+)', txt) or re.search(r"--prefill-chunk\s+(\d+)", txt)
        chunk = int(c.group(1)) if c else None
    return dict(cache=cache, chunk=chunk, settings_from=source)


def short_prompt():
    PROMPTS.mkdir(parents=True, exist_ok=True)
    f = PROMPTS / "short.txt"
    if not f.exists():   # frozen once, so every run sees the same text
        doc = file_at(LAST, "README.md")[:SHORT_PROMPT_CHARS]
        f.write_text(INSTRUCTION + doc)
    return f.read_text()


def depth_prompt(tokens):
    """About `tokens` tokens of chud source text (code averages ~3.3 chars/token)."""
    PROMPTS.mkdir(parents=True, exist_ok=True)
    f = PROMPTS / f"depth-{tokens}.txt"
    if not f.exists():
        files = git("ls-tree", "-r", "--name-only", LAST).split()
        corpus = "".join(f"\n\n// ===== {p} =====\n" + (file_at(LAST, p) or "")
                         for p in files if p.endswith((".odin", ".comp", ".glsl", ".c", ".md")))
        need = int(tokens * 3.3)
        body = (corpus * (need // len(corpus) + 1))[:need]
        f.write_text(body + "\n\nExplain in detail what the code above does, file by file.")
    return f.read_text()


def append_result(rec):
    DATA.mkdir(parents=True, exist_ok=True)
    with RESULTS.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")


def done_keys():
    keys = set()
    if RESULTS.exists():
        for l in RESULTS.open():
            r = json.loads(l)
            if r.get("ok"):
                keys.add(r["key"])
    return keys


# ---------------------------------------------------------------- GPU guard + VRAM sampling
def card_dir():
    for d in sorted(Path("/sys/class/drm").glob("card*/device")):
        if (d / "mem_info_vram_used").exists():
            return d
    return None


def read_mib(name):
    d = card_dir()
    return int((d / name).read_text()) // (1 << 20) if d else -1


def gpu_busy():
    r = subprocess.run(["pgrep", "-af", r"(^|/)(chud|llama-server|llama-cli|llama-completion|llama-bench)( |$)"],
                       capture_output=True, text=True)
    return [l for l in r.stdout.splitlines() if str(os.getpid()) not in l.split()[0]]


class MemSampler:
    def __init__(self):
        self.peak_vram = self.peak_gtt = 0
        self.base_gtt = read_mib("mem_info_gtt_used")
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(0.25):
            self.peak_vram = max(self.peak_vram, read_mib("mem_info_vram_used"))
            self.peak_gtt = max(self.peak_gtt, read_mib("mem_info_gtt_used"))

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()

    def summary(self):
        # GTT also holds pinned staging buffers, so growth alone is not a spill:
        # it only counts when VRAM was full at the same time.
        grow = self.peak_gtt - self.base_gtt
        full = self.peak_vram >= read_mib("mem_info_vram_total") - 128
        return dict(peak_vram_mib=self.peak_vram, gtt_growth_mib=grow, spill=full and grow > 256)


def require_free_gpu():
    busy = gpu_busy()
    if busy:
        sys.exit("GPU in use, not starting:\n  " + "\n  ".join(busy))


# ---------------------------------------------------------------- parsing
PERF = re.compile(r"\[perf\] prefill: (\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s\) \| "
                  r"decode: (\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s\)")
MTP = re.compile(r"\[mtp\]\s+steps=(\d+).*?accepted=\d+ \(([\d.]+)%\) \| avg_tok/step=([\d.]+) \| "
                 r"draft=([\d.]+)ms verify=([\d.]+)ms")
SRV = re.compile(r"\[server\] POST /v1/chat/completions \| prompt=(\d+) \(cached=(\d+), new=(\d+) in "
                 r"(\d+)ms, ([\d.]+) tok/s\) \| gen=(\d+)/\d+ in (\d+)ms \(([\d.]+) tok/s\)")


def parse_chud_bench(out):
    m = PERF.search(out)
    if not m:
        return None
    r = dict(prompt_tokens=int(m[1]), prefill_tps=float(m[3]), gen_tokens=int(m[4]), decode_tps=float(m[6]))
    t = MTP.search(out)
    if t:
        r.update(accept_pct=float(t[2]), tok_per_step=float(t[3]), draft_ms=float(t[4]), verify_ms=float(t[5]))
    return r


# ---------------------------------------------------------------- build (CPU only)
def build_one(c):
    d = SRC / c["sha"]
    if (d / ".built").exists():
        return c["sha"], "cached"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    arc = subprocess.run(["git", "archive", c["sha"]], cwd=REPO, check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(d)], input=arc, check=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / f"build-{c['sha']}.log").open("w") as log:
        r = subprocess.run(["./build.sh"], cwd=d, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not (d / "chud").exists():
        return c["sha"], f"FAILED (see {LOGS}/build-{c['sha']}.log)"
    (d / ".built").write_text(time.ctime())
    return c["sha"], "built"


def cmd_build(a):
    cs = [c for c in commits() if not a.only or c["sha"] in a.only]
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for sha, status in ex.map(build_one, cs):
            print(f"{sha} {status}", flush=True)


# ---------------------------------------------------------------- chud runs
def chud_cmd(sha, prof, s):
    p = PROFILES[prof]
    cmd = ["./chud", "--model", str(p["model"]), "--ctx-size", str(p["ctx"]),
           "--moe-cache-mib", str(s["cache"]), "--threads", "8"]
    if has_flag(sha, "--mtp"):            # commits before 31d5b68 have no speculative decoding
        cmd += ["--mtp", "3"]
    if "ple" in p:
        cmd += ["--ple-gguf", str(p["ple"])]
    if s["chunk"] and has_flag(sha, "--prefill-chunk"):
        cmd += ["--prefill-chunk", str(s["chunk"])]
    env = dict(os.environ)
    if "ple" in p:
        env["CHUD_EXL3_CPU_GGUF"] = "all"     # what the EXL3 profiles set; ignored by older builds
    env["CHUD_PREFIX_CACHE"] = "0"
    return cmd, env


def run_chud_short(c, prof, rep, prompt, timeout):
    sha = c["sha"]
    s = settings_at(sha, prof)
    cmd, env = chud_cmd(sha, prof, s)
    cmd += ["--chat", "--greedy", "--bench", "--max-tokens", str(GEN_TOKENS), "--prompt", prompt]
    log = LOGS / f"history-{prof}-{sha}-{rep}.log"
    t0 = time.time()
    with MemSampler() as mem:
        try:
            r = subprocess.run(cmd, cwd=SRC / sha, env=env, capture_output=True, text=True, timeout=timeout)
            out, rc = r.stdout + r.stderr, r.returncode
        except subprocess.TimeoutExpired as e:
            out, rc = (e.stdout or b"").decode(errors="replace") + "\n[bench] TIMEOUT", -9
    log.write_text(" ".join(cmd[:-1]) + " <prompt>\n\n" + out)
    res = parse_chud_bench(out)
    return dict(kind="history", engine="chud", profile=prof, commit=sha, date=c["date"], subject=c["subject"],
                rep=rep, ok=res is not None and rc == 0, rc=rc, wall_s=round(time.time() - t0, 1),
                **s, **(res or {}), **mem.summary(), log=str(log))


# ---------------------------------------------------------------- llama.cpp runs
def llama_start(prof, ctx, log, cache="auto"):
    p = PROFILES[prof]
    cmd = [str(LLAMA_SERVER), "--model", str(p["llama_model"]), "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
           "--no-ui", "--device", "Vulkan0", "--n-gpu-layers", "99",
           "--load-mode", "mmap", "--lazy-mode", "on", "--cache-ram", "0",
           "--cpu-moe", "--moe-cache-mib", str(cache), "--moe-cache-cpu-share", "0.99",
           "-ot", "per_layer_token_embd=CPU",
           "--ctx-size", str(ctx), "--parallel", "1",
           "--flash-attn", "on", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
           "--batch-size", "2048", "--ubatch-size", "512", "--threads", "8", "--jinja",
           "--spec-type", "draft-mtp", "--spec-draft-ngl", "99", "--spec-draft-n-max", "3",
           "--spec-draft-type-k", "q4_0", "--spec-draft-type-v", "q4_0"]
    fh = open(log, "w")
    fh.write(" ".join(cmd) + "\n\n")
    fh.flush()
    proc = subprocess.Popen(cmd, cwd=LLAMA_SERVER.parent, stdout=fh, stderr=subprocess.STDOUT)
    return proc, fh


def wait_health(port, proc, timeout=600):
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def post(port, path, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stop(proc, fh):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    fh.close()
    time.sleep(3)   # let the driver release VRAM before the next run


def llama_timings(t):
    r = dict(prompt_tokens=t.get("prompt_n"), prefill_tps=t.get("prompt_per_second"),
             gen_tokens=t.get("predicted_n"), decode_tps=t.get("predicted_per_second"))
    if t.get("draft_n"):
        r["accept_pct"] = round(100.0 * t.get("draft_n_accepted", 0) / t["draft_n"], 1)
    return r


def run_llama_short(prof, reps, prompt, timeout):
    p = PROFILES[prof]
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"history-{prof}-llama.log"
    wrapped = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"   # chud --chat, byte for byte
    recs = []
    cache = settings_at(LAST, prof)["cache"]
    with MemSampler() as mem:
        proc, fh = llama_start(prof, p["ctx"], log, cache)
        if not wait_health(LLAMA_PORT, proc):
            stop(proc, fh)
            cache = "auto"
            proc, fh = llama_start(prof, p["ctx"], log.with_suffix(".auto.log"), cache)
        try:
            if not wait_health(LLAMA_PORT, proc):
                return [dict(kind="history", engine="llama.cpp", profile=prof, rep=0, ok=False, log=str(log))]
            for rep in range(reps):
                t = post(LLAMA_PORT, "/completion", dict(prompt=wrapped, n_predict=GEN_TOKENS, temperature=0,
                                                         cache_prompt=False), timeout)["timings"]
                recs.append(dict(kind="history", engine="llama.cpp", profile=prof, rep=rep, ok=True,
                                 model=Path(p["llama_model"]).name, cache=cache, **llama_timings(t)))
        finally:
            stop(proc, fh)
    for r in recs:
        r.update(mem.summary(), log=str(log))
    return recs


# ---------------------------------------------------------------- history
def history_plan(a):
    cs = commits()
    if a.commits:
        cs = [c for c in cs if c["sha"] in a.commits]
    plan = []
    for prof in a.profiles:
        for c in cs:
            if is_ancestor(PROFILES[prof]["min_commit"], c["sha"]):
                plan.append((prof, c))
    return plan


def cmd_history(a):
    prompt = short_prompt()
    plan, done = history_plan(a), done_keys()
    if not a.yes:
        sys.exit("history uses the GPU: pass --yes to run (see `plan` for what it would do)")
    require_free_gpu()
    LOGS.mkdir(parents=True, exist_ok=True)
    for prof in a.profiles:
        key = f"history|llama.cpp|{prof}"
        if a.baseline and key not in done:
            print(f"[{time.strftime('%H:%M:%S')}] llama.cpp {prof}", flush=True)
            for r in run_llama_short(prof, a.reps, prompt, a.timeout):
                r["key"] = key
                append_result(r)
                print("   ", {k: r.get(k) for k in ("ok", "prefill_tps", "decode_tps", "accept_pct", "spill")}, flush=True)
        for p2, c in plan:
            if p2 != prof:
                continue
            key = f"history|chud|{prof}|{c['sha']}"
            if key in done:
                continue
            if not (SRC / c["sha"] / ".built").exists():
                print(f"    skip {c['sha']}: not built")
                continue
            for rep in range(a.reps):
                require_free_gpu()
                r = run_chud_short(c, prof, rep, prompt, a.timeout)
                r["key"] = key
                append_result(r)
                print(f"[{time.strftime('%H:%M:%S')}] {prof} {c['sha']} rep{rep}: ok={r['ok']} "
                      f"prefill={r.get('prefill_tps')} decode={r.get('decode_tps')} verify={r.get('verify_ms')} "
                      f"cache={r['cache']} spill={r['spill']} ({r['wall_s']}s)", flush=True)
                if not r["ok"]:
                    break


# ---------------------------------------------------------------- depth sweep
def run_chud_depth(prof, tokens, prompt, timeout):
    sha = commits()[-1]["sha"]
    s = settings_at(sha, prof)
    cmd, env = chud_cmd(sha, prof, s)
    cmd += ["--serve", "--host", "127.0.0.1", "--port", str(CHUD_PORT), "--greedy", "--stats-interval", "0"]
    log = LOGS / f"depth-{prof}-{tokens}-chud.log"
    fh = open(log, "w")
    fh.write(" ".join(cmd) + "\n\n")
    fh.flush()
    with MemSampler() as mem:
        proc = subprocess.Popen(cmd, cwd=SRC / sha, env=env, stdout=fh, stderr=subprocess.STDOUT)
        try:
            ok = wait_health(CHUD_PORT, proc)
            if ok:
                post(CHUD_PORT, "/v1/chat/completions",
                     dict(messages=[dict(role="user", content=prompt)], max_tokens=GEN_TOKENS, temperature=0,
                          stream=False), timeout)
        finally:
            stop(proc, fh)
    m = SRV.search(log.read_text()) if ok else None
    rec = dict(kind="depth", engine="chud", profile=prof, commit=sha, target_tokens=tokens, ok=m is not None,
               **s, **mem.summary(), log=str(log))
    if m:
        rec.update(prompt_tokens=int(m[1]), prefill_tps=float(m[5]), gen_tokens=int(m[6]), decode_tps=float(m[8]))
    return rec


def run_llama_depth(prof, tokens, prompt, timeout):
    log = LOGS / f"depth-{prof}-{tokens}-llama.log"
    cache = settings_at(LAST, prof)["cache"]
    with MemSampler() as mem:
        proc, fh = llama_start(prof, PROFILES[prof]["ctx"], log, cache)
        if not wait_health(LLAMA_PORT, proc):
            stop(proc, fh)
            cache = "auto"
            proc, fh = llama_start(prof, PROFILES[prof]["ctx"], log.with_suffix(".auto.log"), cache)
        try:
            ok = wait_health(LLAMA_PORT, proc)
            t = post(LLAMA_PORT, "/v1/chat/completions",
                     dict(messages=[dict(role="user", content=prompt)], max_tokens=GEN_TOKENS, temperature=0,
                          cache_prompt=False), timeout).get("timings") if ok else None
        finally:
            stop(proc, fh)
    rec = dict(kind="depth", engine="llama.cpp", profile=prof, target_tokens=tokens, ok=bool(t),
               model=Path(PROFILES[prof]["llama_model"]).name, cache=cache, **mem.summary(), log=str(log))
    if t:
        rec.update(llama_timings(t))
    return rec


def depth_plan(a):
    return [(prof, d) for prof in a.profiles for d in a.depths if d < PROFILES[prof]["ctx"] - GEN_TOKENS - 1024]


def cmd_depth(a):
    if not a.yes:
        sys.exit("depth uses the GPU: pass --yes to run (see `plan` for what it would do)")
    require_free_gpu()
    LOGS.mkdir(parents=True, exist_ok=True)
    done = done_keys()
    if not (SRC / commits()[-1]["sha"] / ".built").exists():
        sys.exit(f"newest commit not built: run `build --only {commits()[-1]['sha']}` first")
    for prof, d in depth_plan(a):
        prompt = depth_prompt(d)
        engines = [("chud", run_chud_depth)] + ([("llama.cpp", run_llama_depth)] if a.baseline else [])
        for name, fn in engines:
            key = f"depth|{name}|{prof}|{d}"
            if key in done:
                continue
            require_free_gpu()
            print(f"[{time.strftime('%H:%M:%S')}] depth {prof} {d} {name}", flush=True)
            r = fn(prof, d, prompt, a.timeout)
            r["key"] = key
            append_result(r)
            print("   ", {k: r.get(k) for k in ("ok", "prompt_tokens", "prefill_tps", "decode_tps", "spill")},
                  flush=True)


# ---------------------------------------------------------------- report / plan
def cmd_report(a):
    import csv
    rows = [json.loads(l) for l in RESULTS.open()] if RESULTS.exists() else []
    best = {}
    for r in rows:
        if not r.get("ok"):
            continue
        k = r["key"]
        if k not in best or (r.get("decode_tps") or 0) > (best[k].get("decode_tps") or 0):
            best[k] = r   # best of the repeats
    cols = ["kind", "engine", "profile", "commit", "date", "subject", "target_tokens", "prompt_tokens",
            "prefill_tps", "decode_tps", "verify_ms", "accept_pct", "tok_per_step", "cache", "chunk",
            "settings_from", "model", "peak_vram_mib", "gtt_growth_mib", "spill"]
    for kind in ("history", "depth"):
        out = DATA / f"{kind}.csv"
        with out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, cols, extrasaction="ignore")
            w.writeheader()
            for r in best.values():
                if r["kind"] == kind:
                    w.writerow(r)
        print(out)


def cmd_plan(a):
    hp, dp = history_plan(a), depth_plan(a)
    built = {p.name for p in SRC.glob("*") if (p / ".built").exists()} if SRC.exists() else set()
    done = done_keys()
    todo = [(p, c) for p, c in hp if f"history|chud|{p}|{c['sha']}" not in done]
    print(f"history: {len(hp)} profile x commit pairs, {len(todo)} not done yet, x{a.reps} repeats")
    for prof in a.profiles:
        n = sum(1 for p, _ in todo if p == prof)
        s_first = settings_at(PROFILES[prof]["min_commit"], prof)
        s_last = settings_at(LAST, prof)
        print(f"  {prof:10s} {n:3d} commits  cache {s_first['cache']} -> {s_last['cache']} MiB")
    missing = sorted({c["sha"] for _, c in hp} - built)
    if missing:
        print(f"  not built yet: {len(missing)} commits")
    est_h = len(todo) * a.reps * 40 / 3600 + (len(a.profiles) * 2 / 60 if a.baseline else 0)
    print(f"  estimate ~{est_h:.1f} h (about 40 s per run)")
    print(f"depth: {len(dp)} profile x depth points" + (" (+ llama.cpp each)" if a.baseline else ""))
    secs = sum(d / 350 + 30 for _, d in dp) * (2.5 if a.baseline else 1)   # llama.cpp prefill ~half as fast
    print(f"  estimate ~{secs / 3600:.1f} h")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--jobs", type=int, default=4)
    b.add_argument("--only", nargs="*")
    for name in ("history", "depth", "plan"):
        s = sub.add_parser(name)
        s.add_argument("--profiles", nargs="*", default=list(PROFILES), choices=list(PROFILES))
        s.add_argument("--commits", nargs="*", help="limit history to these short SHAs")
        s.add_argument("--depths", nargs="*", type=int, default=[16384, 65536, 131072, 200000])
        s.add_argument("--reps", type=int, default=2)
        s.add_argument("--timeout", type=int, default=1800)
        s.add_argument("--no-baseline", dest="baseline", action="store_false")
        s.add_argument("--yes", action="store_true", help="confirm GPU use")
    sub.add_parser("report")
    a = ap.parse_args()
    {"build": cmd_build, "history": cmd_history, "depth": cmd_depth, "report": cmd_report,
     "plan": cmd_plan}[a.cmd](a)


if __name__ == "__main__":
    main()
