#!/usr/bin/env python3
"""RTX PRO 6000 Blackwell check: run this before buying a (used) card.

    python gpu_check.py                 # identity + health + VRAM + bandwidth + PCIe + 10 min load
    python gpu_check.py --minutes 20    # longer load test
    python gpu_check.py --llm           # also run a 120B LLM through Ollama (~65 GB download)
    python gpu_check.py --quick         # identity + health only (no PyTorch needed)

Needs a recent NVIDIA driver (nvidia-smi) and PyTorch built for CUDA 12.8+ (Blackwell):
    pip install torch --index-url https://download.pytorch.org/whl/cu128
Writes gpu_report.txt next to this file. Exit code 0 = everything passed.
"""
import argparse, datetime as dt, json, os, platform, re, shutil, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "gpu_report.txt")
LINES, RESULTS = [], {}
MATCH = "RTX PRO 6000"   # --any-gpu sets this to "" (run the tests on whatever card is there)

def log(msg=""):
    print(msg, flush=True); LINES.append(str(msg))

def section(t):
    log(""); log("=" * 72); log(t); log("=" * 72)

def verdict(name, ok, note=""):
    RESULTS[name] = (ok, note)
    log(f"  -> {name}: {'PASS' if ok else ('SKIPPED' if ok is None else 'FAIL')}{'  (' + note + ')' if note else ''}")

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (p.stdout or "") + (p.stderr or "")
    except Exception as e:
        return f"[error running {' '.join(cmd)}: {e}]"

def smi(fields, idx=None):
    cmd = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    if idx is not None: cmd.append(f"--id={idx}")
    rows = [r for r in run(cmd).strip().splitlines() if r.strip()]
    return [dict(zip(fields, [c.strip() for c in r.split(",")])) for r in rows]

def fnum(x, default=float("nan")):
    try: return float(x)
    except Exception: return default

# --------------------------------------------------------------------------- 1. identity
def identity():
    section("1. CARD IDENTITY")
    log(f"  host: {platform.node()}  {platform.platform()}  python {platform.python_version()}")
    if not shutil.which("nvidia-smi"):
        log("  nvidia-smi not found: install the NVIDIA driver first."); verdict("identity", False, "no driver"); return None
    f = ["index", "name", "memory.total", "driver_version", "serial", "uuid", "vbios_version", "pci.bus_id",
         "pcie.link.gen.max", "pcie.link.width.max", "power.limit", "power.max_limit", "ecc.mode.current"]
    gpus = smi(f); target = None
    for g in gpus:
        for k in f: log(f"  {k:20s}: {g.get(k, '?')}")
        log("")
        if MATCH in g.get("name", "") and target is None: target = g
    if target is None:
        verdict("identity", False, "no RTX PRO 6000 found"); return None
    mem = fnum(target["memory.total"]); plim = fnum(target["power.max_limit"])
    variant = ("Max-Q (300 W)" if "Max-Q" in target["name"] or plim <= 330 else
               "Server Edition" if "Server" in target["name"] else "Workstation Edition (600 W)")
    log(f"  variant      : {variant}")
    log(f"  memory       : {mem:.0f} MiB (a real 96 GB card shows about 97,000-98,000 MiB)")
    log("  serial       : compare with the sticker on the card and on the box")
    if not MATCH: variant = target["name"]
    verdict("identity", mem >= 95000 or not MATCH, variant)
    return target

# --------------------------------------------------------------------------- 2. health counters
def health(idx):
    section("2. HEALTH COUNTERS (ECC errors, remapped memory rows, throttling)")
    ecc = run(["nvidia-smi", "-q", "-d", "ECC", f"--id={idx}"])
    rr = run(["nvidia-smi", "-q", "-d", "ROW_REMAPPER", f"--id={idx}"])
    for blk in (ecc, rr):
        for line in blk.splitlines():
            if re.search(r"(Volatile|Aggregate|Correctable|Uncorrectable|Pending|Failure|Remapp|Bank)", line): log("  " + line.strip())
    bad = []
    unc = [int(n) for n in re.findall(r"Uncorrectable Error\s*:\s*(\d+)", rr)]
    if any(unc): bad.append(f"{sum(unc)} rows remapped after uncorrectable errors")
    if re.search(r"Pending\s*:\s*Yes", rr): bad.append("a row remap is pending (needs reboot; sign of failing memory)")
    if re.search(r"Remapping Failure Occurred\s*:\s*Yes", rr): bad.append("remapping failure occurred")
    agg_unc = re.findall(r"DRAM Uncorrectable\s*:\s*(\d+)", ecc) + re.findall(r"Double Bit.*?Total\s*:\s*(\d+)", ecc, re.S)
    if any(int(x) for x in agg_unc if x.isdigit()): bad.append("uncorrectable ECC errors recorded")
    if "ECC" not in ecc and "Row Remapper" not in rr: log("  (driver did not report these counters)")
    verdict("health", not bad, "; ".join(bad))

# --------------------------------------------------------------------------- torch helpers
def get_torch():
    try:
        import torch
    except ImportError:
        log("  PyTorch not installed:  pip install torch --index-url https://download.pytorch.org/whl/cu128"); return None, None
    if not torch.cuda.is_available():
        log(f"  PyTorch {torch.__version__} sees no CUDA GPU (CPU-only build or driver problem)."); return None, None
    dev = None
    for i in range(torch.cuda.device_count()):
        if MATCH in torch.cuda.get_device_name(i): dev = torch.device(f"cuda:{i}"); break
    if dev is None: log("  PyTorch doesn't see an RTX PRO 6000."); return None, None
    log(f"  PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(dev)}, "
        f"compute capability {torch.cuda.get_device_capability(dev)}")
    try:
        torch.ones(8, device=dev).sum().item()
    except Exception as e:
        log(f"  CUDA kernels fail to run ({e}). Blackwell needs a cu128+ build of PyTorch."); return None, None
    return torch, dev

# --------------------------------------------------------------------------- 3. VRAM
SL = 1 << 24   # compare in 64 MiB slices so checking needs almost no extra memory

def count_wrong(torch, bufs, expected):
    """expected(k, start, n) -> tensor of the values block k should hold at [start, start+n)."""
    bad = 0
    for k, b in enumerate(bufs):
        for i in range(0, b.numel(), SL):
            n = min(SL, b.numel() - i)
            bad += int((b[i:i + n] != expected(k, i, n)).sum().item())
    return bad

def vram(torch, dev):
    section("3. VRAM TEST (fill almost all memory with patterns, read back)")
    free, total = torch.cuda.mem_get_info(dev)
    chunk = 1 << 30; n = max(0, (free - (768 << 20)) // chunk)   # keep ~768 MiB for the checks themselves
    log(f"  free {free / 2**30:.1f} GiB of {total / 2**30:.1f} GiB, testing {n} GiB in 1 GiB blocks")
    bufs = []
    try:
        for _ in range(n): bufs.append(torch.empty(chunk // 4, dtype=torch.int32, device=dev))
    except RuntimeError: pass
    log(f"  allocated {len(bufs)} GiB")
    errors = 0; t0 = time.time()
    try:
        for name, val in [("zeros", 0), ("ones", -1), ("0x55555555", 0x55555555), ("0xAAAAAAAA", -0x55555556)]:
            for b in bufs: b.fill_(val)
            torch.cuda.synchronize(dev)
            e = count_wrong(torch, bufs, lambda k, i, m, v=val: v); errors += e
            log(f"  pattern {name:11s}: {e} wrong words")
        # every word holds its own address: catches address/aliasing faults that constant patterns miss
        for k, b in enumerate(bufs):
            for i in range(0, b.numel(), SL):
                m = min(SL, b.numel() - i); torch.arange(i + k, i + k + m, dtype=torch.int32, device=dev, out=b[i:i + m])
        torch.cuda.synchronize(dev)
        e = count_wrong(torch, bufs, lambda k, i, m: torch.arange(i + k, i + k + m, dtype=torch.int32, device=dev)); errors += e
        log(f"  pattern {'address':11s}: {e} wrong words")
    except Exception as ex:
        log(f"  test crashed: {ex}"); errors = errors or -1
    del bufs; torch.cuda.empty_cache()
    log(f"  took {time.time() - t0:.0f} s")
    verdict("vram", errors == 0 and (n >= 85 or not MATCH), f"{errors} errors over {n} GiB" if errors >= 0 else "crashed")

# --------------------------------------------------------------------------- 4. bandwidth + PCIe
def bandwidth(torch, dev):
    section("4. MEMORY BANDWIDTH AND PCIe SPEED")
    free, _ = torch.cuda.mem_get_info(dev)
    size = int(min(1 << 30, max(64 << 20, (free - (256 << 20)) // 3)))
    x = torch.empty(size, dtype=torch.uint8, device=dev); y = torch.empty_like(x)
    for _ in range(3): y.copy_(x)
    torch.cuda.synchronize(dev); t = time.time(); it = 20
    for _ in range(it): y.copy_(x)
    torch.cuda.synchronize(dev); gbs = 2 * it * x.numel() / (time.time() - t) / 1e9
    log(f"  device memory copy: {gbs:.0f} GB/s (spec 1792 GB/s; copies usually reach 70-90%)")
    h = torch.empty(size, dtype=torch.uint8).pin_memory()
    torch.cuda.synchronize(dev); t = time.time()
    for _ in range(5): x.copy_(h, non_blocking=True)
    torch.cuda.synchronize(dev); h2d = 5 * h.numel() / (time.time() - t) / 1e9
    t = time.time()
    for _ in range(5): h.copy_(x, non_blocking=True)
    torch.cuda.synchronize(dev); d2h = 5 * h.numel() / (time.time() - t) / 1e9
    link = smi(["pcie.link.gen.current", "pcie.link.width.current"], dev.index)[0]
    log(f"  PCIe host->GPU {h2d:.1f} GB/s, GPU->host {d2h:.1f} GB/s, link Gen{link['pcie.link.gen.current']} x{link['pcie.link.width.current']} under load")
    log("  (Gen5 x16 ~ 50 GB/s, Gen4 x16 ~ 25 GB/s: a low number can be the test PC's slot, not the card)")
    del x, y, h; torch.cuda.empty_cache()
    verdict("bandwidth", gbs > 1100 or (not MATCH and gbs > 0), f"{gbs:.0f} GB/s")

# --------------------------------------------------------------------------- 5. load
def load(torch, dev, minutes):
    section(f"5. LOAD TEST ({minutes:g} min of full-power matrix multiplies, results checked)")
    n = 8192
    g = torch.Generator(device=dev).manual_seed(0)
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16, generator=g)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16, generator=g)
    ref = (a @ b)[:512].float(); torch.cuda.synchronize(dev)   # check the first 512 rows of every result
    stop = time.time() + minutes * 60; samples, bad, iters = [], 0, 0
    fields = ["temperature.gpu", "power.draw", "clocks.sm", "clocks.mem", "fan.speed", "utilization.gpu",
              "clocks_event_reasons.active"]
    def monitor():
        while time.time() < stop:
            s = smi(fields, dev.index)
            if s:
                s = s[0]; samples.append(s)
                log(f"  {time.strftime('%H:%M:%S')}  {fnum(s['temperature.gpu']):3.0f} C  {fnum(s['power.draw']):5.0f} W  "
                    f"SM {s['clocks.sm']:>5} MHz  mem {s['clocks.mem']:>5} MHz  fan {s['fan.speed']:>4}%  util {s['utilization.gpu']:>3}%  "
                    f"throttle {s.get('clocks_event_reasons.active', '?')}")
            time.sleep(10)
    th = threading.Thread(target=monitor, daemon=True); th.start()
    t0 = time.time()
    while time.time() < stop:
        for _ in range(20): c = a @ b
        iters += 20
        if not torch.allclose(c[:512].float(), ref, rtol=1e-2, atol=1e-1): bad += 1
        torch.cuda.synchronize(dev)
    el = time.time() - t0; th.join(timeout=15)
    tflops = 2 * n ** 3 * iters / el / 1e12
    temps = [fnum(s["temperature.gpu"]) for s in samples]; pw = [fnum(s["power.draw"]) for s in samples]
    clk = [fnum(s["clocks.sm"]) for s in samples]
    log(f"  bf16 matmul: {tflops:.0f} TFLOPS sustained, {iters} multiplies, {bad} wrong results")
    if temps:
        log(f"  temperature max {max(temps):.0f} C, power avg {sum(pw) / len(pw):.0f} W / max {max(pw):.0f} W, "
            f"SM clock min {min(clk):.0f} / max {max(clk):.0f} MHz")
        last = clk[len(clk) // 2:]
        if last and max(clk) > 0 and min(last) < 0.6 * max(clk): log("  WARNING: clocks dropped a lot during the run (heat or power throttling)")
    hot = bool(temps) and max(temps) >= 90
    verdict("load", bad == 0 and not hot and tflops > (100 if MATCH else 5),
            f"{tflops:.0f} TFLOPS, max {max(temps) if temps else float('nan'):.0f} C, {bad} wrong results")

# --------------------------------------------------------------------------- 6. LLM
def llm(idx, model):
    section(f"6. LLM TEST ({model} via Ollama)")
    if not shutil.which("ollama"):
        log("  Ollama not installed (https://ollama.com)"); verdict("llm", None, "no ollama"); return
    log("  pulling the model (can take a while the first time)...")
    out = run(["ollama", "pull", model], timeout=4 * 3600).strip().splitlines()
    log("  " + (out[-1] if out else "(no output)"))
    body = json.dumps({"model": model, "prompt": "Explain in about 300 words how a GPU executes a matrix multiplication.",
                       "stream": False, "options": {"num_predict": 400}}).encode()
    try:
        r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate", body,
                       {"Content-Type": "application/json"}), timeout=1800).read())
    except Exception as e:
        log(f"  generation failed: {e}"); verdict("llm", False, str(e)[:80]); return
    tps = r.get("eval_count", 0) / max(r.get("eval_duration", 1) / 1e9, 1e-9)
    used = smi(["memory.used"], idx)
    log(f"  {r.get('eval_count', 0)} tokens at {tps:.1f} tok/s, VRAM in use {used[0]['memory.used'] if used else '?'} MiB")
    log("  start of answer: " + (r.get("response", "")[:200].replace("\n", " ")))
    verdict("llm", tps > 10, f"{tps:.1f} tok/s")

# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=10, help="load test length (default 10)")
    ap.add_argument("--quick", action="store_true", help="identity and health counters only")
    ap.add_argument("--llm", action="store_true", help="also run an LLM through Ollama")
    ap.add_argument("--any-gpu", action="store_true", help="test whatever NVIDIA card is installed (for trying the script)")
    ap.add_argument("--model", default="gpt-oss:120b", help="Ollama model for --llm (default gpt-oss:120b)")
    a = ap.parse_args()
    global MATCH
    if a.any_gpu: MATCH = ""
    log(f"RTX PRO 6000 check, {dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    gpu = identity()
    if gpu is not None:
        health(gpu["index"])
        if not a.quick:
            section("PyTorch")
            torch, dev = get_torch()
            if torch is None:
                for k in ("vram", "bandwidth", "load"): verdict(k, False, "PyTorch/CUDA not working")
            else:
                for name, fn, args_ in (("vram", vram, ()), ("bandwidth", bandwidth, ()), ("load", load, (a.minutes,))):
                    try: fn(torch, dev, *args_)
                    except Exception as ex:
                        log(f"  {name} test crashed: {ex}"); verdict(name, False, "crashed: " + str(ex)[:120])
                    torch.cuda.empty_cache()
        if a.llm: llm(gpu["index"], a.model)
    section("SUMMARY")
    for k, (ok, note) in RESULTS.items():
        log(f"  {k:10s} {'PASS' if ok else ('SKIPPED' if ok is None else 'FAIL'):8s} {note}")
    if gpu is not None:
        LINES.append("\n\nFull nvidia-smi -q:\n" + run(["nvidia-smi", "-q", f"--id={gpu['index']}"]))
    with open(REPORT, "w", encoding="utf-8") as f: f.write("\n".join(LINES))
    print(f"\nReport saved to {REPORT}")
    sys.exit(0 if all(ok is not False for ok, _ in RESULTS.values()) and RESULTS else 1)

if __name__ == "__main__":
    main()
