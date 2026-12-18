#!/usr/bin/env python3
"""What the GPU patterns reported by 'fusec scan' cost, measured on this machine.

The counterpart of bench/scan_measure.py for the rules about the device. For CuPy and for
PyTorch, each block runs the form that 'fusec scan' reports and the form its report recommends
on the same data, checks that both give the same numbers, and prints the median time of --reps
runs. Every timed run starts and ends with a device synchronisation, so work still queued on the
device is counted; the recommended forms include their one copy or upload.

  T1   the sum of the array copied to the host in every iteration (float(...get()), .item()),
       against the sums kept in a device array and copied once after the loop
  T1c  the same loop copying the whole array to the host under a condition, every 1, 10 and
       100 iterations, against no copy in the loop
  T2   one row uploaded in every iteration, against all rows uploaded once before the loop
  M2   a matrix product, and the decomposition used in tests/scan/timing.py (--svd): what a
       timer stopped without a synchronisation reports, the same timer stopped after one, the
       stream time between two CUDA events around the call, and whether the device was still
       busy when the first timer stopped (a stream query, not a clock)

Running 'fusec scan' on this file reports each rule on the line of its reported form (the lines
commented '# T1', '# T2' and '# M2').

Needs numpy, and cupy or torch (or both) with a CUDA device. A part whose library is not
installed, or that sees no device, is skipped; a part that is installed but cannot run is a
failure (a CuPy wheel may need the directory of the CUDA libraries on the loader path,
LD_LIBRARY_PATH). Times depend on the machine, the driver and the load: run on a quiet machine,
pinned with --cpus. The last line ends in OK when every block gave the same numbers in both
forms; the exit status is 1 when a block did not, or when nothing could be measured.

    python3 bench/scan_measure_gpu.py [--parts cupy,torch] [--reps 7] [--iters 1000]
        [--small 1024] [--large 1048576] [--upload 65536] [--mm 4096] [--svd 1000]
        [--cpus 2] [--quick]
"""
import argparse
import os
import platform
import statistics
import sys
import time

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None
try:
    import torch
except ImportError:
    torch = None

ap = argparse.ArgumentParser(description="time the GPU patterns that 'fusec scan' reports")
ap.add_argument("--parts", default="cupy,torch", help="comma-separated: cupy, torch (default: both)")
ap.add_argument("--reps", type=int, default=7, help="runs of each form; the median is printed (default 7)")
ap.add_argument("--iters", type=int, default=1000, help="iterations of each loop (default 1000)")
ap.add_argument("--small", type=int, default=1 << 10, help="elements of the small array: T1, T1c, T2 (default 1024)")
ap.add_argument("--large", type=int, default=1 << 20, help="elements of the large array: T1, T1c (default 1048576)")
ap.add_argument("--upload", type=int, default=1 << 16,
                help="elements of one row in the second T2 case; --iters rows are on the device at once (default 65536)")
ap.add_argument("--mm", type=int, default=4096, help="size of the float32 matrix product, M2 (default 4096)")
ap.add_argument("--svd", type=int, default=1000, help="size of the float64 decomposition, M2; 0 leaves it out (default 1000)")
ap.add_argument("--cpus", default="", help="pin the process to these CPUs, e.g. 2 or 2,3 or 2-3 (default: not pinned)")
ap.add_argument("--seed", type=int, default=5, help="seed of the data (default 5)")
ap.add_argument("--quick", action="store_true", help="tiny sizes and 3 runs: checks that the script works, measures nothing useful")
args = ap.parse_args()
if args.quick:
    args.reps, args.iters, args.small, args.large, args.upload, args.mm, args.svd = 3, 20, 256, 4096, 1024, 256, 64
if min(args.reps, args.iters, args.small, args.large, args.upload, args.mm) < 1 or args.svd < 0:
    sys.exit("--reps, --iters, --small, --large, --upload and --mm must be at least 1, --svd at least 0")
wanted = [p.strip() for p in args.parts.split(",") if p.strip()]
if not wanted or any(p not in ("cupy", "torch") for p in wanted):
    sys.exit(f"--parts takes cupy and/or torch, not {args.parts!r}")
sys.stdout.reconfigure(line_buffering=True)  # each part's table appears as soon as it is complete


def pin(spec):
    cpus = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, cpus)
        except OSError as exc:
            sys.exit(f"could not pin the process to CPUs {sorted(cpus)}: {exc}")
        return sorted(os.sched_getaffinity(0))
    if sys.platform == "win32":
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), sum(1 << c for c in cpus)):
            sys.exit(f"could not pin the process to CPUs {sorted(cpus)}")
        return sorted(cpus)
    sys.exit("--cpus is not supported on this system")


pinned = pin(args.cpus) if args.cpus else None
print(f"python {platform.python_version()} on {platform.platform()}, "
      + (f"pinned to CPUs {pinned}" if pinned else "not pinned"))
print(f"medians of {args.reps} runs, {args.iters} iterations per loop; ratio = time of the form / time of the "
      "recommended form of the same block")

rows = []  # (rule, form, elements, seconds, ratio or None) of the part being measured
timers = []  # (what, unsynchronised, synchronised, between events, busy count) of the part being measured
notes = []
failures = []
measured = []


def med(fn, sync, *fargs):
    """Median wall time of fn(*fargs); the device is idle when each run starts and when it stops."""
    out = []
    for _ in range(args.reps):
        sync()
        t0 = time.perf_counter()
        fn(*fargs)
        sync()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


def same(name, got, want, rtol=1e-5):
    """Both forms must give the same numbers (up to the rounding of a reordered sum)."""
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    ok = got.shape == want.shape and bool(np.allclose(got, want, rtol=rtol, atol=1e-12 * float(np.max(np.abs(want)))))
    if not ok:
        failures.append(f"{name}: the two forms do not give the same numbers")
        print(f"  MISMATCH {name}")


def add_rows(rule, n, reported, recommended):
    """reported: [(form, seconds)], recommended: (form, seconds)."""
    base = recommended[1]
    for form, sec in reported:
        rows.append((rule, form, n, sec, sec / base if base > 0 else float("nan")))
    rows.append((rule, recommended[0], n, base, None))


def add_timer(what, unsync, synced, events, busy):
    timers.append((what, statistics.median(unsync), statistics.median(synced), statistics.median(events), sum(busy)))


def show(part, memory):
    print(f"  {'rule':5} {'form':50} {'elements':>9} {'total ms':>10} {'us/iter':>9} {'ratio':>7}")
    for rule, form, n, sec, ratio in rows:
        r = f"x{ratio:.2f}" if ratio is not None else ""
        print(f"  {rule:5} {form:50} {n:>9} {sec * 1e3:10.2f} {sec / args.iters * 1e6:9.1f} {r:>7}")
    for what, unsync, synced, events, busy in timers:
        print(f"  M2    {what}: device still busy when the first timer stopped in {busy} of {args.reps} runs")
        print(f"          timer stopped without a synchronisation:   {unsync * 1e3:10.3f} ms")
        print(f"          the same timer stopped after one:          {synced * 1e3:10.3f} ms")
        print(f"          stream time between CUDA events:           {events * 1e3:10.3f} ms")
    print(f"  {memory}")
    measured.append(f"{part} ({len(rows) + 3 * len(timers)} timings)")
    rows.clear()
    timers.clear()


# ---------------------------------------------------------------- CuPy


def cupy_unusable():
    if cp is None:
        return "skip", "cupy is not installed"
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except Exception:  # no driver, or no device
        count = 0
    if count < 1:
        return "skip", "cupy sees no CUDA device"
    try:
        trial = cp.asarray(np.arange(4.0)) * 2.0  # needs the runtime compiler and the CUDA runtime library
        if float(trial.sum().get()) != 12.0:
            return "fail", "cupy: a trial computation gave a wrong result"
    except Exception as exc:  # a library that cannot be loaded, a driver problem
        return "fail", f"cupy is installed but cannot run here: {exc}"
    return None, None


def cupy_copies(n):
    x = cp.asarray(np.random.default_rng(args.seed).random(n, dtype=np.float32))
    sync = cp.cuda.Device().synchronize

    def reported():
        acc = []
        for k in range(args.iters):
            y = x * (1.0 + 1e-3 * k)
            acc.append(float(cp.abs(y).sum().get()))  # T1: one copy to the host per iteration
        return acc

    def every_kth(every):
        acc = cp.zeros(args.iters, dtype=cp.float32)
        copies = 0
        for k in range(args.iters):
            y = x * (1.0 + 1e-3 * k)
            acc[k] = cp.abs(y).sum()
            if k % every == 0:
                snapshot = y.get()  # T1 under a condition: the whole array, every `every` iterations
                copies += snapshot.shape[0] == n
        return cp.asnumpy(acc), copies

    def kept():
        acc = cp.zeros(args.iters, dtype=cp.float32)
        for k in range(args.iters):
            y = x * (1.0 + 1e-3 * k)
            acc[k] = cp.abs(y).sum()
        return cp.asnumpy(acc)

    want = kept()
    same(f"cupy T1, {n} elements", reported(), want)
    check_every(f"cupy T1c, {n} elements", want, every_kth(1), every_kth(10), every_kth(100))
    t_kept = med(kept, sync)
    add_rows("T1", n, [("sum copied to the host in every iteration", med(reported, sync))],
             ("sums kept on the device, one copy after the loop", t_kept))
    add_rows("T1c", n, [("whole array copied in every iteration", med(every_kth, sync, 1)),
                        ("whole array copied every 10 iterations", med(every_kth, sync, 10)),
                        ("whole array copied every 100 iterations", med(every_kth, sync, 100))],
             ("no copy in the loop", t_kept))


def check_every(name, want, *results):
    """every_kth(1), (10), (100): the same sums as the loop without copies, and the expected number of copies."""
    for every, (got, copies) in zip((1, 10, 100), results):
        same(f"{name}, every {every}", got, want)
        if copies != (args.iters + every - 1) // every:
            failures.append(f"{name}, every {every}: {copies} copies of the whole array")


def cupy_uploads(n):
    hosts = np.random.default_rng(args.seed + 1).random((args.iters, n), dtype=np.float32)
    sync = cp.cuda.Device().synchronize

    def reported():
        acc = cp.zeros(args.iters, dtype=cp.float32)
        for k in range(args.iters):
            z = cp.asarray(hosts[k])  # T2: one upload per iteration
            acc[k] = (z * z).sum()
        return cp.asnumpy(acc)

    def once():
        on_device = cp.asarray(hosts)
        acc = cp.zeros(args.iters, dtype=cp.float32)
        for k in range(args.iters):
            z = on_device[k]
            acc[k] = (z * z).sum()
        return cp.asnumpy(acc)

    same(f"cupy T2, rows of {n} elements", reported(), once())
    add_rows("T2", n, [("one row uploaded in every iteration", med(reported, sync))],
             ("all rows uploaded once before the loop", med(once, sync)))


def cupy_m2():
    rng = np.random.default_rng(args.seed + 2)
    a_host = rng.random((args.mm, args.mm), dtype=np.float32)
    a = cp.asarray(a_host)
    stream = cp.cuda.get_current_stream()
    start, end = cp.cuda.Event(), cp.cuda.Event()
    c = cp.matmul(a, a)  # warm-up: the first call sets the library up
    stream.synchronize()
    unsync, synced, busy, events = [], [], [], []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        c = cp.matmul(a, a)  # M2: the timer stops while the product may still be running
        unsync.append(time.perf_counter() - t0)
        busy.append(not stream.done)
        stream.synchronize()
        synced.append(time.perf_counter() - t0)
    for _ in range(args.reps):
        start.record()
        c = cp.matmul(a, a)
        end.record()
        end.synchronize()
        events.append(cp.cuda.get_elapsed_time(start, end) / 1e3)
    same("cupy M2 product, first row", cp.asnumpy(c[0]), a_host[0] @ a_host, rtol=2e-3)
    add_timer(f"product {args.mm}x{args.mm} float32", unsync, synced, events, busy)
    if not args.svd:
        return
    b_host = rng.random((args.svd, args.svd))  # float64, as in tests/scan/timing.py
    b = cp.asarray(b_host)
    try:
        cp.linalg.svd(b)  # warm-up; loads the solver library
    except Exception as exc:
        notes.append(f"cupy: the decomposition was left out, the solver library cannot run here: {exc}")
        return
    stream.synchronize()
    unsync, synced, busy, events = [], [], [], []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        u, s, vt = cp.linalg.svd(b)  # M2: the same pattern; the busy count shows whether the call returned early
        unsync.append(time.perf_counter() - t0)
        busy.append(not stream.done)
        stream.synchronize()
        synced.append(time.perf_counter() - t0)
    for _ in range(args.reps):
        start.record()
        u, s, vt = cp.linalg.svd(b)
        end.record()
        end.synchronize()
        events.append(cp.cuda.get_elapsed_time(start, end) / 1e3)
    same("cupy M2 decomposition, singular values", cp.asnumpy(s), np.linalg.svd(b_host, compute_uv=False), rtol=1e-8)
    add_timer(f"decomposition {args.svd}x{args.svd} float64", unsync, synced, events, busy)


def run_cupy():
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    print(f"cupy {cp.__version__}, CUDA runtime {cp.cuda.runtime.runtimeGetVersion()}, "
          f"driver {cp.cuda.runtime.driverGetVersion()}, device {props['name'].decode()}")
    cupy_copies(args.small)
    cupy_copies(args.large)
    cupy_uploads(args.small)
    cupy_uploads(args.upload)
    cupy_m2()
    show("cupy", f"memory pool of the cupy part: {cp.get_default_memory_pool().total_bytes() / 2**20:.0f} MiB")


# ---------------------------------------------------------------- PyTorch


def torch_unusable():
    if torch is None:
        return "skip", "torch is not installed"
    try:
        if not torch.cuda.is_available():
            return "skip", "torch sees no CUDA device"
        trial = torch.arange(4.0, device="cuda") * 2.0
        if float(trial.sum().item()) != 12.0:
            return "fail", "torch: a trial computation gave a wrong result"
    except Exception as exc:  # a library that cannot be loaded, a driver problem
        return "fail", f"torch is installed but cannot run here: {exc}"
    return None, None


def torch_copies(n):
    dev = torch.device("cuda")
    x = torch.from_numpy(np.random.default_rng(args.seed).random(n, dtype=np.float32)).to(dev)
    sync = torch.cuda.synchronize

    def reported():
        acc = []
        for k in range(args.iters):
            y = x * (1.0 + 1e-3 * k)
            acc.append(y.abs().sum().item())  # T1: one copy to the host per iteration
        return acc

    def every_kth(every):
        acc = torch.zeros(args.iters, dtype=torch.float32, device=dev)
        copies = 0
        for k in range(args.iters):
            y = x * (1.0 + 1e-3 * k)
            acc[k] = y.abs().sum()
            if k % every == 0:
                snapshot = y.cpu()  # T1 under a condition: the whole array, every `every` iterations
                copies += snapshot.shape[0] == n
        return acc.cpu().numpy(), copies

    def kept():
        acc = torch.zeros(args.iters, dtype=torch.float32, device=dev)
        for k in range(args.iters):
            y = x * (1.0 + 1e-3 * k)
            acc[k] = y.abs().sum()
        return acc.cpu().numpy()

    want = kept()
    same(f"torch T1, {n} elements", reported(), want)
    check_every(f"torch T1c, {n} elements", want, every_kth(1), every_kth(10), every_kth(100))
    t_kept = med(kept, sync)
    add_rows("T1", n, [("sum copied to the host in every iteration", med(reported, sync))],
             ("sums kept on the device, one copy after the loop", t_kept))
    add_rows("T1c", n, [("whole array copied in every iteration", med(every_kth, sync, 1)),
                        ("whole array copied every 10 iterations", med(every_kth, sync, 10)),
                        ("whole array copied every 100 iterations", med(every_kth, sync, 100))],
             ("no copy in the loop", t_kept))


def torch_uploads(n):
    dev = torch.device("cuda")
    hosts = np.random.default_rng(args.seed + 1).random((args.iters, n), dtype=np.float32)
    sync = torch.cuda.synchronize

    def reported():
        acc = torch.zeros(args.iters, dtype=torch.float32, device=dev)
        for k in range(args.iters):
            z = torch.from_numpy(hosts[k]).to(dev)  # T2: one upload per iteration
            acc[k] = (z * z).sum()
        return acc.cpu().numpy()

    def once():
        on_device = torch.from_numpy(hosts).to(dev)
        acc = torch.zeros(args.iters, dtype=torch.float32, device=dev)
        for k in range(args.iters):
            z = on_device[k]
            acc[k] = (z * z).sum()
        return acc.cpu().numpy()

    same(f"torch T2, rows of {n} elements", reported(), once())
    add_rows("T2", n, [("one row uploaded in every iteration", med(reported, sync))],
             ("all rows uploaded once before the loop", med(once, sync)))


def torch_m2():
    dev = torch.device("cuda")
    rng = np.random.default_rng(args.seed + 2)
    a_host = rng.random((args.mm, args.mm), dtype=np.float32)
    a = torch.from_numpy(a_host).to(dev)
    stream = torch.cuda.current_stream()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    c = torch.matmul(a, a)  # warm-up: the first call sets the library up
    torch.cuda.synchronize()
    unsync, synced, busy, events = [], [], [], []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        c = torch.matmul(a, a)  # M2: the timer stops while the product may still be running
        unsync.append(time.perf_counter() - t0)
        busy.append(not stream.query())
        torch.cuda.synchronize()
        synced.append(time.perf_counter() - t0)
    for _ in range(args.reps):
        start.record()
        c = torch.matmul(a, a)
        end.record()
        end.synchronize()
        events.append(start.elapsed_time(end) / 1e3)
    same("torch M2 product, first row", c[0].cpu().numpy(), a_host[0] @ a_host, rtol=2e-3)
    add_timer(f"product {args.mm}x{args.mm} float32", unsync, synced, events, busy)
    if not args.svd:
        return
    b_host = rng.random((args.svd, args.svd))  # float64, as in tests/scan/timing.py
    b = torch.from_numpy(b_host).to(dev)
    try:
        torch.linalg.svd(b)  # warm-up; loads the solver library
    except Exception as exc:
        notes.append(f"torch: the decomposition was left out, the solver library cannot run here: {exc}")
        return
    torch.cuda.synchronize()
    unsync, synced, busy, events = [], [], [], []
    for _ in range(args.reps):
        t0 = time.perf_counter()
        u, s, vt = torch.linalg.svd(b)  # M2: the same pattern; the busy count shows whether the call returned early
        unsync.append(time.perf_counter() - t0)
        busy.append(not stream.query())
        torch.cuda.synchronize()
        synced.append(time.perf_counter() - t0)
    for _ in range(args.reps):
        start.record()
        u, s, vt = torch.linalg.svd(b)
        end.record()
        end.synchronize()
        events.append(start.elapsed_time(end) / 1e3)
    same("torch M2 decomposition, singular values", s.cpu().numpy(), np.linalg.svd(b_host, compute_uv=False), rtol=1e-8)
    add_timer(f"decomposition {args.svd}x{args.svd} float64", unsync, synced, events, busy)


def run_torch():
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, device {torch.cuda.get_device_name(0)}")
    torch_copies(args.small)
    torch_copies(args.large)
    torch_uploads(args.small)
    torch_uploads(args.upload)
    torch_m2()
    show("torch", f"largest memory use of the torch part: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


# ---------------------------------------------------------------- both parts

if "cupy" in wanted:
    state, why = cupy_unusable()
    if state is None:
        run_cupy()
    elif state == "skip":
        notes.append(f"cupy part skipped: {why}")
    else:
        failures.append(why)
if "torch" in wanted:
    state, why = torch_unusable()
    if state is None:
        run_torch()
    elif state == "skip":
        notes.append(f"torch part skipped: {why}")
    else:
        failures.append(why)
for note in notes:
    print(note)
if failures:
    print("scan_measure_gpu: FAILED: " + "; ".join(failures))
    sys.exit(1)
if not measured:
    print("scan_measure_gpu: nothing measured")
    sys.exit(1)
print(f"scan_measure_gpu: measured {', '.join(measured)}; the reported and the recommended forms "
      "gave the same numbers in every block: OK")
