#!/usr/bin/env python3
"""What one host -> GPU -> host round trip costs on this machine.

    python3 bench/gpu_roundtrip.py [--n 20000] [--cpu C] [--lib cupy|torch|both]

docs/ENVIRONMENTS.md 4.5 argues that a closed loop with a 1 ms budget should not consult a GPU
every tick unless the work is large, because each round trip has a fixed cost. This script
measures that fixed cost. For each library found (CuPy, PyTorch with CUDA), per call, after a
warm-up, it reports the median, p99, p99.9 and maximum of:

  launch+sync   launch an empty kernel and wait for it
  8 B trip      copy 8 bytes to the device, run a one-thread kernel on them, copy them back
  64 x f64 trip the same with 64 doubles (the size of the fan-out port in the examples)

Each call ends with the result on the host, as a tick would need it. Nothing here involves fusec;
it measures the machine, the driver and the Python library. With --cpu the process is pinned to
one CPU (Linux). Numbers measured on a busy machine mean little.
"""
import argparse, os, statistics, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--warm", type=int, default=2000)
ap.add_argument("--cpu", type=int, default=-1)
ap.add_argument("--lib", default="both", choices=["cupy", "torch", "both"])
args = ap.parse_args()
if args.cpu >= 0 and hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, {args.cpu})


def stats(label, ns):
    ns = sorted(ns)
    q = lambda p: ns[min(len(ns) - 1, int(p * (len(ns) - 1)))] / 1e3
    print(f"  {label:14s} median {statistics.median(ns) / 1e3:8.2f}  p99 {q(0.99):8.2f}  p99.9 {q(0.999):8.2f}  max {ns[-1] / 1e3:9.2f} us")


def bench(fn):
    for _ in range(args.warm):
        fn()
    out = []
    t = time.perf_counter_ns
    for _ in range(args.n):
        a = t()
        fn()
        out.append(t() - a)
    return out


done = 0
if args.lib in ("cupy", "both"):
    try:
        import numpy as np
        import cupy as cp
    except Exception as e:  # noqa: BLE001
        print(f"cupy: not available ({type(e).__name__})")
    else:
        dev = cp.cuda.Device()
        name = cp.cuda.runtime.getDeviceProperties(dev.id)["name"].decode()
        empty = cp.RawKernel(r'extern "C" __global__ void e() {}', "e")
        inc = cp.RawKernel(r'extern "C" __global__ void k(double *x, int n) { for (int i = 0; i < n; i++) x[i] += 1.0; }', "k")
        s = cp.cuda.Stream.null
        h1, h64 = np.zeros(1), np.zeros(64)

        def launch_sync():
            empty((1,), (1,), ())
            s.synchronize()

        def trip(h):
            d = cp.asarray(h)
            inc((1,), (1,), (d, np.int32(h.size)))
            return cp.asnumpy(d)

        print(f"cupy {cp.__version__} on {name}, {args.n} calls after {args.warm} warm-up calls")
        stats("launch+sync", bench(launch_sync))
        stats("8 B trip", bench(lambda: trip(h1)))
        stats("64 x f64 trip", bench(lambda: trip(h64)))
        r = trip(h64)
        assert r[0] == 1.0 and r[63] == 1.0, "the kernel did not run"
        done += 1

if args.lib in ("torch", "both"):
    try:
        import numpy as np
        import torch
        ok = torch.cuda.is_available()
    except Exception as e:  # noqa: BLE001
        ok, torch = False, None
        print(f"torch: not available ({type(e).__name__})")
    if torch is not None and not ok:
        print(f"torch {torch.__version__}: no CUDA device")
    if ok:
        name = torch.cuda.get_device_name(0)
        h1, h64 = torch.zeros(1, dtype=torch.float64), torch.zeros(64, dtype=torch.float64)
        dz = torch.zeros(1, dtype=torch.float64, device="cuda")

        def launch_sync():
            dz.add_(0.0)  # smallest kernel torch offers from Python
            torch.cuda.synchronize()

        def trip(h):
            d = h.to("cuda")
            d += 1.0
            return d.cpu()

        print(f"torch {torch.__version__} on {name}, {args.n} calls after {args.warm} warm-up calls")
        stats("launch+sync", bench(launch_sync))
        stats("8 B trip", bench(lambda: trip(h1)))
        stats("64 x f64 trip", bench(lambda: trip(h64)))
        r = trip(h64)
        assert float(r[0]) == 1.0 and float(r[63]) == 1.0, "the kernel did not run"
        done += 1

if not done:
    print("gpu_roundtrip: no GPU library with a device was found; nothing measured")
    sys.exit(0)
print("gpu_roundtrip: OK")
