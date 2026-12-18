#!/usr/bin/env python3
"""GPU reader for a fan-out port: consistent copies of an output port, used on the GPU.

What it does. Maps the shared-memory file of a program built with --ports fanout
(tools/fz_fanout.py reads the header), waits for new values of one f64 output port,
takes a consistent copy with the sequence-counter protocol of runtime/fz_fanout.h,
copies it to the GPU with CuPy, computes a sum and a matrix-vector product there and
brings both results back. It never writes to the file (tools/fz_fanout.py maps it
read-write; tests/gpu/fanout_gpu_check.py checks that the file is left unchanged).

What it checks, for every copy:
  torn     the payload is not one write of the model's pattern: --pattern ramp
           (tests/gpu/fanout_gpu.fz, x[i] = 1024 k + i) or equal (tests/fan.fz, every
           element equal to the tick number k while nothing writes its input port);
           --pattern none skips the content checks
  counter  the block's tick counter taken in the same copy does not belong to that
           payload (with --copy numpy also: the sequence counter is not twice the tick
           counter)
  gpu      the GPU's sum or product differs from the exact value. The matrix holds small
           integers and the payload integers below 2^53, so no rounding is involved and
           the comparison is for equality.
Each of these is an inconsistent copy. It also counts the copies taken (reads), the
attempts that met a write in progress every time (busy), and the tick counters seen:
first and last, how many, steps backwards (must be 0) and ticks skipped (a reader that
is slower than the writer skips ticks; that is the documented latest-value behaviour).

--copy tool (default) takes the copy with Fanout.read of tools/fz_fanout.py; --copy
numpy runs the same protocol on the same mapping with numpy (one memcpy for the payload).

Staleness of every GPU result. In ticks: the writes the program had completed when the
result was ready, minus the tick of the copy. In microseconds, on this process's clock,
because the block carries no publication time: the value was published after the last
poll that still saw the previous value and before the copy was confirmed, so the age of
the result lies between age_lo (ready - copy confirmed) and age_hi (ready - last poll that
saw nothing new). With --take latest (default) the reader takes whatever is newest as soon
as it is free; with --take next it waits for a value published after its previous result,
which keeps age_hi - age_lo to about one poll.

It stops when the counter has not moved for --idle seconds after the program has written,
after --seconds, or on SIGINT / SIGTERM. It prints a ready line once the GPU is initialised
(before it looks for the file), a staleness line, and a summary line that ends in OK when
no copy was inconsistent and the counter advanced and never went back. --json writes the
counters and staleness percentiles to a file (--raw adds every value).

Needs: Linux, numpy, cupy and a GPU. If the CUDA libraries that were installed with the
Python packages are not on the loader path, it adds their directory and restarts itself.
Usage: fanout_gpu_reader.py FILE [--port ramp] [--pattern ramp|equal|none] [--copy tool|numpy]
       [--take latest|next] [--cpu LIST] [--device D] [--idle S] [--seconds S] [--wait S]
       [--json OUT] [--raw] [--label TEXT]
Exit status: 0 OK; 1 a check failed; 2 cannot run here (no GPU, no CuPy, no such port);
3 no port file within --wait seconds.
"""
import argparse, array, ctypes, glob, json, os, signal, site, struct, sys, time

sys.dont_write_bytecode = True  # leave nothing in the tree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
from fz_fanout import Fanout  # noqa: E402

READY = 'fanout gpu reader: ready'
WARMUP = 16  # warm-up ticks of the run harness (runtime/fz_main.inc); the tick number k restarts at 0 after them
RESTARTED = 'FZ_GPU_READER_LIBDIR'
QUANTILES = (('min', 0.0), ('p50', 0.5), ('p90', 0.9), ('p99', 0.99), ('p99.9', 0.999), ('max', 1.0))


def parse_cpus(text):
    """'0-3,6' -> {0, 1, 2, 3, 6}"""
    cpus = set()
    for part in text.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            cpus.update(range(int(a), int(b) + 1))
        elif part:
            cpus.add(int(part))
    return cpus


def cpus_text(cpus):
    return ','.join(str(c) for c in sorted(cpus))


def quantiles(values):
    import numpy as np
    v = np.sort(np.asarray(values, dtype=np.float64))
    if v.size == 0:
        return {}
    return {name: float(v[int((v.size - 1) * q)]) for name, q in QUANTILES}


def cuda_libraries(cp):
    """NVRTC and cuBLAS must be loadable by name (CuPy loads them that way). If they are not,
    look for them next to the installed Python packages and restart with that directory on the
    loader path. Returns None when they load, or a message when they cannot be found."""
    major = cp.cuda.runtime.runtimeGetVersion() // 1000
    missing = []
    for name in (f'libnvrtc.so.{major}', f'libcublas.so.{major}'):
        try:
            ctypes.CDLL(name)
        except OSError:
            missing.append(name)
    if not missing:
        return None
    if os.environ.get(RESTARTED):
        return f'cannot load {", ".join(missing)}, not even with {os.environ[RESTARTED]} on the loader path'
    roots = [p for p in site.getsitepackages() + [site.getusersitepackages()] if os.path.isdir(p)]
    dirs = []
    for root in roots:
        for name in missing:
            for pattern in ('*/*/lib', '*/lib', '*/*/lib64', '*/lib64'):
                for path in sorted(glob.glob(os.path.join(root, pattern, name))):
                    if os.path.dirname(path) not in dirs:
                        dirs.append(os.path.dirname(path))
    if not dirs:
        return f'cannot load {", ".join(missing)} and found no copy next to the Python packages'
    env = dict(os.environ)
    old = [p for p in env.get('LD_LIBRARY_PATH', '').split(os.pathsep) if p]
    env['LD_LIBRARY_PATH'] = os.pathsep.join(dirs + old)
    env[RESTARTED] = os.pathsep.join(dirs)
    sys.stdout.flush()
    argv = getattr(sys, 'orig_argv', None) or [sys.executable] + sys.argv
    os.execve(sys.executable, [sys.executable] + argv[1:], env)
    return 'restart failed'  # not reached


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('file', help='shared-memory file of the program (its --opt path=)')
    ap.add_argument('--port', default='ramp', help='f64 output port to read (default ramp)')
    ap.add_argument('--pattern', choices=('ramp', 'equal', 'none'), default='ramp', help='what the payload must look like')
    ap.add_argument('--copy', choices=('tool', 'numpy'), default='tool', help='Fanout.read of tools/fz_fanout.py, or numpy')
    ap.add_argument('--take', choices=('latest', 'next'), default='latest', help='newest value, or the next one published')
    ap.add_argument('--tries', type=int, default=8, help='attempts per copy before counting it busy (default 8)')
    ap.add_argument('--cpu', help='pin to these CPUs, e.g. 3 or 0-7 (must lie within the current affinity)')
    ap.add_argument('--device', type=int, default=0, help='GPU number (default 0)')
    ap.add_argument('--seed', type=int, default=1, help='seed of the matrix (default 1)')
    ap.add_argument('--idle', type=float, default=1.0, help='stop when the counter has not moved for this long (s)')
    ap.add_argument('--seconds', type=float, default=120.0, help='stop after this long in any case (s)')
    ap.add_argument('--wait', type=float, default=60.0, help='how long to wait for the port file (s)')
    ap.add_argument('--json', help='write counters and staleness percentiles here')
    ap.add_argument('--raw', action='store_true', help='with --json: also every tick, lag and age')
    ap.add_argument('--label', default='', help='name used in the output')
    args = ap.parse_args()
    tag = f'fanout gpu reader{" " + args.label if args.label else ""}'

    if args.cpu:  # before the GPU is set up, so that every thread of this process inherits it
        want, have = parse_cpus(args.cpu), os.sched_getaffinity(0)
        if not want or not want <= have:
            print(f'{tag}: CPUs {args.cpu} are not all within the current affinity ({cpus_text(have)})')
            return 2
        os.sched_setaffinity(0, want)
    try:
        import numpy as np
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
    except Exception as e:  # noqa: BLE001 - any failure here means: no usable GPU
        print(f'{tag}: cannot use a GPU here: {e}')
        return 2
    problem = cuda_libraries(cp)  # may restart this process
    if problem:
        print(f'{tag}: {problem}')
        return 2
    try:
        dev = cp.cuda.Device(args.device)
        dev.use()
        warm = cp.arange(8, dtype=cp.float64)  # compiles the kernels and starts the matrix library now, not on the first copy
        (cp.ones((8, 8), dtype=cp.float64) @ warm).get()
        float(warm.sum().get())
        free0, total = cp.cuda.runtime.memGetInfo()
        cc = dev.compute_capability
    except Exception as e:  # noqa: BLE001
        print(f'{tag}: the GPU does not work: {e}')
        return 2
    libdir = os.environ.get(RESTARTED)
    print(f'{READY} (pid {os.getpid()}, CPUs {cpus_text(os.sched_getaffinity(0))}, GPU {args.device}: compute capability '
          f'{cc[:-1]}.{cc[-1]}, {total / 2**30:.1f} GiB, {free0 / 2**30:.1f} GiB free, CUDA runtime '
          f'{cp.cuda.runtime.runtimeGetVersion()}{", libraries from " + libdir if libdir else ""})', flush=True)

    stop = []
    signal.signal(signal.SIGTERM, lambda s, f: stop.append(s))
    signal.signal(signal.SIGINT, lambda s, f: stop.append(s))

    deadline = time.monotonic() + args.wait
    fan = None
    while fan is None:  # the program creates the file, sizes it, fills the header and writes the magic last
        try:
            fan = Fanout(args.file)
        except (OSError, ValueError, RuntimeError, struct.error):
            if stop or time.monotonic() > deadline:
                why = 'stopped by a signal' if stop else f'not within {args.wait:g} s'
                print(f'{tag}: no fan-out port file at {args.file} ({why})')
                return 3
            time.sleep(0.001)
    port = fan.ports.get(args.port)
    if port is None or not port['out'] or port['bits']:
        print(f'{tag}: {args.file} has no f64 output port {args.port!r} (ports: {", ".join(sorted(fan.ports))})')
        return 2

    n, off, m = port['n'], port['offset'], fan.m
    load = struct.Struct('<Q').unpack_from
    rng = np.random.default_rng(args.seed)
    a_int = rng.integers(-8, 9, size=(n, n), dtype=np.int64)
    rows = a_int.sum(axis=1)  # A @ (1, ..., 1)
    lin = a_int @ np.arange(n, dtype=np.int64)  # A @ (0, 1, ..., n-1)
    a_dev = cp.asarray(a_int.astype(np.float64))
    x_dev = cp.empty(n, dtype=cp.float64)
    x = np.empty(n, dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    view = None
    if args.copy == 'numpy':
        view = np.frombuffer(m, dtype='<f8', count=n, offset=off + 64)
        view.flags.writeable = False

    reads = busy = torn = counter = gpu_bad = backwards = repeats = skipped = polls = 0
    first = last = None
    ticks, kps, lag = array.array('q'), array.array('q'), array.array('q')
    age_lo, age_hi = array.array('d'), array.array('d')
    clock = time.perf_counter_ns
    t_start = clock()
    t_end, idle = t_start + int(args.seconds * 1e9), int(args.idle * 1e9)
    s_prev = load(m, off)[0]
    t_change = t_quiet = t_start
    written = False
    wait_from = 0  # sequence value that means "nothing new"; 0: nothing written yet
    while not stop:
        t = clock()
        s = load(m, off)[0]
        polls += 1
        if s != s_prev:
            s_prev, t_change, written = s, t, True
        elif written and t - t_change > idle:
            break
        if t > t_end:
            break
        if s == wait_from:
            t_quiet = t  # as of this poll the next value was not yet published
            continue
        t_r0 = clock()
        if args.copy == 'tool':
            got = fan.read(args.port, tries=args.tries)
            if got is not None:
                tick, vals = got
                x[:] = vals
                cseq = 2 * tick  # after a complete write the sequence counter is twice the tick counter
        else:
            got = None
            for _ in range(args.tries):
                s0 = load(m, off)[0]
                if s0 & 1:
                    continue
                tk = load(m, off + 8)[0]
                np.copyto(x, view)
                if load(m, off)[0] == s0:
                    got = (tk, s0)
                    break
            if got is not None:
                tick, cseq = got
        if got is None:
            busy += 1
            s_now = load(m, off)[0]
            if s_now & 1:  # a write is still in progress (or its writer was stopped): poll until it moves
                wait_from = s_now
            continue
        t_seen = clock()
        if args.copy == 'numpy' and cseq != 2 * tick:
            counter += 1
        if last is not None:
            if tick < last:
                backwards += 1
            elif tick == last:
                repeats += 1
            else:
                skipped += tick - last - 1
        if first is None:
            first = tick
        last = tick
        reads += 1

        kp = -1
        if args.pattern != 'none':
            b = float(x[0])
            k = b / 1024.0 if args.pattern == 'ramp' else b
            if args.pattern == 'ramp':
                good = b >= 0 and k == int(k) and np.array_equal(x - b, idx)
            else:
                good = b >= 0 and k == int(k) and bool((x == b).all())
            if good:
                kp = int(k)
            else:
                torn += 1

        x_dev.set(x)  # host to GPU
        total_dev = x_dev.sum()
        y_dev = a_dev @ x_dev
        total_got = float(total_dev.get())  # GPU to host; waits for the GPU
        y_got = y_dev.get()
        t_ready = clock()
        s_after = load(m, off)[0]

        if kp >= 0:
            if args.pattern == 'ramp':
                want_total, want_y = n * 1024 * kp + n * (n - 1) // 2, 1024 * kp * rows + lin
            else:
                want_total, want_y = n * kp, kp * rows
            if total_got != float(want_total) or not np.array_equal(y_got, want_y.astype(np.float64)):
                gpu_bad += 1
        ticks.append(tick)
        kps.append(kp)
        lag.append((s_after >> 1) - tick)
        age_lo.append((t_ready - t_seen) * 1e-3)
        age_hi.append((t_ready - t_quiet) * 1e-3)
        if args.take == 'next' or s_after == cseq:
            wait_from, t_quiet = s_after, t_ready  # nothing published after s_after was read
        else:
            wait_from, t_quiet = cseq, t_r0  # newer values exist; they were published after the copy began
    elapsed = (clock() - t_start) * 1e-9

    tk_arr = np.frombuffer(ticks, dtype=np.int64) if len(ticks) else np.zeros(0, dtype=np.int64)
    kp_arr = np.frombuffer(kps, dtype=np.int64) if len(kps) else np.zeros(0, dtype=np.int64)
    good = kp_arr >= 0
    if good.any():
        # within one run of the program the tick counter and the payload's k differ by a constant;
        # the copies taken during the warm-up ticks (k < WARMUP) differ by WARMUP less
        diff = tk_arr[good] - kp_arr[good]
        top = diff.max()
        wrong = (diff != top) & ~((diff == top - WARMUP) & (kp_arr[good] < WARMUP))
        wrong[1:] |= np.diff(diff) < 0
        counter += int(wrong.sum())
    distinct = int(np.unique(tk_arr).size)
    inconsistent = torn + counter + gpu_bad
    ok = inconsistent == 0 and backwards == 0 and repeats == 0 and distinct >= 2
    pool = cp.get_default_memory_pool().total_bytes()
    if view is not None:
        del view
    fan.m.close()
    fan.f.close()

    result = dict(label=args.label, file=args.file, port=args.port, n=n, pattern=args.pattern, copy=args.copy, take=args.take,
                  pid=os.getpid(), cpus=sorted(os.sched_getaffinity(0)), device=args.device,
                  compute_capability=f'{cc[:-1]}.{cc[-1]}', seconds=elapsed, polls=polls, reads=reads, busy=busy,
                  inconsistent=inconsistent, torn=torn, counter=counter, gpu=gpu_bad, backwards=backwards,
                  repeats=repeats, skipped=skipped, first_tick=first, last_tick=last, distinct_ticks=distinct,
                  gpu_results=len(lag), gpu_pool_bytes=pool, lag_ticks=quantiles(lag), age_lo_us=quantiles(age_lo),
                  age_hi_us=quantiles(age_hi), stopped_by=('signal' if stop else 'idle or time limit'), ok=ok)
    if args.raw:
        result['raw'] = dict(tick=list(ticks), lag=list(lag), age_lo_us=[round(v, 3) for v in age_lo],
                             age_hi_us=[round(v, 3) for v in age_hi])
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(result, f)
    q = result['lag_ticks']
    if q:
        print(f'{tag}: staleness of {len(lag)} GPU results: lag p50 {q["p50"]:.0f} / p99 {q["p99"]:.0f} / max {q["max"]:.0f} ticks; '
              f'age p50 {result["age_lo_us"]["p50"]:.1f}..{result["age_hi_us"]["p50"]:.1f} us, '
              f'max {result["age_lo_us"]["max"]:.1f}..{result["age_hi_us"]["max"]:.1f} us')
    print(f'{tag}: port {args.port} ({n} f64, copy {args.copy}, take {args.take}): {reads} reads in {elapsed:.2f} s, '
          f'{inconsistent} inconsistent (torn {torn}, counter {counter}, gpu {gpu_bad}), {busy} busy; tick counter '
          f'{first}..{last}, {distinct} distinct, {backwards} backwards, {repeats} repeated, {skipped} skipped; '
          f'{len(lag)} GPU results: {"OK" if ok else "FAIL"}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
