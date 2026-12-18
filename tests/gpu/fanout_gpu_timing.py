#!/usr/bin/env python3
"""Tick time of a fan-out program with and without GPU readers, and the readers' staleness.

This script measures time. Run it on a quiet machine: nothing else competing for the CPUs, the
memory system or the GPU, the program pinned to an isolated CPU. On a shared or loaded machine
it measures that machine's load. It prints the conditions it can see (load, isolated CPUs,
real-time limits, governor) before the numbers.

What it does. Builds the model (default tests/fan.fz, the 64-element model that the fan-out
measurements of docs/VERIFICATION.md 6.1 and 6.3 used; --model gpu: tests/gpu/fanout_gpu.fz),
then for every repetition and every entry of --readers (default 0,3) runs the program for
--ticks ticks (default 3,000,000) with that many GPU readers (tests/gpu/fanout_gpu_reader.py,
started and initialised before the program), the same way tests/gpu/fanout_gpu_check.py does,
and reports:
  - the program's tick time distribution as its run report gives it (min, p50, p99, p99.9,
    max, mean, in microseconds), the number of ticks over its budget if it has one, and its
    setup and interference lines
  - the readers' staleness, all readers of a run pooled: lag in ticks, and age in microseconds
    on the readers' clock as the interval they can prove (age_lo..age_hi, see the header of
    fanout_gpu_reader.py)
Every run also gets the functional checks of fanout_gpu_check.py (same checksums with and
without readers, no inconsistent copy, readers saw the counter advance, nothing left behind).
The summary line ends in OK when all of them passed; the times themselves are not judged.

Intended use, as root (for --rt), program on isolated CPU 9, readers on CPUs 0-7:
  python3 tests/gpu/fanout_gpu_timing.py --writer-cpu 9 --allow-isolated-cpu --rt 80 \\
      --reader-cpus 0-7 --readers 0,3 --ticks 3000000 --repeat 3 --out timing.json
With --period-us 1000 the program starts one tick per millisecond (busy waiting), which gives
the staleness a reader sees at that tick rate; use fewer ticks then (60,000 ticks = 60 s).
Other options as in fanout_gpu_check.py, plus --repeat N and --out FILE (all numbers and the
conditions as JSON, with every staleness value).

Needs: as fanout_gpu_check.py (Linux, /dev/shm, a C compiler; numpy, cupy and a GPU for the
readers). Exit status: 0 functional checks passed; 1 a check failed; 2 cannot run here.
"""
import argparse, json, os, platform, subprocess, sys, time

sys.dont_write_bytecode = True  # leave nothing in the tree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fanout_gpu_check import ROOT, Setup, add_run_options, run_once  # noqa: E402

QUANTILES = (('min', 0.0), ('p50', 0.5), ('p90', 0.9), ('p99', 0.99), ('p99.9', 0.999), ('max', 1.0))


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return 'n/a'


def conditions(args):
    cpu_model = next((line.split(':', 1)[1].strip() for line in read('/proc/cpuinfo').splitlines() if line.startswith('model name')), 'n/a')
    w = args.writer_cpu
    return {
        'time': time.strftime('%Y-%m-%d %H:%M:%S %z'),
        'kernel': platform.release(),
        'cpu': cpu_model,
        'cpus_online': os.cpu_count(),
        'affinity_of_this_process': sorted(os.sched_getaffinity(0)),
        'user_is_root': os.geteuid() == 0,
        'loadavg': read('/proc/loadavg'),
        'isolated': read('/sys/devices/system/cpu/isolated'),
        'nohz_full': read('/sys/devices/system/cpu/nohz_full'),
        'sched_rt_runtime_us': read('/proc/sys/kernel/sched_rt_runtime_us'),
        'transparent_hugepage': read('/sys/kernel/mm/transparent_hugepage/enabled'),
        'writer_cpu_governor': read(f'/sys/devices/system/cpu/cpu{w}/cpufreq/scaling_governor') if w is not None else 'n/a',
        'python': sys.version.split()[0],
    }


def pooled(values):
    v = sorted(values)
    return {name: v[int((len(v) - 1) * q)] for name, q in QUANTILES} if v else {}


def fmt(q, digits):
    return ' '.join(f'{k} {q[k]:.{digits}f}' for k, _ in QUANTILES if k in q)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    add_run_options(ap, 3000000, '0,3')
    ap.add_argument('--repeat', type=int, default=1, help='repetitions of the whole set of reader counts (default 1)')
    ap.add_argument('--out', help='write the conditions, every run and every staleness value here (JSON)')
    ap.set_defaults(model='fan')
    args = ap.parse_args()
    setup = Setup(args, 'fanout_gpu_timing')
    problems = setup.problems()
    if problems:
        print('fanout gpu timing: cannot run here: ' + '; '.join(problems))
        setup.cleanup()
        return 2
    cond = conditions(args)
    print('fanout gpu timing: conditions')
    for k, v in cond.items():
        print(f'  {k:28s} {v}')
    print(f'  {"model":28s} {os.path.relpath(setup.model, ROOT)} (readers read {setup.port!r}), {args.ticks} ticks per run, '
          f'period {args.period_us or "none (free running)"} us, guard {"off" if args.no_guard else "on"}')
    print(f'  {"program":28s} CPU {args.writer_cpu if args.writer_cpu is not None else "not pinned"}, '
          f'SCHED_FIFO {args.rt or "not requested"}; readers: CPUs {args.reader_cpus or "not pinned"}')
    if args.writer_cpu is None or not args.rt:
        print('  note: the program is not pinned or not real-time; these numbers describe an ordinary process')

    runs, fails, ref = [], 0, None
    try:
        prog = setup.build()[0]
        for rep_i in range(args.repeat):
            for count in setup.counts:
                res = run_once(setup, prog, count, f'rep{rep_i}_r{count}', raw=True)
                rep = res['report']
                sums = (rep.get('state checksum'), rep.get('ports checksum'), res.pop('_port_file'))
                ref = ref or sums
                bad = list(res['errors'])
                if sums[:2] != ref[:2] or not all(sums):
                    bad.append(f'checksums {sums[:2]} differ from the first run {ref[:2]}')
                if sums[2] != ref[2]:
                    bad.append('the port file the program left differs from the first run')
                if args.writer_cpu is not None and 'cpu pin: ok' not in rep.get('setup', ''):
                    bad.append('the program could not be pinned: ' + rep.get('setup', ''))
                if args.rt and 'SCHED_FIFO: ok' not in rep.get('setup', ''):
                    bad.append('SCHED_FIFO was not granted: ' + rep.get('setup', ''))
                lag, lo, hi, nres = [], [], [], 0
                for rr in res['reader_results']:
                    if rr is None or not rr.get('ok') or rr.get('inconsistent'):
                        bad.append('a reader failed its checks')
                        continue
                    raw = rr.get('raw', {})
                    lag += raw.get('lag', [])
                    lo += raw.get('age_lo_us', [])
                    hi += raw.get('age_hi_us', [])
                    nres += rr['gpu_results']
                res['staleness'] = dict(results=nres, lag_ticks=pooled(lag), age_lo_us=pooled(lo), age_hi_us=pooled(hi))
                res['problems'] = bad
                fails += bool(bad)
                print(f'run {rep_i + 1}/{args.repeat}, {count} GPU reader{"s" if count != 1 else ""}: '
                      f'{"functional checks passed" if not bad else "FAILED: " + "; ".join(bad)}')
                print(f'  tick time [us]    {rep.get("tick time [us]", "n/a")}')
                for key in ('budget', 'interference', 'setup', 'ports'):
                    if key in rep:
                        print(f'  {key:17s} {rep[key]}')
                if count:
                    st = res['staleness']
                    print(f'  staleness         {st["results"]} GPU results from {count} reader{"s" if count != 1 else ""}')
                    print(f'    lag [ticks]     {fmt(st["lag_ticks"], 0)}')
                    print(f'    age_lo [us]     {fmt(st["age_lo_us"], 1)}')
                    print(f'    age_hi [us]     {fmt(st["age_hi_us"], 1)}')
                if not args.out:  # every value is kept only for the JSON file
                    for rr in res['reader_results']:
                        if rr:
                            rr.pop('raw', None)
                runs.append(res)
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
        print(f'fanout gpu timing: run failed: {e}')
        fails += 1
    finally:
        if os.path.exists(setup.shm):
            os.remove(setup.shm)
        if args.out:
            with open(args.out, 'w') as f:
                json.dump(dict(conditions=cond, args=vars(args), runs=runs), f)
        setup.cleanup()
    print(f'fanout gpu timing: {len(runs)} runs ({args.repeat} x readers {args.readers}) of {args.ticks} ticks; '
          f'functional checks {"passed" if fails == 0 else "FAILED in " + str(fails) + " runs"}'
          f'{"; numbers in " + args.out if args.out else ""}: {"OK" if fails == 0 else "FAIL"}')
    return 0 if fails == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
