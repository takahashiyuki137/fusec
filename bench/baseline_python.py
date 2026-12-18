#!/usr/bin/env python3
"""Per-tick cost of the closed loop of examples/closed_loop.fz, written the usual way:
Brian2 (run-time code generation) for the network, Qiskit + Aer for the circuit, and
Python in between. Then the same loop as one fused program, for comparison.

    python3 bench/baseline_python.py [--ticks N] [--fusec PATH] [--target numpy|cython]

What is compared: one tick = sample the 9-qubit circuit (3 shots) -> drive layer 1 ->
advance the network by one step -> compute the next angles. Both sides simulate the
circuit with a state-vector simulator on the same CPU. Neither side includes a real
quantum device; what differs is everything between the simulator and the network.

The two programs do not use the same random numbers, so the trajectories differ;
only the cost per tick is compared here. Numerical agreement of the network with
Brian2 and of the circuits with Qiskit is tested separately (tests/crosscheck).
"""
import argparse, os, re, resource, statistics, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--ticks", type=int, default=300)
ap.add_argument("--fusec", default=os.path.join(os.path.dirname(__file__), "..", "fusec"))
ap.add_argument("--target", default="numpy")
args = ap.parse_args()

import numpy as np
from brian2 import NeuronGroup, Synapses, Network, defaultclock, ms, prefs, start_scope, network_operation
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator

prefs.codegen.target = args.target
start_scope()
defaultclock.dt = 1 * ms
NQ, SHOTS = 9, 3
tau, v_th, gain = 10 * ms, 1.0, 6.0
taupre = taupost = 20 * ms
wmax, Apre, Apost = 1.0, 0.01, -0.0105

G1 = NeuronGroup(NQ, "dv/dt = (-v + I) / tau : 1 (unless refractory)\nI : 1", threshold="v > v_th", reset="v = 0",
                 refractory=2 * ms, method="exponential_euler")
G2, G3, G4 = (NeuronGroup(NQ, "dv/dt = -v / tau : 1", threshold="v > v_th", reset="v = 0", method="exact") for _ in range(3))
S12 = Synapses(G1, G2, """w : 1
                          dapre/dt = -apre / taupre : 1 (event-driven)
                          dapost/dt = -apost / taupost : 1 (event-driven)""",
               on_pre="v_post += w\napre += Apre\nw = clip(w + apost, 0, wmax)",
               on_post="apost += Apost\nw = clip(w + apre, 0, wmax)")
S12.connect()
S12.w = "0.2 + 0.1 * rand()"
S23 = Synapses(G2, G3, "w : 1", on_pre="v_post += w")
S23.connect(j="i")
S23.w = 1.2
S34 = Synapses(G3, G4, "w : 1", on_pre="v_post += w")
S34.connect(j="i")
S34.w = 1.2

theta = ParameterVector("theta", NQ)
qc = QuantumCircuit(NQ, NQ)
for i in range(NQ):
    qc.ry(theta[i], i)
for i in range(NQ):
    qc.cx(i, (i + 1) % NQ)
qc.measure(range(NQ), range(NQ))
sim = AerSimulator(method="statevector")

rng = np.random.default_rng(1)
warm = 20


q_wall, q_sim = [], []   # per call: wall time of the whole quantum step, and the simulation time Aer itself reports


def quantum_step(th):
    t0 = time.perf_counter()
    feat = rng.random(4)
    res = sim.run(qc.assign_parameters({theta: th}), shots=SHOTS, memory=True).result()
    mem = res.get_memory()
    m = np.array([sum(int(s[NQ - 1 - b]) for s in mem) / SHOTS for b in range(NQ)])
    out = gain * m + 0.2 * feat[np.arange(NQ) % 4]
    q_wall.append(time.perf_counter() - t0)
    q_sim.append(float(res.results[0].time_taken))
    return out


def next_angles():
    return np.pi * np.clip(0.5 + 0.5 * (G2.v[:] + G3.v[:] + G4.v[:]) / 3, 0, 1)


def report(label, times, cpu, wall, n):
    times = sorted(times)
    med = statistics.median(times) * 1e6
    p99 = times[int(0.99 * (len(times) - 1))] * 1e6
    print(f"{label}, {n} ticks after {warm} warm-up ticks")
    print(f"  per tick: median {med:.0f} us, p99 {p99:.0f} us, CPU time {cpu / n * 1e6:.0f} us (wall {wall / n * 1e6:.0f} us)")
    return med


def cpu_now():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


state = {"th": np.full(NQ, np.pi / 2), "last": None, "k": 0, "times": [], "cpu0": None, "wall0": None}


@network_operation(dt=1 * ms, when="start")
def hybrid_step():
    now = time.perf_counter()
    if state["k"] > 0:
        state["th"] = next_angles()
    if state["k"] == warm:
        state["cpu0"], state["wall0"] = cpu_now(), now
    if state["k"] > warm:
        state["times"].append(now - state["last"])
    state["last"] = now
    state["k"] += 1
    G1.I = quantum_step(state["th"])


net = Network(G1, G2, G3, G4, S12, S23, S34, hybrid_step)

# variant 1: the loop in Python, one net.run(dt) per tick
hybrid_step.active = False
net.store()
th = np.full(NQ, np.pi / 2)
times = []
n1 = min(args.ticks, 100)
for k in range(n1 + warm):
    if k == warm:
        cpu0, wall0 = cpu_now(), time.perf_counter()
    t0 = time.perf_counter()
    G1.I = quantum_step(th)
    net.run(1 * ms)
    th = next_angles()
    if k >= warm:
        times.append(time.perf_counter() - t0)
med1 = report(f"python, net.run(dt) once per tick (brian2 {args.target} target + qiskit-aer)", times, cpu_now() - cpu0, time.perf_counter() - wall0, n1)

# variant 2: one net.run for the whole experiment, the quantum step as a network_operation
net.restore()
hybrid_step.active = True
net.run((args.ticks + warm + 1) * ms)
med2 = report(f"python, one net.run with the quantum step as a network_operation (brian2 {args.target} target + qiskit-aer)", state["times"],
              cpu_now() - state["cpu0"], time.perf_counter() - state["wall0"], args.ticks)
qw = statistics.median(q_wall[-args.ticks:]) * 1e6
qs = statistics.median(q_sim[-args.ticks:]) * 1e6
print(f"  of which (medians): quantum step as seen from Python {qw:.0f} us, the simulation itself as reported by Aer {qs:.0f} us,")
print(f"  everything else in the tick (network step, glue) {med2 - qw:.0f} us")

exe = os.path.join(os.path.dirname(__file__), "..", "build", "bench_closed_loop")
os.makedirs(os.path.dirname(exe), exist_ok=True)
subprocess.run([args.fusec, "build", os.path.join(os.path.dirname(__file__), "..", "examples", "closed_loop.fz"), "-o", exe],
               check=True, capture_output=True)
out = subprocess.run([exe, "--ticks", str(max(args.ticks, 2000))], capture_output=True, text=True, check=True).stdout
line = next(l for l in out.splitlines() if l.startswith("tick time"))
fz_med = float(re.search(r"p50 ([0-9.]+)", line).group(1))
fz_p99 = float(re.search(r"p99 ([0-9.]+)", line).group(1))
cpu_line = next((l for l in out.splitlines() if l.startswith("cpu time")), "")
print(f"fused program (same loop, reference state-vector backend in the same process), {max(args.ticks, 2000)} ticks")
print(f"  per tick: median {fz_med:.2f} us, p99 {fz_p99:.2f} us")
if cpu_line:
    print("  " + cpu_line)
print(f"ratio of the medians: {med1 / fz_med:.0f} x against variant 1, {med2 / fz_med:.0f} x against variant 2")
