#!/usr/bin/env python3
"""Cross-check fusec's neuron/synapse semantics against Brian2.

Covered by the default network (brian_ref.fz): exponential_euler / euler /
exact integration, thresholds, resets, refractoriness and (unless refractory),
conditional writes from synapses, event-driven synaptic variables, STDP,
synaptic delays on the pre and post pathways, lastspike (including its value
before the first spike).

Two more networks are selected with --config (or --config all):
  hh     brian_hh.fz: conductance-based neurons of the Hodgkin-Huxley type with
         exponential_euler and rates that depend on v (exprel, exp), input as a
         function of t inside the equations, refractoriness without (unless
         refractory) and without reset, random connections, all_to_all_noself,
         pre delays of 15, 8, 0 and 3 ticks.
  plast  brian_plast.fz: adaptive exponential neurons (euler), the method chosen
         by fusec when none is given, method linear, lastspike in an equation
         and in a threshold, resets with -= += *= /=, (constant) parameters,
         triplet STDP (four event-driven traces), short-term plasticity
         (event-driven equations with a constant term, one of them without the
         decay table), a synaptic subexpression, random connections,
         one_to_one, pre/post delays of 13/6, 2 and 4 ticks.
Random connections are decided by fusec at compile time; the pairs are read
from 'fusec ir --json' and given to Brian2.

Each network is built with the Brian2 API (numpy code generation, no compiler
needed), both are run for the same number of steps with the same deterministic
input, and the traces are compared: spike rasters must be identical, state
variables must agree to 1e-9 (|fusec - Brian2| / max(1, |Brian2|)), in hh to
1e-5. Brian2 rewrites the expressions before it generates code (in hh, for
example, exp((17 - v + VT)/18) becomes the product 2.5713844347880297 *
exp(0.05555555555555555*VT) * exp(0.05555555555555555*(-v)), and m*m*m becomes
m**3), so the two programs round differently in the last bits. In hh such
differences grow while v rises towards the threshold and in the steps of a
spike in which v changes by 20 to 40 mV; they are largest where v passes 0 mV
(there the measure is an absolute error in mV) and become small again after
the spike, so they do not grow steadily with the length of the run. How large
they get depends on how slowly a spike starts: with Brian2 2.10.1 and 40000
steps, seeds 1 to 30 gave at most 3.9e-7 (Ex.v, --seed 16) and 27 of the 31
runs (with the default) less than 2e-8, always with identical spikes; other
seeds can give more. Two fusec programs whose rate expressions differ only in
how they are written differ as much (up to 1.8e-7), and so do the numpy and
cython targets of Brian2 itself (up to 3.3e-7 with Brian2's default compiler
options, which include -ffast-math; identical in the two runs tried without).
Relative changes of gl in brian_hh.fz on the fusec side give 8.9e-6 (1e-9, not
detected) and 8.9e-5 (1e-8, detected).

Without options the script does what it did in 0.3.0: brian_ref.fz, 4000 steps.
Other options: --steps N; --seed S draws the input parameters (and the
connection seed, where the network has random connections) from S; --set
NAME=VALUE sets one parameter (--list shows them; times in seconds); --detail
prints the largest error in each tenth of the run; --tol X; --keep DIR keeps the
program, its trace, the Brian2 traces (.npy) and, if a parameter was changed,
the model text.

Needs: brian2. Usage: python3 brian_check.py [--fusec PATH] [--steps N] [--config ref|hh|plast|all]
                      [--seed S] [--set NAME=VALUE ...] [--detail] [--tol X] [--keep DIR] [--list]
"""
import argparse, json, os, re, subprocess, sys, tempfile

import numpy as np
from brian2 import (NeuronGroup, Synapses, StateMonitor, SpikeMonitor, Network, defaultclock, prefs, ms, second, Hz)

here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--fusec", default=os.path.join(os.path.dirname(__file__), "..", "..", "fusec"))
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--config", default="ref", help="ref, hh, plast, a comma-separated list, or all")
ap.add_argument("--seed", type=int, default=None, help="draw the input parameters (and the connection seed) from this seed")
ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="set one parameter (see --list)")
ap.add_argument("--tol", type=float, default=None, help="largest accepted relative error of a state variable (default 1e-9, for hh 1e-5)")
ap.add_argument("--detail", action="store_true", help="print the largest error and the mismatches in each tenth of the run")
ap.add_argument("--keep", default=None, metavar="DIR", help="keep the program, its trace, the Brian2 traces and a changed model text in DIR")
ap.add_argument("--list", action="store_true", help="list the networks and their parameters, then exit")
args = ap.parse_args()

prefs.codegen.target = "numpy"
defaultclock.dt = 0.1 * ms


def fmt(v):
    """A number as text that reads back as the same double, in the .fz file and in Brian2 code."""
    v = float(v)
    return str(int(v)) if v.is_integer() and abs(v) < 1e15 else repr(v)


# ------------------------------------------------------------------ networks
# Each network: its model file, its parameters (name, value as the model file computes it, Brian2 unit,
# 'const' for a const line of the model file or 'drive' for the input statement of brian_ref.fz,
# range used by --seed or None), and a function that builds it with the Brian2 API.

MS = 0.001  # the value of 'ms' in both programs: 10*ms is 10*0.001 in each


def build_ref(p, pairs):
    tau, taue, taupre, taupost = p["tau"] * second, p["taue"] * second, p["taupre"] * second, p["taupost"] * second
    Apre, Apost, wmax = p["Apre"], p["Apost"], p["wmax"]
    A = NeuronGroup(5, """dv/dt = (-v + I)/tau : 1 (unless refractory)
                          I : 1""", threshold="v > 1.0", reset="v = 0", refractory=2 * ms, method="exponential_euler", name="a")
    A.v = "0.1*i"
    A.run_regularly(f"I = {fmt(p['I_off'])} + {fmt(p['I_amp'])}*sin({fmt(p['I_freq'])}*(t/dt) + i)", when="start")
    B = NeuronGroup(4, """dv/dt = (ge - v)/tau : 1
                          dge/dt = -ge/taue : 1""", threshold="v > 0.25", reset="""v = 0
                          ge = ge*0.5""", method="exponential_euler", name="b")
    C = NeuronGroup(3, """dv/dt = (0.5 + v*v - u)/tau : 1
                          du/dt = (0.2*v - u)/(5*tau) : 1""", threshold="v > 2", reset="""v = -1
                          u += 0.5""", method="euler", name="c")
    C.v = "-0.5 + 0.2*i"
    D = NeuronGroup(6, """dv/dt = (I0 - v)/tau : 1 (unless refractory)
                          I0 : 1""", threshold="v > 0.9", reset="v = 0", refractory=1.25 * ms, method="exact", name="d")
    D.I0 = "1.0 + 0.1*i"
    Sab = Synapses(A, B, """w : 1
                            dapre/dt = -apre/taupre : 1 (event-driven)
                            dapost/dt = -apost/taupost : 1 (event-driven)""",
                   on_pre="""ge_post += w
                             apre += Apre
                             w = clip(w + apost, 0, wmax)""",
                   on_post="""apost += Apost
                              w = clip(w + apre, 0, wmax)""", name="sab")
    Sab.connect()
    Sab.w = "0.3 + 0.05*i + 0.02*j"
    Sba = Synapses(B, A, "g : 1", on_pre="v_post -= g", name="sba")
    Sba.connect(i=[0, 1, 2, 3, 0], j=[0, 2, 4, 1, 3])
    Sba.g = "0.05 + 0.01*i"
    # delayed pathways with an event-driven variable; lastspike of both ends
    E = NeuronGroup(4, "dv/dt = -v/tau : 1", threshold="v > 0.5", reset="v = 0", method="exact", name="e")
    Sae = Synapses(A, E, """w : 1
                            dx/dt = -x/taupre : 1 (event-driven)""",
                   on_pre="""v_post += w
                             x += 0.1""",
                   on_post="w = clip(w + 0.05*x - 0.01, 0, 1)", delay={"pre": 0.7 * ms, "post": 0.3 * ms}, name="sae")
    Sae.connect()
    Sae.w = "0.2 + 0.03*j"
    Sad = Synapses(A, D, "g : 1", on_pre="v_post += g * int((t - lastspike_post) > 3*ms) + 0.01 * exp(-(t - lastspike_pre)/taue)", name="sad")
    Sad.connect(i=[0, 1, 2, 3, 4, 0], j=[0, 1, 2, 3, 4, 5])
    Sad.g = 0.05

    mon = {
        "A.v": StateMonitor(A, "v", record=True, when="end"),
        "B.v": StateMonitor(B, "v", record=True, when="end"),
        "B.ge": StateMonitor(B, "ge", record=True, when="end"),
        "C.v": StateMonitor(C, "v", record=True, when="end"),
        "C.u": StateMonitor(C, "u", record=True, when="end"),
        "D.v": StateMonitor(D, "v", record=True, when="end"),
        "Sab.w": StateMonitor(Sab, "w", record=True, when="end"),
        "Sab.apre": StateMonitor(Sab, "apre", record=True, when="end"),
        "Sab.apost": StateMonitor(Sab, "apost", record=True, when="end"),
        "E.v": StateMonitor(E, "v", record=True, when="end"),
        "Sae.w": StateMonitor(Sae, "w", record=True, when="end"),
        "Sae.x": StateMonitor(Sae, "x", record=True, when="end"),
    }
    spk = {"A.spike": SpikeMonitor(A), "B.spike": SpikeMonitor(B), "C.spike": SpikeMonitor(C), "D.spike": SpikeMonitor(D),
           "E.spike": SpikeMonitor(E)}
    ns = dict(tau=tau, taue=taue, taupre=taupre, taupost=taupost, Apre=Apre, Apost=Apost, wmax=wmax)
    return [A, B, C, D, E, Sab, Sba, Sae, Sad], mon, spk, {"Sab": Sab, "Sae": Sae}, ns


HH_EQS = """
dv/dt = (gl*(El - v) + ge*(Ee - v) + gi*(Ei - v) - gna*(m*m*m)*h*(v - ENa) - gkd*(n*n*n*n)*(v - EK) + Iext)/(Cm*ms) : 1
dm/dt = (am*(1 - m) - bm*m)/ms : 1
dn/dt = (an*(1 - n) - bn*n)/ms : 1
dh/dt = (ah*(1 - h) - bh*h)/ms : 1
dge/dt = -ge/taue : 1
dgi/dt = -gi/taui : 1
am = 0.32*4/exprel((13 - v + VT)/4) : 1
bm = 0.28*5/exprel((v - VT - 40)/5) : 1
ah = 0.128*exp((17 - v + VT)/18) : 1
bh = 4/(1 + exp((40 - v + VT)/5)) : 1
an = 0.032*5/exprel((15 - v + VT)/5) : 1
bn = 0.5*exp((10 - v + VT)/40) : 1
Iext = Ib + 0.15*i + Ia*sin(2*pi*fd*t + 0.7*i) : 1
Ib : 1 (constant)
"""


def build_hh(p, pairs):
    ns = {k: p[k] for k in ("Cm", "gl", "El", "EK", "ENa", "gna", "gkd", "VT", "Ee", "Ei", "we", "wi", "Ia")}
    ns.update(taue=p["taue"] * second, taui=p["taui"] * second, fd=p["fd"] * Hz)
    El, we, wi = p["El"], p["we"], p["wi"]
    Ex = NeuronGroup(int(p["NE"]), HH_EQS, threshold="v > -20", refractory=3 * ms, method="exponential_euler", name="ex")
    In = NeuronGroup(int(p["NI"]), HH_EQS, threshold="v > -20", refractory=3 * ms, method="exponential_euler", name="inh")
    for g, v0, ib in ((Ex, "El + 1.5*i", p["Ib_e"]), (In, "El - 2*i", p["Ib_i"])):
        g.v = v0
        g.m = 0.05
        g.h = 0.6
        g.n = 0.32
        g.Ib = ib
    See = Synapses(Ex, Ex, "w : 1", on_pre="ge_post += w", delay=1.5 * ms, name="see")
    See.connect(i=pairs["See"][0], j=pairs["See"][1])
    See.w = "we*(1 + 0.1*j - 0.05*i)"
    Sei = Synapses(Ex, In, on_pre="ge_post += we", delay=0.8 * ms, name="sei")
    Sei.connect()
    Sie = Synapses(In, Ex, on_pre="gi_post += wi", name="sie")
    Sie.connect()
    Sii = Synapses(In, In, on_pre="gi_post += wi", delay=0.3 * ms, name="sii")
    Sii.connect(condition="i != j")
    mon = {}
    for gname, g in (("Ex", Ex), ("In", In)):
        for var in ("v", "m", "n", "h", "ge", "gi"):
            mon[f"{gname}.{var}"] = StateMonitor(g, var, record=True, when="end")
    mon["See.w"] = StateMonitor(See, "w", record=True, when="end")
    spk = {"Ex.spike": SpikeMonitor(Ex), "In.spike": SpikeMonitor(In)}
    return [Ex, In, See, Sei, Sie, Sii], mon, spk, {"See": See}, ns


def build_plast(p, pairs):
    names = ("tau", "tau_r", "tauth", "tauw", "taus", "tau_adp", "tau_plus", "tau_minus", "tau_x", "tau_y", "tau_d", "tau_f")
    ns = {k: p[k] * second for k in names}
    ns.update({k: p[k] for k in ("C", "gL", "EL", "VT", "DT", "a_w", "b_w", "Vr", "Vcut", "Jmax", "A_adp",
                                 "A2p", "A3p", "A2m", "A3m", "U0", "J_stp")})
    EL, Ie0, U0 = p["EL"], p["Ie0"], p["U0"]
    P = NeuronGroup(int(p["NP"]), """dv/dt = (I - v)/tau : 1 (unless refractory)
                                     I : 1""", threshold="v > 1", reset="v -= 1", refractory=0.95 * ms,
                    method="exponential_euler", name="p")
    P.v = "0.15*i"
    P.run_regularly(f"I = {fmt(p['I_off'])} + {fmt(p['I_amp'])}*sin({fmt(p['I_freq'])}*(t/dt) + 0.9*i)", when="start")
    Q = NeuronGroup(int(p["NQ"]), """dv/dt = (gL*(EL - v) + gL*DT*exp((v - VT)/DT) - wa + Isyn + Ie + Iadp)/(C*ms) : 1 (unless refractory)
                                     dwa/dt = (a_w*(v - EL) - wa)/tauw : 1
                                     dIsyn/dt = -Isyn/taus : 1
                                     Iadp = A_adp*exp(-(t - lastspike)/tau_adp) : 1
                                     Ie : 1 (constant)""",
                    threshold="v > Vcut", reset="""v = Vr
                                                   wa += b_w
                                                   Isyn *= 0.5""", refractory=0.55 * ms, method="euler", name="q")
    Q.v = "EL + 2*i"
    Q.Ie = "Ie0 + 60*i"
    R = NeuronGroup(int(p["NR"]), """dv/dt = (I0 - v)/tau_r : 1
                                     I0 : 1 (constant)""", threshold="v > 1 + 0.6*exp(-(t - lastspike)/tauth)", reset="v /= 4",
                    refractory=0.2 * ms, method="linear", name="r")
    R.I0 = "0.9 + 0.02*i"
    Spq = Synapses(P, Q, """w : 1
                            dr1/dt = -r1/tau_plus : 1 (event-driven)
                            dr2/dt = -r2/tau_x : 1 (event-driven)
                            do1/dt = -o1/tau_minus : 1 (event-driven)
                            do2/dt = -o2/tau_y : 1 (event-driven)
                            Jw = Jmax*w : 1""",
                   on_pre="""Isyn_post += Jw
                             w = clip(w - o1*(A2m + A3m*r2), 0, 1)
                             r1 += 1
                             r2 += 1""",
                   on_post="""w = clip(w + r1*(A2p + A3p*o2), 0, 1)
                              o1 += 1
                              o2 += 1""", delay={"pre": 1.3 * ms, "post": 0.6 * ms}, name="spq")
    Spq.connect(i=pairs["Spq"][0], j=pairs["Spq"][1])
    Spq.w = "0.5 + 0.05*j - 0.03*i"
    Spr = Synapses(P, R, """dx/dt = (1 - x)/tau_d : 1 (event-driven)
                            du/dt = (U0 - u)/tau_f : 1 (event-driven)
                            r : 1""",
                   on_pre="""u += U0*(1 - u)
                             r = u*x
                             x -= r
                             v_post += J_stp*r""", delay=0.2 * ms, name="spr")
    Spr.connect(j="i")
    Spr.x = 1
    Spr.u = U0
    Sqq = Synapses(Q, Q, "g : 1", on_pre="v_post -= g", delay=0.4 * ms, name="sqq")
    Sqq.connect(condition="i != j")
    Sqq.g = "1.5 + 0.25*i"
    mon = {}
    for name, (g, var) in {"P.v": (P, "v"), "Q.v": (Q, "v"), "Q.wa": (Q, "wa"), "Q.Isyn": (Q, "Isyn"), "R.v": (R, "v"),
                           "Spq.w": (Spq, "w"), "Spq.r1": (Spq, "r1"), "Spq.r2": (Spq, "r2"), "Spq.o1": (Spq, "o1"), "Spq.o2": (Spq, "o2"),
                           "Spr.x": (Spr, "x"), "Spr.u": (Spr, "u"), "Spr.r": (Spr, "r")}.items():
        mon[name] = StateMonitor(g, var, record=True, when="end")
    spk = {"P.spike": SpikeMonitor(P), "Q.spike": SpikeMonitor(Q), "R.spike": SpikeMonitor(R)}
    return [P, Q, R, Spq, Spr, Sqq], mon, spk, {"Spq": Spq, "Spr": Spr}, ns


def const(name, value, unit=1, seed_range=None):
    return (name, value, unit, "const", seed_range)


CONFIGS = {
    "ref": dict(model="brian_ref.fz", build=build_ref, random=(), tol=1e-9, params=[
        const("tau", 10 * MS, second), const("taue", 5 * MS, second), const("taupre", 20 * MS, second),
        const("taupost", 15 * MS, second), const("Apre", 0.02), const("Apost", -0.021), const("wmax", 1.0),
        ("I_off", 1.5, 1, "drive", (1.2, 2.0)), ("I_amp", 0.8, 1, "drive", (0.4, 1.0)), ("I_freq", 0.05, 1, "drive", (0.02, 0.08))]),
    "hh": dict(model="brian_hh.fz", build=build_hh, random=("See",), tol=1e-5, params=[
        const("NE", 8), const("NI", 4), const("Cm", 1), const("gl", 0.05), const("El", -60), const("EK", -90), const("ENa", 50),
        const("gna", 100), const("gkd", 30), const("VT", -63), const("Ee", 0), const("Ei", -80), const("taue", 5 * MS, second),
        const("taui", 10 * MS, second), const("we", 0.05), const("wi", 0.1), const("Ib_e", 6, 1, (4.0, 8.0)),
        const("Ib_i", 4, 1, (3.0, 5.0)), const("Ia", 3, 1, (1.5, 4.0)), const("fd", 7, Hz, (4.0, 12.0)),
        const("conn_p", 0.4), const("conn_seed", 3, 1, "seed")]),
    "plast": dict(model="brian_plast.fz", build=build_plast, random=("Spq",), tol=1e-9, params=[
        const("NP", 6), const("NQ", 4), const("NR", 6), const("I_off", 1.6, 1, (1.3, 2.0)), const("I_amp", 0.9, 1, (0.5, 1.1)),
        const("I_freq", 0.031, 1, (0.015, 0.06)), const("conn_p", 0.6), const("conn_seed", 7, 1, "seed"),
        const("tau", 10 * MS, second), const("tau_r", 8 * MS, second), const("tauth", 4 * MS, second), const("C", 281),
        const("gL", 30), const("EL", -70.6), const("VT", -50.4), const("DT", 2), const("tauw", 144 * MS, second),
        const("a_w", 4), const("b_w", 80.5), const("Vr", -70.6), const("Vcut", -40.4), const("Ie0", 450, 1, (350.0, 600.0)),
        const("taus", 5 * MS, second), const("Jmax", 300), const("A_adp", 150), const("tau_adp", 3 * MS, second),
        const("tau_plus", 16.8 * MS, second), const("tau_minus", 33.7 * MS, second), const("tau_x", 101 * MS, second),
        const("tau_y", 125 * MS, second), const("A2p", 0.01), const("A3p", 0.02), const("A2m", 0.012), const("A3m", 0.002),
        const("U0", 0.3), const("tau_d", 200 * MS, second), const("tau_f", 50 * MS, second), const("J_stp", 1.2)]),
}
REF_DRIVE = "A.I = 1.5 + 0.8*sin(0.05*k + i);"  # the input statement of brian_ref.fz, rewritten for other drive values

if args.list:
    for cname, cfg in CONFIGS.items():
        print(f"{cname}: {cfg['model']}, tolerance {cfg['tol']:g}")
        for name, value, unit, kind, rng in cfg["params"]:
            u = "s" if unit is second else ("Hz" if unit is Hz else "")
            drawn = "" if rng is None else ("  (--seed: S itself)" if rng == "seed" else f"  (--seed: drawn from [{rng[0]}, {rng[1]}])")
            print(f"  {name:10s} {fmt(value):>22s} {u:2s}{drawn}")
    sys.exit(0)

names = list(CONFIGS) if args.config == "all" else list(dict.fromkeys(c.strip() for c in args.config.split(",")))
for c in names:
    if c not in CONFIGS:
        sys.exit(f"unknown network '{c}' (known: {', '.join(CONFIGS)}, all)")
sets = {}
for s in args.set:
    if "=" not in s:
        sys.exit(f"--set needs NAME=VALUE, got '{s}'")
    k, v = s.split("=", 1)
    sets[k.strip()] = float(v)
for k in sets:
    if not any(k == q[0] for c in names for q in CONFIGS[c]["params"]):
        sys.exit(f"--set: no network selected here has a parameter '{k}' (see --list)")
# the header and summary lines appear only when the run is not the default one
verbose = names != ["ref"] or args.seed is not None or bool(sets) or args.detail


def parameters(cfg):
    """Values of all parameters, and the names whose value differs from the model file."""
    p = {name: float(value) for name, value, _, _, _ in cfg["params"]}
    if args.seed is not None:
        rng = np.random.default_rng(args.seed)
        for name, _, _, _, r in cfg["params"]:
            if r == "seed":
                p[name] = float(args.seed)
            elif r is not None:
                p[name] = round(float(rng.uniform(r[0], r[1])), 4)
    for k, v in sets.items():
        if k in p:
            p[k] = v
    changed = [name for name, value, _, _, _ in cfg["params"] if p[name] != float(value)]
    return p, changed


def model_text(cfg, p, changed):
    with open(os.path.join(here, cfg["model"])) as f:
        text = f.read()
    kinds = {name: kind for name, _, _, kind, _ in cfg["params"]}
    for name in changed:
        if kinds[name] == "const":
            text, n = re.subn(r"^(const\s+%s\s*=\s*)[^;]*;" % re.escape(name), lambda m: m.group(1) + fmt(p[name]) + ";", text, flags=re.M)
            if n != 1:
                sys.exit(f"{cfg['model']}: found {n} lines 'const {name} = ...;' (expected 1)")
    if any(kinds[name] == "drive" for name in changed):
        if text.count(REF_DRIVE) != 1:
            sys.exit(f"{cfg['model']}: the input statement '{REF_DRIVE}' was not found; cannot change the input")
        text = text.replace(REF_DRIVE, f"A.I = {fmt(p['I_off'])} + {fmt(p['I_amp'])}*sin({fmt(p['I_freq'])}*k + i);")
    return text


def run_one(cname, tmp):
    cfg = CONFIGS[cname]
    p, changed = parameters(cfg)
    if changed:
        model = os.path.join(args.keep or tmp, cfg["model"])
        with open(model, "w") as f:
            f.write(model_text(cfg, p, changed))
    else:
        model = os.path.join(here, cfg["model"])
    if verbose:
        print(f"== {cname} ({cfg['model']}), {args.steps} steps" + (f", seed {args.seed}" if args.seed is not None else "") +
              ("" if not changed else ": " + ", ".join(f"{k}={fmt(p[k])}" for k in changed)))
    # random connections: the pairs fusec chose, from its IR
    pairs = {}
    if cfg["random"]:
        r = subprocess.run([args.fusec, "ir", "--json", model], capture_output=True, text=True)
        if r.returncode:
            sys.exit("fusec ir failed:\n" + r.stderr)
        tables = {b["name"]: b.get("data") for b in json.loads(r.stdout)["buffers"]}
        for s in cfg["random"]:
            pairs[s] = (np.asarray(tables[f"S_{s}__0pre"], dtype=int), np.asarray(tables[f"S_{s}__0post"], dtype=int))
            if verbose:
                print(f"{s}: {len(pairs[s][0])} connections chosen by fusec")

    objs, mon, spk, orders, ns = cfg["build"](p, pairs)
    net = Network(*objs, *mon.values(), *spk.values())
    net.run(args.steps * defaultclock.dt, namespace=ns)

    ref = {}
    for name, m in mon.items():
        var = name.split(".")[1]
        ref[name] = np.asarray(getattr(m, var)).T  # steps x n
    for name, m in spk.items():
        n = len(m.source)
        r = np.zeros((args.steps, n))
        steps = np.rint(np.asarray(m.t / defaultclock.dt)).astype(int)
        r[steps, np.asarray(m.i)] = 1
        ref[name] = r
    # Brian2 synapse order -> fusec order (sorted by presynaptic, then postsynaptic index)
    for sname, S in orders.items():
        order = np.lexsort((np.asarray(S.j), np.asarray(S.i)))
        for k in ref:
            if k.startswith(sname + "."):
                ref[k] = ref[k][:, order]

    work = args.keep or tmp
    exe = os.path.join(work, cname)
    r = subprocess.run([args.fusec, "build", model, "-o", exe, "--backend", "null"], capture_output=True, text=True)
    if r.returncode:
        sys.exit("fusec build failed:\n" + r.stderr)
    csv = os.path.join(work, cname + "_trace.csv")
    r = subprocess.run([exe, "--ticks", str(args.steps), "--no-ftz", "--trace", csv], capture_output=True, text=True)
    if r.returncode:
        sys.exit("generated program failed:\n" + r.stdout + r.stderr)
    with open(csv) as f:
        header = f.readline().strip().split(",")
    data = np.loadtxt(csv, delimiter=",", skiprows=1, ndmin=2)
    if args.keep:
        np.save(os.path.join(work, cname + "_brian2.npy"), ref, allow_pickle=True)
    return compare(cname, ref, header, data)


def tenths(per_step, how):
    edges = np.linspace(0, len(per_step), 11).astype(int)
    return [how(per_step[a:b]) if b > a else 0 for a, b in zip(edges[:-1], edges[1:])]


def compare(cname, ref, header, data):
    ok = True
    nspk = 0
    nbad = 0
    worst, worst_name = 0.0, "-"
    per_step = {}
    tol = args.tol if args.tol is not None else CONFIGS[cname]["tol"]
    for name, want in ref.items():
        cols = [i for i, h in enumerate(header) if h.startswith(name + "[")]
        got = data[:, cols]
        if got.shape != want.shape:
            print(f"FAIL {name}: shape {got.shape} vs {want.shape}")
            ok = False
            continue
        if name.endswith(".spike"):
            diff = int(np.sum(got != want))
            nspk += int(want.sum())
            nbad += diff
            print(f"{name:10s} spikes {int(want.sum()):6d}   mismatching entries {diff}")
            ok &= diff == 0
            per_step[name] = np.sum(got != want, axis=1)
            if diff and verbose:
                s, e = np.argwhere(got != want)[0]
                print(f"           first mismatch at step {s} (t = {s * float(defaultclock.dt / ms):g} ms), element {e}: "
                      f"fusec {int(got[s, e])}, Brian2 {int(want[s, e])}")
        else:
            rel = np.abs(got - want) / np.maximum(1.0, np.abs(want))
            err = float(np.max(rel))
            print(f"{name:10s} max relative error {err:.3e}")
            ok &= err < tol
            per_step[name] = np.max(rel, axis=1)
            if not err <= worst:
                worst, worst_name = err, name
    if nspk < 100:
        print("FAIL: the reference run produced too few spikes to be a meaningful test")
        ok = False
    if verbose:
        if nbad:
            first = min(int(np.argmax(v > 0)) for k, v in per_step.items() if k.endswith(".spike") and v.any())
            before = [(float(np.max(v[:first])) if first else 0.0, k) for k, v in per_step.items() if not k.endswith(".spike")]
            e, k = max(before)
            print(f"{cname}: largest state error before the first mismatching step ({first}): {e:.3e} ({k})")
        if args.detail:
            print("largest error (spikes: mismatching entries) in each tenth of the run:")
            for k, v in per_step.items():
                if k.endswith(".spike"):
                    print(f"  {k:10s} " + " ".join(f"{int(x):9d}" for x in tenths(v, np.sum)))
                else:
                    print(f"  {k:10s} " + " ".join(f"{x:9.2e}" for x in tenths(v, np.max)))
        groups = ", ".join(f"{k.split('.')[0]} {int(v.sum())}" for k, v in ref.items() if k.endswith(".spike"))
        print(f"{cname}: {nspk} spikes ({groups}), {nbad} mismatching entries, largest relative error {worst:.3e} ({worst_name}, "
              f"tolerance {tol:g}): " + ("OK" if ok else "FAILED"))
    return ok


with tempfile.TemporaryDirectory() as tmp:
    if args.keep:
        os.makedirs(args.keep, exist_ok=True)
    results = [run_one(c, tmp) for c in names]
ok = all(results)
if verbose:
    what = f"{len(names)} network{'s' if len(names) > 1 else ''} ({', '.join(names)})"
    print("brian2 cross-check:", "OK" if ok else "FAILED", f"({what}, {args.steps} steps" + (f", seed {args.seed})" if args.seed is not None else ")"))
else:
    print("brian2 cross-check:", "OK" if ok else "FAILED", f"({args.steps} steps)")
sys.exit(0 if ok else 1)
