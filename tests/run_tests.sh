#!/bin/sh
# Test suite for fusec 0.3. Run from anywhere:  sh tests/run_tests.sh
# Needs: sh, awk, a C compiler, nm. Optional (tests are skipped without them):
#   python3 (IR executor, library mode, statistics), clang, strace, wasm-ld + wasmtime,
#   an AArch64 cross compiler + qemu-aarch64, brian2, qiskit (+ qiskit-aer), cudaq.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
FUSEC="$ROOT/fusec"
OUT="$ROOT/build/tests"
CC=${CC:-cc}
pass=0
fail=0
skip=0
ok() { pass=$((pass + 1)); printf '  ok    %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf '  FAIL  %s\n' "$1"; }
skipped() { skip=$((skip + 1)); printf '  skip  %s\n' "$1"; }
field() { awk -v k="$1" 'index($0, k) == 1 { sub(/^[a-z .]+[a-z] +/, ""); print; exit }' "$2"; }
have() { command -v "$1" >/dev/null 2>&1; }
build() { # model, output, extra fusec options...   (sh has no local variables: the names below are used nowhere else)
    b_model=$1 b_out=$2
    shift 2
    "$FUSEC" build "$b_model" -o "$b_out" --cc "$CC" --cflags "-O2 -Wall -Wextra -Werror" "$@" >"$b_out.build" 2>&1
}

[ -x "$FUSEC" ] || { echo "build the compiler first: make"; exit 1; }
rm -rf "$OUT"
mkdir -p "$OUT/bad"
export FUSEC_HOME="$ROOT"
PY=""
have python3 && PY=python3
EXAMPLES="closed_loop minimal pair_readout two_sites deep_layers vqe_spsa phase_lock syndrome_feedback"

echo "1. analysis of the examples"
for m in $EXAMPLES scale80; do
    if "$FUSEC" check "$ROOT/examples/$m.fz" >"$OUT/$m.check" 2>&1; then ok "check $m"; else bad "check $m"; fi
done
"$FUSEC" check "$ROOT/examples/over_budget.fz" >"$OUT/over.check" 2>&1
[ $? -eq 2 ] && grep -q "OVER BUDGET" "$OUT/over.check" && ok "over_budget is reported with exit status 2" || bad "over_budget exit status"
"$FUSEC" emit "$ROOT/examples/over_budget.fz" -o "$OUT/over.c" >/dev/null 2>&1
[ $? -eq 2 ] && [ ! -s "$OUT/over.c" ] && ok "no code is generated for an over-budget model" || bad "emit refused over-budget model"
grep -q "translation validation: passed (source and final circuits agree up to global phase)" "$OUT/closed_loop.check" &&
    ok "static circuit: optimised circuit proved equal to the source circuit" || bad "translation validation (static)"
grep -q "translation validation: passed (source and final circuits give the same outcome distribution)" "$OUT/syndrome_feedback.check" &&
    ok "dynamic circuit: optimised circuit proved to give the same outcome distribution" || bad "translation validation (dynamic)"
a=$(awk '/tick latency/ { print $3 }' "$OUT/two_sites.check")
awk -v a="$a" 'BEGIN { exit !(a < 400) }' && ok "two_sites: remote waits overlap (tick $a us < 550 us serial)" || bad "two_sites overlap ($a)"
"$FUSEC" check "$ROOT/tests/inc_main.fz" >"$OUT/inc.check" 2>&1 && grep -q "vs budget 500.000 us : OK" "$OUT/inc.check" &&
    ok "include: latency model taken from a separate file" || bad "include"
cat >"$OUT/noloop.fz" <<'EOF'
model noloop;
const NQ = 2;
dt = 1*ms;
circuit qc on qpu {
  qubit[NQ] q;
  bit[NQ] c;
  input array[float[64], NQ] theta;
  for int i in [0:NQ-1] { ry(theta[i]) q[i]; }
  cx q[0], q[1];
  c = measure q;
}
EOF
"$FUSEC" ir "$OUT/noloop.fz" >"$OUT/noloop.ir" 2>&1 && grep -q "^const NQ = 2$" "$OUT/noloop.ir" && grep -q "^circuit qc " "$OUT/noloop.ir" &&
    grep -q "no loop block: nothing to schedule or generate" "$OUT/noloop.ir" &&
    "$FUSEC" ir "$ROOT/tests/inc_site.fz" >"$OUT/inc_site.ir" 2>&1 && grep -q "no loop block: nothing to schedule or generate" "$OUT/inc_site.ir" &&
    ok "ir: a file without a loop block lists its constants and circuits (0.3.0 crashed here)" || bad "ir without a loop block"

echo "2. diagnostics for invalid models"
awk -v dir="$OUT/bad" '/^=== / { f = dir "/" $2 ".fz"; next } { print > f }' "$ROOT/tests/bad_cases.txt"
nbad=0
for f in "$OUT"/bad/*.fz; do
    name=$(basename "$f" .fz)
    want=$(sed -n 's/^# expect: //p' "$f")
    wantexit=$(sed -n 's/^# expect-exit: //p' "$f")
    cmd=$(sed -n 's/^# expect-cmd: //p' "$f")
    "$FUSEC" "${cmd:-check}" "$f" >"$OUT/bad/$name.out" 2>&1
    code=$?
    if [ -n "$wantexit" ]; then
        [ "$code" -eq "$wantexit" ] && nbad=$((nbad + 1)) || bad "$name: exit $code, expected $wantexit"
    elif [ "$code" -eq 1 ] && grep -qF -- "$want" "$OUT/bad/$name.out"; then
        nbad=$((nbad + 1))
    else
        bad "$name: exit $code, output: $(head -2 "$OUT/bad/$name.out" | tr '\n' ' ')"
    fi
done
ok "$nbad invalid models are rejected with the expected message"

echo "3. generated programs: build, determinism, hot-loop guard"
guard_ok=1
for m in $EXAMPLES; do
    if ! build "$ROOT/examples/$m.fz" "$OUT/$m"; then
        bad "build $m: $(tail -3 "$OUT/$m.build" | tr '\n' ' ')"
        continue
    fi
    "$OUT/$m" --ticks 300 >"$OUT/$m.run1" 2>&1 && "$OUT/$m" --ticks 300 >"$OUT/$m.run2" 2>&1
    c1=$(field "state checksum" "$OUT/$m.run1")
    c2=$(field "state checksum" "$OUT/$m.run2")
    "$OUT/$m" --ticks 300 --seed 2 >"$OUT/$m.run3" 2>&1
    c3=$(field "state checksum" "$OUT/$m.run3")
    [ -n "$c1" ] && [ "$c1" = "$c2" ] && [ -n "$c3" ] && [ "$c1" != "$c3" ] && ok "$m: same seed, same state ($c1); another seed, another trajectory" ||
        bad "$m: determinism ($c1 / $c2 / $c3)"
    "$OUT/$m" --ticks 300 --guard >"$OUT/$m.guard" 2>&1
    code=$?
    if [ $code -eq 4 ]; then
        guard_ok=0
        skipped "$m: seccomp guard is not available on this system"
    else
        cg=$(field "state checksum" "$OUT/$m.guard")
        [ $code -eq 0 ] && [ "$cg" = "$c1" ] && grep -q "no system call was made" "$OUT/$m.guard" &&
            ok "$m: loop completes under the guard: no system call, same state" || bad "$m: guard run (exit $code)"
    fi
done

echo "4. the guard catches a system call in the loop"
"$FUSEC" emit "$ROOT/examples/minimal.fz" -o "$OUT/minimal_emit.c" 2>/dev/null &&
    $CC -std=c11 -O2 -ffp-contract=off -I"$ROOT/runtime" "$OUT/minimal_emit.c" "$ROOT/tests/backend_syscall.c" "$ROOT/runtime/ports_loopback.c" \
        -o "$OUT/minimal_syscall" -lm 2>"$OUT/minimal_syscall.build"
if [ -x "$OUT/minimal_syscall" ] && [ $guard_ok -eq 1 ]; then
    "$OUT/minimal_syscall" --ticks 50 >"$OUT/syscall_plain.run" 2>&1
    p=$?
    "$OUT/minimal_syscall" --ticks 50 --guard >"$OUT/syscall_guard.run" 2>&1
    g=$?
    [ $p -eq 0 ] && [ $g -eq 5 ] && grep -q "killed by the guard" "$OUT/syscall_guard.run" &&
        ok "a backend that calls the kernel runs unguarded (exit 0) and is killed under the guard (exit 5)" ||
        bad "guard negative test (plain $p, guarded $g)"
elif [ ! -x "$OUT/minimal_syscall" ]; then
    bad "guard negative test: the test backend did not build: $(tail -2 "$OUT/minimal_syscall.build" | tr '\n' ' ')"
else
    skipped "guard negative test (seccomp guard not available)"
fi
if have strace && strace -o "$OUT/st.probe" true >/dev/null 2>&1; then
    # Independent of seccomp: the harness calls getrusage immediately before and immediately after the
    # loop. If the two calls are adjacent in the trace, the loop made no system call.
    strace -o "$OUT/st.txt" "$OUT/closed_loop" --ticks 20000 >/dev/null 2>&1
    awk '/^getrusage/ { n++; if (n == 1) a = NR; if (n == 2) b = NR } END { exit !(n == 2 && b == a + 1) }' "$OUT/st.txt" &&
        ok "strace: nothing between the getrusage calls that bracket a 20000-tick loop" || bad "strace shows system calls inside the loop"
else
    skipped "strace check (strace not usable here)"
fi

echo "5. portable math: the same bits on every compiler and machine"
# Reference values computed once (x86-64, gcc). With --math portable they must come out
# unchanged on any other compiler, CPU architecture and C library.
GOLD="closed_loop:4037b49f65d20005 deep_layers:bb91fccc250c8073 vqe_spsa:19522be17259b71c phase_lock:5a5415b1fc4945fb
syndrome_feedback:461e93d59f068dfb pair_readout:b24014af850e4215 two_sites:34d2dc1542f0884b minimal:93e5e7474931aebb"
portable_check() { # label, compiler, extra cflags, runner
    p_label=$1 p_cc=$2 p_flags=$3 p_runner=$4
    p_n=0
    p_wrong=""
    for p_g in $GOLD; do
        p_m=${p_g%%:*}
        p_want=${p_g##*:}
        "$FUSEC" build "$ROOT/examples/$p_m.fz" --math portable -o "$OUT/${p_m}_$p_label" --cc "$p_cc" --cflags "-O2 $p_flags" >"$OUT/${p_m}_$p_label.build" 2>&1 || { p_wrong="$p_wrong $p_m(build)"; continue; }
        p_got=$($p_runner "$OUT/${p_m}_$p_label" --ticks 400 2>/dev/null | awk '/^state checksum/ { print $3 }')
        [ "$p_got" = "$p_want" ] && p_n=$((p_n + 1)) || p_wrong="$p_wrong $p_m($p_got)"
    done
    [ -z "$p_wrong" ] && ok "$p_label: $p_n models reproduce the reference state bit for bit" || bad "$p_label: differs from the reference:$p_wrong"
}
portable_check "portable_$(basename "$CC")" "$CC" "" ""
if have clang && [ "$(basename "$CC")" != clang ]; then portable_check portable_clang clang "" ""; else skipped "second compiler (clang not found)"; fi
if have gcc && [ "$(basename "$CC")" != gcc ] && [ "$(basename "$CC")" != cc ]; then portable_check portable_gcc gcc "" ""; fi
portable_check portable_O3_native "$CC" "-O3 -march=native" ""
if have aarch64-linux-gnu-gcc && have qemu-aarch64; then
    portable_check portable_aarch64 aarch64-linux-gnu-gcc "-static" qemu-aarch64
else
    skipped "AArch64 build under emulation (aarch64-linux-gnu-gcc and qemu-aarch64 not found)"
fi
if $CC -std=c11 -O2 -ffp-contract=off -I"$ROOT/runtime" "$ROOT/tests/math_test.c" -o "$OUT/math_test" -lm 2>"$OUT/math_test.build"; then
    "$OUT/math_test" 200000 quiet >"$OUT/math_test.out" 2>&1 && ok "portable math against the C library: $(tail -1 "$OUT/math_test.out")" || bad "math_test: $(tail -1 "$OUT/math_test.out")"
    if [ -n "$PY" ]; then
        $PY "$ROOT/tests/math_check.py" "$OUT/math_test" 20000 >"$OUT/math_check.out" 2>&1 && ok "$(tail -1 "$OUT/math_check.out")" || bad "math_check: $(tail -1 "$OUT/math_check.out")"
    fi
else
    bad "build math_test"
fi
# tests/math at small sizes (the full sizes are the defaults of the two scripts): the same bits on every build that
# can be made here, 1 block of 2^20 inputs per function natively, under emulation and in wasm32, 2000 inputs in Python,
# with the controls (--control: the build with contraction must differ on a CPU with FMA); the accuracy of the first
# 20000 inputs per function against mpmath
if [ -n "$PY" ]; then
    if $PY "$ROOT/tests/math/same_bits.py" --n 1048576 --n-emu 1048576 --n-wasm 1048576 --n-python 2000 --control \
        >"$OUT/same_bits.out" 2>&1 && grep -q '^same bits: OK (' "$OUT/same_bits.out"; then
        ok "$(grep '^same bits: OK (' "$OUT/same_bits.out" | cut -c1-150)"
    else
        bad "same_bits: $(grep -E '^(same bits: |  FAIL  )' "$OUT/same_bits.out" | head -3 | tr '\n' ' ')"
    fi
    $PY "$ROOT/tests/math/accuracy.py" --n 20000 >"$OUT/accuracy.out" 2>&1
    if grep -q '^accuracy: OK (' "$OUT/accuracy.out"; then
        ok "$(grep '^accuracy: OK (' "$OUT/accuracy.out")"
    elif grep -q '^accuracy: skip (' "$OUT/accuracy.out"; then
        skipped "accuracy of the portable math against mpmath (python3 without the module mpmath)"
    else
        bad "accuracy: $(grep -E '^(accuracy: |  OVER  )' "$OUT/accuracy.out" | head -3 | tr '\n' ' ')"
    fi
else
    skipped "tests/math (python3 not found)"
fi

echo "6. reference backends: sampling statistics"
if build "$ROOT/tests/stats.fz" "$OUT/stats"; then
    "$FUSEC" probs "$ROOT/tests/stats.fz" --inputs 0.4,0.9,1.4,1.9,2.4 >"$OUT/stats.probs"
    awk 'BEGIN { n = 5 }
         { i = NR - 1; for (q = 0; q < n; q++) bit[q] = int(i / 2 ^ q) % 2
           for (q = 0; q < n; q++) { m[q] += $1 * bit[q]; if (bit[q] == bit[(q + 1) % n]) e[q] += $1 } }
         END { for (q = 0; q < n; q++) printf "%.12f ", m[q]
               for (q = 0; q < n; q++) printf "%.12f ", e[q]
               for (q = 0; q < n; q++) { r = (q + 1) % n; printf "%.12f ", m[q] * m[r] + (1 - m[q]) * (1 - m[r]) }
               printf "\n" }' "$OUT/stats.probs" >"$OUT/stats.expect"
    "$OUT/stats" --ticks 1 --trace "$OUT/stats_joint.csv" >/dev/null 2>&1
    "$OUT/stats" --ticks 1 --opt sample-mode=marginal --trace "$OUT/stats_marg.csv" >/dev/null 2>&1
    build "$ROOT/tests/stats.fz" "$OUT/stats_mps" --backend mps && "$OUT/stats_mps" --ticks 1 --trace "$OUT/stats_mps.csv" >"$OUT/stats_mps.run" 2>&1
    res=$(awk -F, -v ef="$OUT/stats.expect" 'BEGIN { getline line < ef; split(line, x, " "); tol = 0.006 }
        FNR == 2 && FILENAME ~ /joint/ { for (q = 1; q <= 5; q++) { if ($(q + 1) - x[q] > tol || x[q] - $(q + 1) > tol) jm++
                                                                     if ($(q + 6) - x[q + 5] > tol || x[q + 5] - $(q + 6) > tol) je++
                                                                     d = x[q + 5] - x[q + 10]; if (d > 0.02 || d < -0.02) corr++ } }
        FNR == 2 && FILENAME ~ /marg/ { for (q = 1; q <= 5; q++) { if ($(q + 1) - x[q] > tol || x[q] - $(q + 1) > tol) mm++
                                                                    if ($(q + 6) - x[q + 10] > tol || x[q + 10] - $(q + 6) > tol) me++ } }
        FNR == 2 && FILENAME ~ /mps/ { for (q = 1; q <= 5; q++) { if ($(q + 1) - x[q] > tol || x[q] - $(q + 1) > tol) pm++
                                                                   if ($(q + 6) - x[q + 5] > tol || x[q + 5] - $(q + 6) > tol) pe++ } }
        END { printf "%d %d %d %d %d %d %d", jm, je, corr, mm, me, pm, pe }' "$OUT/stats_joint.csv" "$OUT/stats_marg.csv" "$OUT/stats_mps.csv")
    set -- $res
    [ "$1" -eq 0 ] && [ "$2" -eq 0 ] && ok "state-vector backend: per-bit means and pair readout match the exact probabilities (200000 shots)" || bad "joint sampling ($res)"
    [ "$3" -gt 0 ] && ok "the test circuit has pair correlations that independent bits cannot reproduce ($3 of 5 pairs)" || bad "test circuit has no correlations"
    [ "$4" -eq 0 ] && [ "$5" -eq 0 ] && ok "marginal sampling: means kept, pair correlations removed (as documented)" || bad "marginal sampling ($res)"
    [ "$6" -eq 0 ] && [ "$7" -eq 0 ] && grep -q "exact" "$OUT/stats_mps.run" && ok "matrix-product-state backend: the same means and pair readout, nothing discarded" || bad "mps sampling ($res)"
else
    bad "build stats: $(tail -3 "$OUT/stats.build" | tr '\n' ' ')"
fi
if $CC -std=c11 -O2 -I"$ROOT/runtime" "$ROOT/tests/mps_test.c" "$ROOT/runtime/backend_mps.c" -o "$OUT/mps_test" -lm 2>"$OUT/mps_test.build"; then
    "$OUT/mps_test" 300 10 >"$OUT/mps_test.out" 2>&1 && ok "$(head -1 "$OUT/mps_test.out")" || bad "mps_test: $(tail -2 "$OUT/mps_test.out" | tr '\n' ' ')"
else
    bad "build mps_test"
fi
if build "$ROOT/tests/noise.fz" "$OUT/noise"; then
    check_noise() { # label, expected mean, options...
        n_want=$2
        shift 2
        "$OUT/noise" --ticks 1 "$@" --trace "$OUT/noise.csv" >/dev/null 2>&1
        awk -F, -v w="$n_want" 'NR == 2 { for (c = 2; c <= 3; c++) { d = $c - w; if (d > 0.008 || d < -0.008) exit 1 } }' "$OUT/noise.csv"
    }
    check_noise "none" 1.0 && check_noise "readout-flip=0.1" 0.9 --opt readout-flip=0.1 && check_noise "depol1" 0.8 --opt depol1=0.3 &&
        check_noise "depol2" 0.84 --opt depol2=0.3 && ok "generic noise options of the state-vector backend match their closed forms" || bad "backend noise options"
else
    bad "build noise"
fi

echo "7. dynamic circuits (mid-circuit measurement, reset, conditioned operations)"
for b in sim mps; do
    if build "$ROOT/tests/dyn.fz" "$OUT/dyn_$b" --backend $b && "$OUT/dyn_$b" --ticks 1 --trace "$OUT/dyn_$b.csv" >"$OUT/dyn_$b.run" 2>&1; then
        # teleportation with feed-forward: m0 = m1 = 1/2, m2 = sin^2(0.55), m3 = 0, m4 = m2, same24 = 1, c01 = 1/4
        awk -F, 'NR == 2 { e = 0.27324; t = 0.006
            ok = ($2 - 0.5 < t && 0.5 - $2 < t && $3 - 0.5 < t && 0.5 - $3 < t && $4 - e < t && e - $4 < t && $5 == 0 && $6 == $4 && $7 == 1 && $8 - 0.25 < t && 0.25 - $8 < t)
            exit !ok }' "$OUT/dyn_$b.csv" && ok "$b backend: teleportation with feed-forward, reset and reuse gives the analytic statistics (100000 shots)" ||
            bad "dynamic circuit on $b: $(tail -1 "$OUT/dyn_$b.csv")"
    else
        bad "dynamic circuit build/run on $b"
    fi
done
"$FUSEC" probs "$ROOT/examples/syndrome_feedback.fz" --inputs 0,0.5,0.7,0.9 >"$OUT/synd.probs" 2>&1
awk '{ i = NR - 1; if (int(i / 4) % 2) p += $1 } END { d = p - 0.0382993640; exit !(d < 1e-9 && d > -1e-9) }' "$OUT/synd.probs" &&
    ok "repetition-code decoder: exact logical error probability equals the analytic value (0.0382993640)" || bad "decoder probability"

echo "8. fusion IR: independent executor against the compiled program"
if [ -n "$PY" ]; then
    for m in $EXAMPLES; do
        "$OUT/$m" --ticks 200 --record "$OUT/$m.fzrec" >/dev/null 2>&1
        "$FUSEC" ir --json "$ROOT/examples/$m.fz" >"$OUT/$m.json" 2>/dev/null
        $PY "$ROOT/tools/fzir_run.py" "$OUT/$m.json" --record "$OUT/$m.fzrec" >"$OUT/$m.irrun" 2>&1 && grep -q "agree" "$OUT/$m.irrun" &&
            ok "$m: $(awk '/^slot check/ { print $3 }' "$OUT/$m.irrun") submits and the final state identical" || bad "$m: IR executor differs: $(tail -2 "$OUT/$m.irrun" | tr '\n' ' ')"
    done
    build "$ROOT/tests/xi_noise.fz" "$OUT/xi_noise" && "$OUT/xi_noise" --ticks 30 --record "$OUT/xi_noise.fzrec" >/dev/null 2>&1 &&
        "$FUSEC" ir --json "$ROOT/tests/xi_noise.fz" >"$OUT/xi_noise.json" 2>/dev/null &&
        $PY "$ROOT/tools/fzir_run.py" "$OUT/xi_noise.json" --record "$OUT/xi_noise.fzrec" >"$OUT/xi_noise.irrun" 2>&1 && grep -q "agree" "$OUT/xi_noise.irrun" &&
        ok "noise term and run-time random numbers: executor and program identical" || bad "xi_noise IR executor"
    "$OUT/closed_loop_portable_$(basename "$CC")" --ticks 200 --record "$OUT/cl_port.fzrec" >/dev/null 2>&1
    $PY "$ROOT/tools/fzir_run.py" "$OUT/closed_loop.json" --record "$OUT/cl_port.fzrec" --math portable >"$OUT/cl_port.irrun" 2>&1 && grep -q "agree" "$OUT/cl_port.irrun" &&
        ok "portable math: the Python transliteration reproduces the C program" || bad "portable IR executor"
else
    skipped "IR executor (python3 not found)"
fi

echo "9. record and replay"
if build "$ROOT/examples/closed_loop.fz" "$OUT/cl_replay" --backend replay; then
    "$OUT/closed_loop" --ticks 300 --record "$OUT/cl300.fzrec" >"$OUT/cl300.run" 2>&1
    "$OUT/cl_replay" --ticks 300 --opt file="$OUT/cl300.fzrec" --opt check-slots=1 $([ $guard_ok -eq 1 ] && echo --guard) >"$OUT/cl_replay.run" 2>&1
    c1=$(field "state checksum" "$OUT/cl300.run")
    c2=$(field "state checksum" "$OUT/cl_replay.run")
    [ -n "$c1" ] && [ "$c1" = "$c2" ] && grep -q "slot mismatches 0" "$OUT/cl_replay.run" && ok "replay of a recorded run: same state ($c2), every slot value identical, no quantum side" ||
        bad "replay ($c1 / $c2): $(field backend "$OUT/cl_replay.run")"
else
    bad "build replay"
fi
if [ -n "$PY" ] && build "$ROOT/examples/minimal.fz" "$OUT/min_replay" --backend replay; then
    $PY "$ROOT/tests/replay_external.py" "$OUT/min_replay" "$OUT" >"$OUT/external.out" 2>&1 && ok "$(tail -1 "$OUT/external.out")" || bad "external record: $(tail -1 "$OUT/external.out")"
else
    skipped "hand-written record (python3 not found)"
fi

echo "10. library mode: the host owns the loop and the quantum side"
if [ -n "$PY" ] && $PY -c "import ctypes" 2>/dev/null; then
    for m in closed_loop vqe_spsa syndrome_feedback; do
        feed=""
        [ $m = closed_loop ] && feed="--feed feat"
        if build "$ROOT/examples/$m.fz" "$OUT/$m.so" --lib; then
            $PY "$ROOT/tests/host_check.py" "$OUT/$m.so" "$OUT/$m.fzrec" $feed >"$OUT/$m.host" 2>&1 && ok "$m: $(tail -1 "$OUT/$m.host")" || bad "$m library: $(tail -1 "$OUT/$m.host")"
        else
            bad "build $m.so: $(tail -2 "$OUT/$m.so.build" | tr '\n' ' ')"
        fi
    done
else
    skipped "library mode driven from Python (python3 with ctypes not found)"
fi
if have clang && have wasm-ld && [ -n "$PY" ] && $PY -c "import wasmtime" 2>/dev/null; then
    for m in closed_loop vqe_spsa; do
        feed=""
        [ $m = closed_loop ] && feed="--feed feat"
        "$OUT/${m}_portable_$(basename "$CC")" --ticks 200 --record "$OUT/${m}_p.fzrec" >/dev/null 2>&1
        if "$FUSEC" build "$ROOT/examples/$m.fz" --target wasm32 -o "$OUT/$m.wasm" >"$OUT/$m.wasm.build" 2>&1; then
            $PY "$ROOT/tests/host_check.py" "$OUT/$m.wasm" "$OUT/${m}_p.fzrec" $feed >"$OUT/$m.wasmrun" 2>&1 && ok "$m: $(tail -1 "$OUT/$m.wasmrun")" || bad "$m wasm32: $(tail -1 "$OUT/$m.wasmrun")"
        else
            bad "build $m.wasm: $(tail -2 "$OUT/$m.wasm.build" | tr '\n' ' ')"
        fi
    done
else
    skipped "wasm32 target (needs clang, wasm-ld and python3 with wasmtime)"
fi

echo "11. ports that cannot delay the tick (fan-out over shared memory)"
shm="$OUT/ports"
[ -d /dev/shm ] && [ -w /dev/shm ] && shm="/dev/shm/fz_test_ports_$$"
if build "$ROOT/tests/fan.fz" "$OUT/fan" --ports fanout && build "$ROOT/tests/fan_eq.fz" "$OUT/fan_eq" --ports fanout && build "$ROOT/tests/fan_eq.fz" "$OUT/fan_loop" &&
    $CC -std=c11 -O2 -I"$ROOT/runtime" "$ROOT/tests/fanout_tool.c" -o "$OUT/fanout_tool" 2>"$OUT/fanout_tool.build"; then
    rm -f "$shm"
    "$OUT/fan_loop" --ticks 400000 >"$OUT/fan_loop.run" 2>&1
    "$OUT/fan_eq" --ticks 400000 --opt path="$shm" $([ $guard_ok -eq 1 ] && echo --guard) >"$OUT/fan0.run" 2>&1
    rm -f "$shm"
    c0=$(field "state checksum" "$OUT/fan_loop.run")$(field "ports checksum" "$OUT/fan_loop.run")
    c1=$(field "state checksum" "$OUT/fan0.run")$(field "ports checksum" "$OUT/fan0.run")
    [ -n "$c1" ] && [ "$c0" = "$c1" ] && ok "same state and same bytes sent as with the loopback transport; send and recv made no system call" || bad "fanout vs loopback ($c0 / $c1)"
    ("$OUT/fanout_tool" read "$shm" data 1200 >"$OUT/reader1.out" 2>&1; echo $? >"$OUT/reader1.code") &
    ("$OUT/fanout_tool" read "$shm" data 1200 >"$OUT/reader2.out" 2>&1; echo $? >"$OUT/reader2.code") &
    ("$OUT/fanout_tool" read "$shm" data 1200 >"$OUT/reader3.out" 2>&1; echo $? >"$OUT/reader3.code") &
    sleep 0.2
    "$OUT/fan" --ticks 1500000 --opt path="$shm" >"$OUT/fan3.run" 2>&1
    wait
    "$OUT/fan" --ticks 1500000 --opt path="$shm" >"$OUT/fan3ref.run" 2>&1
    r=$(cat "$OUT/reader1.code" "$OUT/reader2.code" "$OUT/reader3.code" | tr -d '\n')
    c2=$(field "state checksum" "$OUT/fan3.run")
    c3=$(field "state checksum" "$OUT/fan3ref.run")
    [ "$r" = 000 ] && [ -n "$c2" ] && [ "$c2" = "$c3" ] && ok "three concurrent readers: $(awk '{ n += $2 } END { print n }' "$OUT"/reader?.out) reads, no inconsistent copy, writer state unchanged" ||
        bad "fanout readers (exit codes $r, $c2 / $c3): $(cat "$OUT/reader1.out")"
    ("$OUT/fanout_tool" write "$shm" cmd 800 >"$OUT/writer.out" 2>&1) &
    sleep 0.2
    "$OUT/fan" --ticks 1200000 --opt path="$shm" $([ $guard_ok -eq 1 ] && echo --guard) >"$OUT/fan_in.run" 2>&1
    wait
    fresh=$(sed -n 's/.*receives: \([0-9]*\) fresh.*/\1/p' "$OUT/fan_in.run")
    [ -n "$fresh" ] && [ "$fresh" -gt 0 ] && ok "input port: $fresh fresh values taken from a concurrent writer without waiting ($(sed -n 's/.*receives: //p' "$OUT/fan_in.run" | tr -d ')'))" ||
        bad "fanout input ($(field ports "$OUT/fan_in.run"))"
    rm -f "$shm"
else
    bad "build fan-out test: $(tail -2 "$OUT/fan.build" | tr '\n' ' ')"
fi

echo "12. remote site in another process (shared-memory mailboxes)"
ncpu=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
if [ "$ncpu" -ge 2 ]; then
    box="$OUT/mailbox"
    [ -d /dev/shm ] && [ -w /dev/shm ] && box="/dev/shm/fz_test_$$"
    build "$ROOT/examples/closed_loop.fz" "$OUT/cl_shm" --backend shm
    "$OUT/closed_loop" --serve "$box" 2>"$OUT/server.log" &
    srv=$!
    FZ_SHM="$box" "$OUT/cl_shm" --ticks 300 $([ $guard_ok -eq 1 ] && echo --guard) >"$OUT/cl_shm.run" 2>&1
    code=$?
    "$OUT/closed_loop" --stop "$box" >/dev/null 2>&1
    wait $srv 2>/dev/null
    rm -f "$box"
    c1=$(field "state checksum" "$OUT/closed_loop.run1")
    c2=$(field "state checksum" "$OUT/cl_shm.run")
    [ $code -eq 0 ] && [ -n "$c2" ] && [ "$c1" = "$c2" ] && ok "two-process run reproduces the in-process state ($c2), client loop free of system calls" ||
        bad "shared-memory run (exit $code, $c1 / $c2)"
else
    skipped "two-process test (needs 2 CPUs)"
fi

echo "13. language: generate construct, delays, noise term"
if build "$ROOT/tests/gen_equiv.fz" "$OUT/gen_equiv"; then
    "$OUT/gen_equiv" --ticks 400 --trace "$OUT/gen_equiv.csv" >/dev/null 2>&1
    "$OUT/closed_loop" --ticks 400 --trace "$OUT/closed_loop.csv" >/dev/null 2>&1
    cmp -s "$OUT/gen_equiv.csv" "$OUT/closed_loop.csv" && ok "a model written with for / @ gives exactly the trace of the hand-written model" || bad "generate construct"
else
    bad "build gen_equiv"
fi
if [ -n "$PY" ]; then
    "$OUT/xi_noise" --ticks 1500 --trace "$OUT/xi_noise.csv" >/dev/null 2>&1
    $PY "$ROOT/tests/xi_noise_check.py" "$OUT/xi_noise.csv" >"$OUT/xi_noise.out" 2>&1 && ok "noise term: variance and correlation of the discrete scheme; rand / randn moments ($(grep -c 'ok  ' "$OUT/xi_noise.out") checks)" ||
        bad "xi noise statistics: $(grep FAIL "$OUT/xi_noise.out" | head -2 | tr '\n' ' ')"
    "$OUT/vqe_spsa" --ticks 1500 --trace "$OUT/vqe.csv" >/dev/null 2>&1
    $PY "$ROOT/tests/examples_check.py" vqe "$OUT/vqe.csv" >"$OUT/vqe.out" 2>&1 && ok "$(cat "$OUT/vqe.out")" || bad "$(cat "$OUT/vqe.out")"
    "$OUT/phase_lock" --ticks 3000 --trace "$OUT/pll.csv" >/dev/null 2>&1
    $PY "$ROOT/tests/examples_check.py" pll "$OUT/pll.csv" >"$OUT/pll.out" 2>&1 && ok "$(cat "$OUT/pll.out")" || bad "$(cat "$OUT/pll.out")"
    "$OUT/syndrome_feedback" --ticks 1500 --trace "$OUT/synd.csv" >/dev/null 2>&1
    $PY "$ROOT/tests/examples_check.py" synd "$OUT/synd.csv" >"$OUT/synd.out" 2>&1 && ok "$(cat "$OUT/synd.out")" || bad "$(cat "$OUT/synd.out")"
else
    skipped "statistics and example acceptance checks (python3 not found)"
fi

echo "14. wide circuits and other backends"
if build "$ROOT/examples/scale80.fz" "$OUT/s80_mps" --backend mps && "$OUT/s80_mps" --ticks 200 >"$OUT/s80_mps.run" 2>&1; then
    grep -q "largest discarded weight 0 - exact" "$OUT/s80_mps.run" && ok "80 qubits x 4 layers with the matrix-product-state backend, nothing discarded: $(field "tick time" "$OUT/s80_mps.run")" ||
        bad "scale80 on mps is not exact: $(field backend "$OUT/s80_mps.run")"
else
    bad "scale80 with mps"
fi
if build "$ROOT/examples/closed_loop.fz" "$OUT/cl_null" --backend null && "$OUT/cl_null" --ticks 2000 >"$OUT/cl_null.run" 2>&1; then
    ok "closed_loop with the null backend: $(field "tick time" "$OUT/cl_null.run")"
else
    bad "null backend"
fi
"$FUSEC" export "$ROOT/examples/syndrome_feedback.fz" --format qasm3 >"$OUT/synd.qasm" 2>&1 && grep -q "if (!c\[1\])" "$OUT/synd.qasm" &&
    "$FUSEC" export "$ROOT/examples/syndrome_feedback.fz" --format cudaq >"$OUT/synd_cudaq.py" 2>&1 && grep -q "if not c1:" "$OUT/synd_cudaq.py" &&
    ok "export of a dynamic circuit as OpenQASM 3 and as a CUDA-Q kernel" || bad "export"

echo "15. boundary audit"
sh "$ROOT/tools/audit.sh" >"$OUT/audit.out" 2>&1 && ok "$(tail -1 "$OUT/audit.out")" || bad "audit: $(grep FAIL "$OUT/audit.out" | head -3 | tr '\n' ' ')"

echo "16. cross-checks against Brian2, Qiskit and CUDA-Q (optional)"
if [ -n "$PY" ] && $PY -c "import brian2" 2>/dev/null; then
    $PY "$ROOT/tests/crosscheck/brian_check.py" --fusec "$FUSEC" >"$OUT/brian.out" 2>&1 &&
        ok "$(tail -1 "$OUT/brian.out")" || bad "brian2 cross-check: $(tail -3 "$OUT/brian.out" | tr '\n' ' ')"
else
    skipped "brian2 cross-check (python3 with brian2 not found)"
fi
if [ -n "$PY" ] && $PY -c "import qiskit" 2>/dev/null; then
    $PY "$ROOT/tests/crosscheck/qiskit_check.py" --fusec "$FUSEC" >"$OUT/qiskit.out" 2>&1 &&
        ok "qiskit: $(grep -c . "$OUT/qiskit.out") result lines, last: $(tail -1 "$OUT/qiskit.out")" || bad "qiskit cross-check: $(tail -3 "$OUT/qiskit.out" | tr '\n' ' ')"
else
    skipped "qiskit cross-check (python3 with qiskit not found)"
fi
if [ -n "$PY" ] && $PY -c "import qiskit, qiskit_aer, ctypes" 2>/dev/null && [ -f "$OUT/syndrome_feedback.so" ] && [ -f "$OUT/vqe_spsa.so" ]; then
    $PY "$ROOT/tests/bridge_check.py" "$OUT/syndrome_feedback.so" "$OUT/vqe_spsa.so" >"$OUT/bridge.out" 2>/dev/null &&
        ok "$(tail -1 "$OUT/bridge.out")" || bad "qiskit bridge: $(tail -2 "$OUT/bridge.out" | tr '\n' ' ')"
else
    skipped "qiskit bridge (python3 with qiskit and qiskit-aer not found)"
fi
if [ -n "$PY" ] && $PY -c "import cudaq" 2>/dev/null; then
    $PY "$ROOT/tests/crosscheck/cudaq_check.py" --fusec "$FUSEC" 2>/dev/null | grep -v Warning >"$OUT/cudaq.out"
    grep -q "cudaq cross-check: OK" "$OUT/cudaq.out" && ok "$(head -1 "$OUT/cudaq.out")" || bad "cudaq cross-check: $(tail -3 "$OUT/cudaq.out" | tr '\n' ' ')"
else
    skipped "cudaq cross-check (python3 with cudaq not found)"
fi

echo "17. scan: reading existing Python for round trips, transfers and timing gaps"
SC="$ROOT/tests/scan"
sh "$SC/check.sh" "$FUSEC" >"$OUT/scan_examples.out" 2>&1 && ok "$(tail -1 "$OUT/scan_examples.out")" || bad "scan examples: $(tr '\n' ' ' <"$OUT/scan_examples.out" | cut -c1-300)"
"$FUSEC" scan --lang en "$SC/sweep_fixed.py" >"$OUT/scan_a.out" 2>&1
a=$?
"$FUSEC" scan --lang en "$SC/sweep.py" >"$OUT/scan_b.out" 2>&1
b=$?
"$FUSEC" scan --lang en "$SC/closed_loop.py" >"$OUT/scan_c.out" 2>&1
c=$?
"$FUSEC" scan --lang en "$SC/sweep.py" "$OUT/no_such_file.py" >"$OUT/scan_d.out" 2>&1
d=$?
[ "$a $b $c $d" = "0 2 0 1" ] && grep -q "R1F \[note\]" "$OUT/scan_c.out" && ok "exit status: 0 clean, 2 findings to check, 0 notes only, 1 unreadable file" || bad "scan exit statuses ($a $b $c $d)"
n_text=$("$FUSEC" scan --lang en --brief "$SC" | grep -c "^$SC/")
n_files=$(ls "$SC"/*.py | wc -l)
"$FUSEC" scan --lang en --brief "$SC" | tail -1 | grep -q "^scan: $n_files file(s)" && ok "a directory is read file by file ($n_files files, $n_text findings)" || bad "scan of a directory"
n_ja=$("$FUSEC" scan --lang ja --brief "$SC" | grep -c "^$SC/")
n_def=$("$FUSEC" scan --lang en --brief --level definite "$SC" | grep -c "^$SC/")
n_def_want=$("$FUSEC" scan --lang en --brief "$SC" | grep -c "^$SC/.*\[definite\]")
[ "$n_ja" = "$n_text" ] && "$FUSEC" scan --lang ja "$SC/sweep.py" | grep -q "確定" && [ "$n_def" = "$n_def_want" ] && [ "$n_def" -gt 0 ] &&
    ok "the Japanese report has the same $n_text findings; --level definite keeps $n_def of them" || bad "scan --lang ja / --level ($n_ja vs $n_text, $n_def vs $n_def_want)"
if [ -n "$PY" ]; then
    n_json=$("$FUSEC" scan --lang en --json "$SC" | $PY -c "import json, sys; d = json.load(sys.stdin); print(len(d)); assert all(set(x) == {'file', 'line', 'column', 'rule', 'level', 'title', 'detail'} for x in d)" 2>"$OUT/scan_json.err")
    [ "$n_json" = "$n_text" ] && ok "--json is valid JSON with the same $n_text findings" || bad "scan --json ($n_json vs $n_text): $(cat "$OUT/scan_json.err")"
else
    skipped "scan --json (python3 not found)"
fi
# the files are read, never run: a file whose first statements would leave marks if it were executed or imported
mkdir -p "$OUT/scan_side"
{
    echo "import os"
    echo "open(\"$OUT/scan_side/marker_open\", \"w\").write(\"x\")"
    echo "os.system(\"touch $OUT/scan_side/marker_system\")"
    echo "from qiskit_aer import AerSimulator"
    echo "sim = AerSimulator()"
    echo "for k in range(3):"
    echo "    counts = sim.run(make(k), shots=10).result().get_counts()"
} >"$OUT/scan_side/effect.py"
"$FUSEC" scan --lang en --brief "$OUT/scan_side/effect.py" >"$OUT/scan_side.out" 2>&1
[ $? -eq 2 ] && grep -q ":7: R1 " "$OUT/scan_side.out" && [ ! -e "$OUT/scan_side/marker_open" ] && [ ! -e "$OUT/scan_side/marker_system" ] &&
    ok "a scanned file is not executed (its side effects did not happen; its loop was still reported)" || bad "scan executed its input or missed the loop"
printf 'x = 1\000\001\002\n' >"$OUT/scan_side/binary.py"
head -c 3000 "$FUSEC" >"$OUT/scan_side/elf.py"
: >"$OUT/scan_side/empty.py"
"$FUSEC" scan "$OUT/scan_side/binary.py" "$OUT/scan_side/elf.py" >"$OUT/scan_bin.out" 2>&1
a=$?
"$FUSEC" scan --lang en "$OUT/scan_side/empty.py" >"$OUT/scan_empty.out" 2>&1
b=$?
[ "$a $b" = "1 0" ] && ok "binary input is refused with exit status 1, an empty file is accepted" || bad "scan of binary / empty input ($a $b)"
if have strace; then
    strace -f -o "$OUT/scan.strace" "$FUSEC" scan --lang en --brief "$SC" "$ROOT/tools" "$ROOT/bench" >/dev/null 2>&1
    n_net=$(grep -cE '^[0-9]+ +(socket|connect|bind|sendto|sendmsg|recvfrom|recvmsg)\(' "$OUT/scan.strace")
    n_wr=$(grep -E '^[0-9]+ +(open|openat|creat)\(' "$OUT/scan.strace" | grep -cE 'O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND|creat\(')
    n_exec=$(grep -cE '^[0-9]+ +(execve|execveat|fork|vfork|clone|clone3)\(' "$OUT/scan.strace")
    n_mod=$(grep -cE '^[0-9]+ +(unlink|unlinkat|rename|renameat|renameat2|mkdir|mkdirat|rmdir|chmod|fchmod|fchmodat|truncate|ftruncate|link|linkat|symlink|symlinkat)\(' "$OUT/scan.strace")
    [ "$n_net $n_wr $n_exec $n_mod" = "0 0 1 0" ] && ok "system calls of a scan: no network call, no file opened for writing, no process started, nothing renamed or removed" ||
        bad "scan system calls (network $n_net, write opens $n_wr, exec/fork $n_exec, modifications $n_mod)"
else
    skipped "system calls of a scan (strace not found)"
fi
if [ -n "$PY" ] && $PY -c "import qiskit, qiskit_aer" 2>/dev/null; then
    r_ok=1
    r_n=0
    r_list="sweep sweep_fixed closed_loop early_stop two_per_step helper optimiser chain two_places rebuilt_each_time reused_name branches states timing_gather class_sweep lookalikes lambdas"
    $PY -c "import brian2" 2>/dev/null && r_list="$r_list brian_netop brian_loop"
    $PY -c "import cudaq" 2>/dev/null && r_list="$r_list cudaq_sweep"
    $PY -c "import sys; sys.exit(sys.version_info < (3, 12))" 2>/dev/null && r_list="$r_list syntax_py312"
    for ex in $r_list; do
        r_n=$((r_n + 1))
        (cd "$OUT/scan_side" && $PY "$SC/$ex.py" >"$OUT/scan_run_$ex.out" 2>&1) || {
            r_ok=0
            echo "    $ex.py: $(tail -1 "$OUT/scan_run_$ex.out")"
        }
    done
    r_all=$(ls "$SC"/*.py | wc -l)
    [ $r_ok -eq 1 ] && ok "the examples of tests/scan are real programs: $r_n of $r_all run with what is installed here (the other $((r_all - r_n)) need a GPU library, code that is not here, or a newer Python)" || bad "a scan example does not run"
else
    skipped "running the scan examples (python3 with qiskit and qiskit-aer not found)"
fi

echo "18. regression items for the defects fixed in 0.3.2"
for rf in "$ROOT"/tests/regress032_*.sh; do
    [ -f "$rf" ] && . "$rf"
done

echo
echo "passed $pass, failed $fail, skipped $skip"
[ $fail -eq 0 ]
