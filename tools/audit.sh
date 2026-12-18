#!/bin/sh
# audit.sh - mechanical check that this tree holds layer-1 material only.
#
#   sh tools/audit.sh            (run from anywhere; needs sh, grep, awk, a C compiler, nm)
#
# What it checks is listed below, one line per check, with PASS or FAIL.
# What it cannot check: it is a set of text patterns and behaviour tests, not
# a legal classification. It tells you that none of the listed things is in
# the tree; it does not tell you what a regulation says about the tree.
# Re-run it after every change, and before the tree leaves your machine.
#
# This file names the patterns it searches for, so it excludes itself (and
# only itself) from the searches.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 1
FUSEC="$ROOT/fusec"
CC=${CC:-cc}
TMP=${TMPDIR:-/tmp}/fz_audit_$$
mkdir -p "$TMP"
trap 'rm -rf "$TMP"' EXIT
export FUSEC_HOME="$ROOT"
pass=0
fail=0
ok() { pass=$((pass + 1)); printf '  PASS  %s\n' "$1"; }
bad() { fail=$((fail + 1)); printf '  FAIL  %s\n' "$1"; }

CODE="src runtime tools bridges examples tests bench Makefile"
ALL="$CODE docs README.md"
files() { # every regular file under the given roots, except build output and this script
    for r in "$@"; do
        [ -e "$r" ] && find "$r" -type f ! -path '*/__pycache__/*' ! -name '*.pyc' ! -path 'tools/audit.sh'
    done
}

echo "A. names of providers, devices and facilities (whole tree, documents included)"
# Layer 1 must not carry anything that identifies a real machine or a non-public interface.
NAMES='ibm|heron|eagle|falcon|osprey|condor|quantinuum|helios|honeywell|ionq|rigetti|oqc|pasqal|quera|xanadu|d-wave|dwave|riken|aist|abci|fugaku|roquo|reimei|rokko|jhpc|nedo|kobe|理研|産総研|富岳|黎明|ろっこう|神戸'
files $ALL | xargs grep -nEi "(^|[^a-z])($NAMES)([^a-z]|\$)" 2>/dev/null >"$TMP/names"
if [ -s "$TMP/names" ]; then
    bad "provider / device / facility names found:"
    sed 's/^/          /' "$TMP/names" | head -20
else
    ok "no provider, device or facility name in $(files $ALL | wc -l | tr -d ' ') files"
fi

echo "B. device-shaped concepts (code, examples and tests)"
# Things that describe how a logical operation is realised on a machine. The only
# permitted occurrences are the compiler's own rejection messages and the test
# cases that make sure those rejections happen; they are listed here verbatim.
cat >"$TMP/allow" <<'EOF'
physical qubits ($n) are not accepted
physical qubits ($%s) are not accepted
'target' blocks were removed in fusec 0.2: a gate basis and a coupling map describe a device
--no-lower no longer exists: fusec 0.2 does not lower circuits to a gate basis at all
static const char *const unsupported[] = {"while", "def", "defcal", "delay", "box"
tests/bad_cases.txt:
tests/run_tests.sh:
tests/fuzz.py:
else if (!strcmp(nm, "transpile"))
from qiskit import QuantumCircuit, transpile
tqc = transpile(qc, sim)
tqc = transpile(dec.circuit(), sim)  # EXPECT: R2
t = transpile(qc, sim)
tbig = transpile(big, sim)
EOF
# The last six lines belong to 'fusec scan'. The scanner looks for the name of one public Python
# function in the text it reads (first line), and three of its example files and the measurement
# script call that function of the public library, with the local simulator as its target (section G).
CONCEPTS='(^|[^a-z_])(basis|coupling|transpil[a-z]*|native[ _-]?gate[a-z]*|virtual[ _-]?z|vz_[a-z]+|phase[ _-]?(reg|register|frame|tracking)|frame[ _-]?(update|change)|active[ _-]?reset|pulse[a-z]*|waveform[a-z]*|awg|fpga|defcal[a-z]*|openpulse|calibrat[a-z]*|qubit[ _-]?frequenc[a-z]*|resonator|cryo[a-z]*|dilution|layout|routing|swap[ _-]?insert[a-z]*)([^a-z_]|$)'
files $CODE | xargs grep -nEi "$CONCEPTS" 2>/dev/null | grep -vF -f "$TMP/allow" >"$TMP/concepts"
# two words in that list also have an ordinary layer-1 meaning; those uses are checked separately below
grep -vEi "outside the supported subset|is not supported|memory layout|layout of|lay(s)? out|laid out|file layout|shared-memory layout|the layout|layout:|layout and|layout \(|buffer layout|Layout" "$TMP/concepts" >"$TMP/concepts2"
if [ -s "$TMP/concepts2" ]; then
    bad "device-shaped concepts found outside the rejection messages:"
    sed 's/^/          /' "$TMP/concepts2" | head -30
else
    ok "no gate-basis, coupling, placement, pulse, frame, calibration or active-reset code"
fi
files $CODE | xargs grep -nEi "(qubit|initial)[ _-]?layout|placement of qubits|qubit[ _-]?mapping" 2>/dev/null | grep -vF -f "$TMP/allow" >"$TMP/qlayout"
[ -s "$TMP/qlayout" ] && { bad "qubit placement code or text found:"; sed 's/^/          /' "$TMP/qlayout" | head; } ||
    ok "the word 'layout' is only used for memory and file layouts, never for qubits"
files src runtime examples tests bridges tools bench | grep -E '\.(fz|qasm|c|h|inc|py)$' | xargs grep -nE '\$[0-9]' 2>/dev/null | grep -vF -f "$TMP/allow" >"$TMP/phys"
[ -s "$TMP/phys" ] && { bad "physical-qubit syntax (\$n) found:"; sed 's/^/          /' "$TMP/phys" | head; } ||
    ok "no physical-qubit syntax in models, circuits or generated text"

echo "C. network and cryptography (compiler and runtime sources)"
NET='(^|[^a-z_])(socket|connect|bind|listen|accept|getaddrinfo|gethostbyname|sendto|recvfrom)[ ]*\(|(^|[^a-z_])(curl|wget)([^a-z_]|$)|https?://|(^|[^a-z_])(ssl|tls|aes|rsa|ecdsa|hmac|sha[0-9]+|md5|cipher|encrypt[a-z]*|decrypt[a-z]*)([^a-z_]|$)'
files src runtime bridges | xargs grep -nEi "$NET" 2>/dev/null >"$TMP/net"
[ -s "$TMP/net" ] && { bad "network or cryptography API found:"; sed 's/^/          /' "$TMP/net" | head; } ||
    ok "no socket, URL or cryptographic code in src/, runtime/ and bridges/"

echo "D. the compiler refuses device-level input"
if [ ! -x "$FUSEC" ]; then
    bad "the compiler is not built (run make first); behaviour checks skipped"
else
    refuse() { # label, expected message fragment, circuit statement
        printf 'model audit_case; dt = 1*ms;\ncircuit qc {\n  qubit[2] q;\n  bit[2] c;\n  %s\n  c = measure q;\n}\nloop { m = sample qc() shots 2; }\n' "$3" >"$TMP/case.fz"
        "$FUSEC" check "$TMP/case.fz" >"$TMP/case.out" 2>&1
        code=$?
        [ $code -eq 1 ] && grep -qF -- "$2" "$TMP/case.out" && ok "rejected: $1" || bad "NOT rejected: $1 (exit $code: $(head -1 "$TMP/case.out"))"
    }
    refuse 'a gate on a physical qubit ($0)' 'physical qubits' 'x $0;'
    refuse 'a calibration definition (defcal)' "outside the supported subset" 'defcal x $0 { }'
    refuse 'a calibration block (cal)' "outside the supported subset" 'cal { }'
    refuse 'a timing instruction (delay)' "outside the supported subset" 'delay[100] q[0];'
    refuse 'a timing box (box)' "outside the supported subset" 'box { x q[0]; }'
    refuse 'a frame declaration' "is not supported" 'frame f;'
    refuse 'a stretch declaration' "is not supported" 'stretch s;'
    printf 'model audit_case; dt = 1*ms;\ntarget dev { basis rz, sx, cx; }\ncircuit qc { qubit[1] q; bit[1] c; x q[0]; c = measure q; }\nloop { m = sample qc() shots 2; }\n' >"$TMP/case.fz"
    "$FUSEC" check "$TMP/case.fz" >"$TMP/case.out" 2>&1
    [ $? -eq 1 ] && grep -q "were removed" "$TMP/case.out" && ok "rejected: a target block (gate basis / connectivity)" || bad "NOT rejected: target block"
    "$FUSEC" check --no-lower "$ROOT/examples/minimal.fz" >"$TMP/case.out" 2>&1
    [ $? -ne 0 ] && grep -q "no longer exists" "$TMP/case.out" && ok "rejected: the old lowering switch (--no-lower)" || bad "NOT rejected: --no-lower"

    echo "E. what generated code depends on"
    # A model built as a library with the portable math is one translation unit. Whatever it
    # still needs from outside must be the port functions of fz_abi.h and nothing else.
    closure=1
    n=0
    for m in "$ROOT"/examples/*.fz; do
        name=$(basename "$m" .fz)
        [ "$name" = over_budget ] && continue
        "$FUSEC" emit "$m" --lib --math portable -o "$TMP/$name.c" >/dev/null 2>&1 || { bad "emit $name"; closure=0; continue; }
        $CC -std=c11 -O2 -DFZ_MATH_PORTABLE -ffp-contract=off -fno-math-errno -I"$ROOT/runtime" -c "$TMP/$name.c" -o "$TMP/$name.o" 2>"$TMP/$name.err" || { bad "compile $name"; closure=0; continue; }
        nm -u "$TMP/$name.o" | awk '{ print $NF }' | grep -vE '^(fz_port_recv|fz_port_send_f64|fz_port_send_bits|fz_ports_reset|fz_ports_checksum|memcpy|memset|memmove|__stack_chk_fail|_GLOBAL_OFFSET_TABLE_)$' >"$TMP/$name.undef"
        if [ -s "$TMP/$name.undef" ]; then
            bad "$name: generated code needs symbols outside the interface: $(tr '\n' ' ' <"$TMP/$name.undef")"
            closure=0
        fi
        grep -nEi "$CONCEPTS" "$TMP/$name.c" | grep -viE "layout" >"$TMP/$name.gen"
        if [ -s "$TMP/$name.gen" ]; then
            bad "$name: device-shaped text in generated code: $(head -2 "$TMP/$name.gen" | tr '\n' ' ')"
            closure=0
        fi
        n=$((n + 1))
    done
    [ $closure -eq 1 ] && ok "$n example models: the generated code needs only the port functions (no C library, no math library, no backend-specific symbol)"

    # every circuit operation that crosses the interface is one of the logical kinds of fz_abi.h
    kinds=1
    for m in "$ROOT"/examples/*.fz; do
        "$FUSEC" ir --json --allow-over-budget "$m" 2>/dev/null |
            awk 'BEGIN { RS = "\"g\":\"" } NR > 1 { split($0, a, "\""); print a[1] }' | sort -u >"$TMP/kinds"
        grep -vE '^(id|x|y|z|h|s|sdg|t|tdg|sx|sxdg|rx|ry|rz|p|cx|measure|reset)$' "$TMP/kinds" >"$TMP/kinds.bad"
        [ -s "$TMP/kinds.bad" ] && { bad "$(basename "$m"): unexpected operation kinds: $(tr '\n' ' ' <"$TMP/kinds.bad")"; kinds=0; }
    done
    [ $kinds -eq 1 ] && ok "circuits in the IR use only the logical operation kinds of fz_abi.h"
fi

echo "F. file manifest"
if [ -f MANIFEST.sha256 ]; then
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -c MANIFEST.sha256 >"$TMP/manifest" 2>&1 && ok "all $(wc -l <MANIFEST.sha256 | tr -d ' ') files are unchanged since packaging" ||
            { bad "files differ from the manifest:"; grep -v ': OK$' "$TMP/manifest" | sed 's/^/          /' | head; }
        files $ALL | sed 's#^\./##' | sort >"$TMP/have"
        awk '{ print $2 }' MANIFEST.sha256 | sed 's#^\*##; s#^\./##' | sort >"$TMP/listed"
        comm -23 "$TMP/have" "$TMP/listed" | grep -v '^tools/audit.sh$' >"$TMP/extra"
        [ -s "$TMP/extra" ] && { bad "files that are not in the manifest:"; sed 's/^/          /' "$TMP/extra" | head; } || ok "no file outside the manifest"
    else
        printf '  skip  sha256sum is not available\n'
    fi
else
    printf '  note  no MANIFEST.sha256 here (it is written when the package is made)\n'
fi

echo "G. fusec scan (reads Python text; runs nothing, writes nothing)"
# The scanner is the one part of this tree that reads files it did not write. Its source may not contain
# a way to start a program, load code or change a file, and it opens files for reading only.
grep -nE '(^|[^a-z_])(system|popen|execl|execlp|execle|execv|execvp|execve|fork|vfork|posix_spawn|dlopen|remove|rename|unlink|rmdir|mkdir|tmpfile|freopen|chmod|truncate)[ ]*\(' src/scan.c >"$TMP/scan_calls"
grep -n 'fopen[ ]*(' src/scan.c | grep -v '"rb"' >>"$TMP/scan_calls"
[ -s "$TMP/scan_calls" ] && { bad "the scanner source can start a program, load code or change a file:"; sed 's/^/          /' "$TMP/scan_calls" | head; } ||
    ok "the scanner source has no call that starts a program, loads code or changes a file; files are opened for reading only"
# The example files that call the public preparation function do so against the local simulator and nothing else.
files tests/scan bench | xargs grep -lEi 'transpil' 2>/dev/null >"$TMP/prep_files"
: >"$TMP/prep_bad"
while IFS= read -r f; do
    grep -q 'AerSimulator' "$f" || echo "$f: no local simulator" >>"$TMP/prep_bad"
    grep -nEi 'service|get_backend|least_busy|provider|token|channel|instance[ ]*=|account' "$f" | sed "s#^#$f:#" >>"$TMP/prep_bad"
done <"$TMP/prep_files"
[ -s "$TMP/prep_bad" ] && { bad "an example prepares circuits for something other than the local simulator:"; sed 's/^/          /' "$TMP/prep_bad" | head; } ||
    ok "$(wc -l <"$TMP/prep_files" | tr -d ' ') example files call the public preparation function, each against the local simulator only"
if [ -x "$FUSEC" ]; then
    printf 'import os\nopen("%s/ran", "w").write("x")\nos.system("touch %s/ran2")\nfor k in range(3):\n    pass\n' "$TMP" "$TMP" >"$TMP/side.py"
    "$FUSEC" scan "$TMP/side.py" >/dev/null 2>&1
    [ ! -e "$TMP/ran" ] && [ ! -e "$TMP/ran2" ] && ok "a scanned file is read, not executed (its side effects did not happen)" || bad "the scanner executed its input"
fi

echo
echo "audit: $pass passed, $fail failed"
[ $fail -eq 0 ]
