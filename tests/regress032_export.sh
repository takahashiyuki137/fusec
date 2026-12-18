# regress032_export.sh - 0.3.2 regression items for `fusec export` (sourced by tests/run_tests.sh).
# Uses ROOT, FUSEC, OUT, ok, bad from the caller.

# 1. qasm3 conditions are written as if (c[k]) / if (!c[k]), which qiskit.qasm3.loads accepts.
"$FUSEC" export "$ROOT/examples/syndrome_feedback.fz" > "$OUT/r032_sf.qasm" 2>/dev/null
if grep -q "== [0-9]" "$OUT/r032_sf.qasm" || ! grep -q "^if (c\[[0-9]*\]) {" "$OUT/r032_sf.qasm"; then
    bad "regress032: qasm3 export writes conditions as if (c[k]) / if (!c[k])"
else
    ok "regress032: qasm3 export writes conditions as if (c[k]) / if (!c[k])"
fi

# 2./3. CUDA-Q export refuses a circuit name that is a Python keyword or a name the kernel body calls.
for r032_name in lambda ry; do
    sed "s/circuit code on qpu/circuit $r032_name on qpu/; s/sample code/sample $r032_name/g" \
        "$ROOT/examples/syndrome_feedback.fz" > "$OUT/r032_$r032_name.fz"
    if "$FUSEC" export --format cudaq --circuit "$r032_name" "$OUT/r032_$r032_name.fz" > "$OUT/r032_$r032_name.py" 2> "$OUT/r032_$r032_name.err"; then
        bad "regress032: cudaq export refuses circuit name $r032_name"
    elif grep -q "cannot be a CUDA-Q kernel name" "$OUT/r032_$r032_name.err"; then
        ok "regress032: cudaq export refuses circuit name $r032_name"
    else
        bad "regress032: cudaq export refuses circuit name $r032_name"
    fi
done
