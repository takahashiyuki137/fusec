# regress032_scan.sh -- 0.3.2 scan fixes (sourced by tests/run_tests.sh)
# F7: a parenthesized decorator (PEP 614) still marks a cudaq kernel, so a
# kernel defined inside a loop is reported (R2 "definition of kernel").
printf 'import cudaq\nfor t in range(10):\n    @(cudaq.kernel)\n    def k():\n        q = cudaq.qvector(2)\n    cudaq.sample(k)\n' > "$OUT/r032_f7.py"
if "$FUSEC" scan "$OUT/r032_f7.py" 2>&1 | grep -q "definition of kernel .k. in the for loop"; then
    ok "regress032 scan F7 parenthesized decorator @(cudaq.kernel)"
else
    bad "regress032 scan F7 parenthesized decorator @(cudaq.kernel)"
fi
# F4: t-string prefixes (t, rt, Tr ...) nest like f-strings; a quote inside a
# replacement field must not end the string (here it would open a paren).
for pre in t rt Tr; do
    printf 'import cudaq\nfor t in range(10):\n    s = %s"{"("}"\n    @cudaq.kernel\n    def k():\n        q = cudaq.qvector(2)\n    cudaq.sample(k)\n' "$pre" > "$OUT/r032_f4_$pre.py"
    if "$FUSEC" scan "$OUT/r032_f4_$pre.py" 2>&1 | grep -q "definition of kernel .k. in the for loop"; then
        ok "regress032 scan F4 template string prefix $pre with quotes in a field"
    else
        bad "regress032 scan F4 template string prefix $pre with quotes in a field"
    fi
done
