# 0.3.2 regressions: portable math (runtime/fz_math.h and its Python twin
# tools/fz_math.py). Sourced by tests/run_tests.sh (ROOT, FUSEC, OUT, ok, bad).
cat > "$OUT/r032_math.c" <<'CEOF'
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "fz_math.h"
static uint64_t b(double d) { uint64_t u; memcpy(&u, &d, sizeof u); return u; }
int main(void) {
    const double nz = -0.0;
    /* log10(10) must be exactly 1 (FZM_INV_LN10 = nearest double to 1/ln10) */
    printf("log10 %d\n", b(fz_m_log10(10.0)) == b(1.0));
    /* C99 Annex F: f(-0) = -0 */
    printf("negzero %d\n", b(fz_m_sin(nz)) == b(nz) && b(fz_m_tan(nz)) == b(nz) &&
           b(fz_m_sinh(nz)) == b(nz) && b(fz_m_tanh(nz)) == b(nz) &&
           b(fz_m_expm1(nz)) == b(nz));
    /* C99 Annex F pow: pow(1, NaN) = 1, pow(-1, +-inf) = 1, pow(x, +-inf) for |x| < 1, |x| > 1 */
    printf("powinf %d\n", b(fz_m_pow(1.0, FZM_NAN)) == b(1.0) &&
           b(fz_m_pow(-1.0, FZM_INF)) == b(1.0) && b(fz_m_pow(-1.0, -FZM_INF)) == b(1.0) &&
           b(fz_m_pow(-2.0, FZM_INF)) == b(FZM_INF) && b(fz_m_pow(-2.0, -FZM_INF)) == b(0.0) &&
           b(fz_m_pow(-0.5, FZM_INF)) == b(0.0) && b(fz_m_pow(-0.5, -FZM_INF)) == b(FZM_INF));
    return 0;
}
CEOF
if cc -std=c11 -O1 -DFZ_MATH_PORTABLE -I"$ROOT/runtime" -o "$OUT/r032_math" "$OUT/r032_math.c" -lm 2>"$OUT/r032_math.err"; then
    "$OUT/r032_math" > "$OUT/r032_math.out" 2>&1
else
    : > "$OUT/r032_math.out"
fi
if grep -qx "log10 1" "$OUT/r032_math.out"; then
    ok "regress032 math: C log10(10) == 1 bit-exact (FZM_INV_LN10)"
else
    bad "regress032 math: C log10(10) == 1 bit-exact (FZM_INV_LN10)"
fi
if grep -qx "negzero 1" "$OUT/r032_math.out"; then
    ok "regress032 math: C sin/tan/sinh/tanh/expm1(-0) == -0"
else
    bad "regress032 math: C sin/tan/sinh/tanh/expm1(-0) == -0"
fi
if grep -qx "powinf 1" "$OUT/r032_math.out"; then
    ok "regress032 math: C pow(1, NaN), pow(-1, +-inf), pow(x<0, +-inf) per Annex F"
else
    bad "regress032 math: C pow(1, NaN), pow(-1, +-inf), pow(x<0, +-inf) per Annex F"
fi
if [ "$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import fz_math; print(fz_math.log10(10.0).hex())" "$ROOT/tools" 2>&1)" = "0x1.0000000000000p+0" ]; then
    ok "regress032 math: Python twin log10(10) == 1 bit-exact (INV_LN10)"
else
    bad "regress032 math: Python twin log10(10) == 1 bit-exact (INV_LN10)"
fi
if [ "$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import fz_math as m; print(all(f(-0.0).hex() == \"-0x0.0p+0\" for f in (m.sin, m.tan, m.sinh, m.tanh, m.expm1)))" "$ROOT/tools" 2>&1)" = "True" ]; then
    ok "regress032 math: Python twin sin/tan/sinh/tanh/expm1(-0) == -0"
else
    bad "regress032 math: Python twin sin/tan/sinh/tanh/expm1(-0) == -0"
fi
if [ "$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import fz_math as m; i = float(\"inf\"); print([m.pow(1.0, float(\"nan\")), m.pow(-1.0, i), m.pow(-1.0, -i), m.pow(-2.0, i), m.pow(-2.0, -i), m.pow(-0.5, i), m.pow(-0.5, -i)])" "$ROOT/tools" 2>&1)" = "[1.0, 1.0, 1.0, inf, 0.0, 0.0, inf]" ]; then
    ok "regress032 math: Python twin pow(1, NaN), pow(-1, +-inf), pow(x<0, +-inf) per Annex F"
else
    bad "regress032 math: Python twin pow(1, NaN), pow(-1, +-inf), pow(x<0, +-inf) per Annex F"
fi
