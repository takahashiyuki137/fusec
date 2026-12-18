/* circ_unavailable.c - stands in for src/circ.c in the partial build of fusec
 * with the Microsoft C compiler (tests/windows/run_windows.ps1).
 *
 * src/circ.c, through runtime/fz_qsim.h, computes with C99 complex numbers
 * (double complex). That compiler does not provide them (it defines
 * __STDC_NO_COMPLEX__), so src/circ.c cannot be compiled with it and, without
 * changing the sources, there is no complete build of fusec on Windows. Linking
 * this file in place of src/circ.c gives everything else: 'fusec scan', and the
 * commands applied to a model that has no circuit. Each function below stops
 * with an error, so a model with a circuit is refused, never mishandled.
 */
#include "model.h"

static void no_circuits(void)
{
    die("circuits are not available in this build: src/circ.c needs C99 complex arithmetic, which this C compiler "
        "does not provide (see tests/windows/compat/circ_unavailable.c)");
}

void circuit_build(Model *m, Circuit *c)
{
    (void)m, (void)c;
    no_circuits();
}

void circuit_probs(const Circuit *c, const double *in, int use_source, double *out)
{
    (void)c, (void)in, (void)use_source, (void)out;
    no_circuits();
}

void circuit_outcomes(const Circuit *c, const double *in, int use_source, double *out)
{
    (void)c, (void)in, (void)use_source, (void)out;
    no_circuits();
}

char *affine_str(const Circuit *c, const Affine *a)
{
    (void)c, (void)a;
    no_circuits();
    return NULL;
}

char *affine_qasm(const Circuit *c, const Affine *a)
{
    (void)c, (void)a;
    no_circuits();
    return NULL;
}

const char *qg_name(int kind)
{
    (void)kind;
    no_circuits();
    return NULL;
}

int qg_is_rot(int kind)
{
    (void)kind;
    no_circuits();
    return 0;
}
