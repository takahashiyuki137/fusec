/* mps_probe.c - helper of tests/gpu/mps_accuracy.py: runs the matrix-product-state backend on one
 * static circuit with one bond-dimension limit chi and writes the resulting state as tensors.
 *
 * The backend is runtime/backend_mps.c itself, included unchanged into this file so that the helper
 * can read its tensors. The circuit runs the way the test hook fz_mps_run (used by tests/mps_test.c)
 * runs it: the state is reset, then the backend's run_gate is called for every operation in order.
 * Around each operation the backend's running maximum of the discarded weight is set to 0 and read
 * back, which gives the weight discarded by that operation (the largest one, if the operation needed
 * several two-site updates because its qubits were not neighbours); the running maximum is restored
 * afterwards, so fz_mps_discarded() and the backend line are what a generated program would report.
 *
 * Input (text): "n nslots nops", the nslots slot values, then one line per operation
 *     kind q0 q1 slot angle        (kind as in fz_abi.h, only gates; slot -1: the constant angle)
 * Output, on stdout:
 *     chi=.. max_bond=.. discarded_max=.. reported_max=.. discarded_sum=.. angle_sum=.. angle_bound=..
 *     truncating_ops=.. two_site=.. moves=..
 *     backend=<fz_backend_name()>
 * discarded_max and discarded_sum are the largest and the sum of the per-operation weights w, angle_sum
 * is the sum of asin(sqrt(w)); two_site counts the two-site updates (one per cx plus one per move of a qubit
 * next to its partner, moves counts the latter). A cx on qubits d sites apart makes d two-site updates,
 * each of which may truncate, and w is the largest of them; angle_bound is the sum of d * asin(sqrt(w)),
 * which is at least the sum of asin(sqrt(.)) over all single truncations (equal to angle_sum when every
 * cx acts on neighbours). The tensors go to OUT (binary, native byte order):
 * int32 n, int32 D[0..n] (bond dimensions), int32 at[0..n-1] (logical qubit at each site), then for
 * every site p the D[p] x 2 x D[p+1] complex doubles in the order [left][state][right].
 *
 * Build with the flags 'fusec build' uses for a backend:
 *     cc -std=c11 -O2 -ffp-contract=off -fno-math-errno -Iruntime tests/gpu/mps_probe.c -o mps_probe -lm
 * Usage: mps_probe CIRCUIT CHI OUT
 */
#include "backend_mps.c"

static int bad(const char *what, const char *file)
{
    fprintf(stderr, "mps_probe: %s (%s)\n", what, file);
    return 2;
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: mps_probe CIRCUIT CHI OUT\n");
        return 2;
    }
    FILE *f = fopen(argv[1], "r");
    int n, nslots, nops;
    if (!f || fscanf(f, "%d %d %d", &n, &nslots, &nops) != 3 || n < 1 || n > 4096 || nslots < 0 || nops < 0)
        return bad("cannot read the circuit header", argv[1]);
    double *slots = calloc((size_t)nslots + 1, sizeof *slots);
    fz_qop_t *ops = calloc((size_t)nops + 1, sizeof *ops);
    int32_t *meas = calloc((size_t)n, sizeof *meas);
    if (!slots || !ops || !meas)
        return bad("out of memory", argv[1]);
    for (int i = 0; i < nslots; i++)
        if (fscanf(f, "%lf", &slots[i]) != 1)
            return bad("cannot read a slot value", argv[1]);
    for (int i = 0; i < nops; i++) {
        int kind, q0, q1, slot;
        double angle;
        if (fscanf(f, "%d %d %d %d %lf", &kind, &q0, &q1, &slot, &angle) != 5 || kind < FZQ_ID || kind > FZQ_CX || q0 < 0 || q0 >= n ||
            q1 < 0 || q1 >= n || slot < -1 || slot >= nslots || (kind == FZQ_CX && q0 == q1))
            return bad("bad operation line", argv[1]);
        ops[i].kind = (uint8_t)kind;
        ops[i].q0 = (uint16_t)q0;
        ops[i].q1 = (uint16_t)q1;
        ops[i].slot = slot;
        ops[i].angle = angle;
        ops[i].cbit = -1;
        ops[i].mbit = -1;
    }
    fclose(f);
    for (int q = 0; q < n; q++)
        meas[q] = q;
    fz_circuit_t c = {"probe", (uint32_t)n, (uint32_t)n, (uint32_t)nslots, (uint32_t)nops, ops, meas, 1, 0};
    if (fz_backend_init(&c, 1, 1) != 0 || fz_backend_option("chi", argv[2]) != 0) {
        fprintf(stderr, "mps_probe: the backend refused the circuit or chi=%s\n", argv[2]);
        return 3;
    }
    fz_backend_submit(0, slots, 1);

    mps_t *m = &g_m[0];
    reset_state(m);
    double wmax = 0, wsum = 0, asum = 0, abound = 0;
    long trunc = 0, twosite = 0, moves = 0;
    for (int i = 0; i < nops; i++) {
        const fz_qop_t *o = &ops[i];
        int d = 0;
        if (o->kind == FZQ_CX) {
            d = abs(m->where[o->q0] - m->where[o->q1]);
            moves += d - 1;
            twosite += d;
        }
        const double before = g_trunc;
        g_trunc = 0;
        run_gate(m, o);
        const double w = g_trunc;
        g_trunc = before > w ? before : w;
        if (w > 0) {
            trunc++;
            wsum += w;
            asum += asin(sqrt(w));
            abound += (d > 1 ? d : 1) * asin(sqrt(w));
            if (w > wmax)
                wmax = w;
        }
    }
    printf("chi=%d max_bond=%d discarded_max=%.17g reported_max=%.17g discarded_sum=%.17g angle_sum=%.17g angle_bound=%.17g "
           "truncating_ops=%ld two_site=%ld moves=%ld\n",
           m->chi, fz_mps_max_bond(), wmax, fz_mps_discarded(), wsum, asum, abound, trunc, twosite, moves);
    printf("backend=%s\n", fz_backend_name());

    FILE *o = fopen(argv[3], "wb");
    if (!o)
        return bad("cannot write the tensors", argv[3]);
    const int32_t nn = n;
    int ok = fwrite(&nn, sizeof nn, 1, o) == 1;
    for (int p = 0; p <= n; p++) {
        const int32_t d = m->D[p];
        ok &= fwrite(&d, sizeof d, 1, o) == 1;
    }
    for (int p = 0; p < n; p++) {
        const int32_t a = m->at[p];
        ok &= fwrite(&a, sizeof a, 1, o) == 1;
    }
    for (int p = 0; p < n; p++)
        for (int l = 0; l < m->D[p]; l++)
            for (int s = 0; s < 2; s++)
                for (int r = 0; r < m->D[p + 1]; r++) {
                    const double v[2] = {creal(T(m, p, l, s, r)), cimag(T(m, p, l, s, r))};
                    ok &= fwrite(v, sizeof v[0], 2, o) == 2;
                }
    if (fclose(o) != 0 || !ok)
        return bad("error while writing the tensors", argv[3]);
    return 0;
}
