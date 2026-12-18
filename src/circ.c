/* fusec - circuits: unrolling the OpenQASM 3 subset, peephole optimisation,
 * parameter-slot extraction and translation validation.
 *
 * Circuits stay at the logical level: named gates on logical qubits.
 * Nothing in this layer maps an operation to a particular machine; whatever
 * executes a circuit receives the logical operation list through fz_abi.h
 * and does its own machine-specific work.
 *
 * After these passes a circuit is a frozen list of operations plus a vector
 * of parameter slots. Each slot is an affine function of the circuit inputs.
 * Per tick, only the slot values change. A dynamic circuit additionally
 * contains measurement, reset and operations conditioned on a classical bit
 * measured earlier in the same shot; all of that happens inside the shot,
 * without returning to the host.
 */
#include "model.h"
#include "../runtime/fz_qsim.h"

_Static_assert((int)QG_ID == (int)FZQ_ID && (int)QG_SX == (int)FZQ_SX && (int)QG_RX == (int)FZQ_RX &&
                   (int)QG_RZ == (int)FZQ_RZ && (int)QG_P == (int)FZQ_P && (int)QG_CX == (int)FZQ_CX &&
                   (int)QG_MEASURE == (int)FZQ_MEASURE && (int)QG_RESET == (int)FZQ_RESET,
               "compiler operation codes must match the runtime codes");

#define TWO_PI 6.28318530717958647692
#define PI 3.14159265358979323846
#define MAX_QUBITS 4096
#define MAX_OPS 4000000

const char *qg_name(int kind)
{
    static const char *const n[] = {"id", "x",  "y",  "z",  "h", "s",  "sdg",     "t",    "tdg",
                                    "sx", "sxdg", "rx", "ry", "rz", "p", "cx", "measure", "reset"};
    return kind >= 0 && kind < QG__N ? n[kind] : "?";
}

int qg_is_rot(int k) { return k == QG_RX || k == QG_RY || k == QG_RZ || k == QG_P; }
#define is_rot qg_is_rot

/* ---------------------------------------------------------------- affine */

static Affine aff_const(double c)
{
    Affine a = {c, 0, NULL, NULL};
    return a;
}

static Affine aff_term(int elem)
{
    Affine a = {0, 1, xalloc(sizeof(int)), xalloc(sizeof(double))};
    a.elem[0] = elem;
    a.a[0] = 1;
    return a;
}

/* x + sy * y, terms kept sorted by input element */
static Affine aff_add(Affine x, Affine y, double sy)
{
    Affine r = {x.c + sy * y.c, 0, xalloc(sizeof(int) * (size_t)(x.nt + y.nt + 1)),
                xalloc(sizeof(double) * (size_t)(x.nt + y.nt + 1))};
    int i = 0, j = 0;
    while (i < x.nt || j < y.nt) {
        int e;
        double a;
        if (j >= y.nt || (i < x.nt && x.elem[i] < y.elem[j])) {
            e = x.elem[i], a = x.a[i], i++;
        } else if (i >= x.nt || y.elem[j] < x.elem[i]) {
            e = y.elem[j], a = sy * y.a[j], j++;
        } else {
            e = x.elem[i], a = x.a[i] + sy * y.a[j], i++, j++;
        }
        if (a != 0.0) {
            r.elem[r.nt] = e;
            r.a[r.nt] = a;
            r.nt++;
        }
    }
    return r;
}

static Affine aff_scale(Affine x, double k) { return aff_add(aff_const(0), x, k); }

static double wrap_pi(double a)
{
    a = remainder(a, TWO_PI);
    if (a <= -PI + 1e-15)
        a += TWO_PI;
    return a;
}

static int zero_mod_2pi(double a) { return fabs(remainder(a, TWO_PI)) < 1e-12; }

static int aff_equal(const Affine *x, const Affine *y)
{
    if (x->nt != y->nt || fabs(remainder(x->c - y->c, TWO_PI)) > 1e-12)
        return 0;
    for (int i = 0; i < x->nt; i++)
        if (x->elem[i] != y->elem[i] || fabs(x->a[i] - y->a[i]) > 1e-12)
            return 0;
    return 1;
}

static double aff_eval(const Affine *a, const double *in)
{
    double v = a->c;
    for (int i = 0; i < a->nt; i++)
        v += a->a[i] * in[a->elem[i]];
    return v;
}

static char *elem_name(const Circuit *c, int elem)
{
    for (int i = 0; i < c->ninputs; i++)
        if (elem >= c->inputs[i].base && elem < c->inputs[i].base + c->inputs[i].len)
            return c->inputs[i].is_array ? xfmt("%s[%d]", c->inputs[i].name, elem - c->inputs[i].base)
                                         : xstrdup(c->inputs[i].name);
    return xfmt("in%d", elem);
}

char *affine_str(const Circuit *c, const Affine *a)
{
    char *s = xstrdup("");
    for (int i = 0; i < a->nt; i++) {
        const char *sign = a->a[i] < 0 ? "-" : (i ? "+" : "");
        double mag = fabs(a->a[i]);
        if (mag == 1.0)
            s = xfmt("%s%s%s", s, sign, elem_name(c, a->elem[i]));
        else
            s = xfmt("%s%s%.10g*%s", s, sign, mag, elem_name(c, a->elem[i]));
    }
    if (a->nt == 0)
        return xfmt("%.10g", a->c);
    if (fabs(a->c) > 1e-15)
        s = xfmt("%s%s%.10g", s, a->c < 0 ? "-" : "+", fabs(a->c));
    return s;
}

/* The same expression with full precision and flat input names (theta_3),
 * as it is written into exported circuits. */
char *affine_qasm(const Circuit *c, const Affine *a)
{
    char *s = xstrdup("");
    for (int i = 0; i < a->nt; i++) {
        char *nm = NULL;
        for (int k = 0; k < c->ninputs; k++)
            if (a->elem[i] >= c->inputs[k].base && a->elem[i] < c->inputs[k].base + c->inputs[k].len)
                nm = c->inputs[k].is_array ? xfmt("%s_%d", c->inputs[k].name, a->elem[i] - c->inputs[k].base)
                                           : xstrdup(c->inputs[k].name);
        const char *sign = a->a[i] < 0 ? "-" : (i ? "+" : "");
        double mag = fabs(a->a[i]);
        if (mag == 1.0)
            s = xfmt("%s%s%s", s, sign, nm);
        else
            s = xfmt("%s%s%.17g*%s", s, sign, mag, nm);
    }
    if (a->nt == 0)
        return xfmt("%.17g", a->c);
    if (a->c != 0.0)
        s = xfmt("%s%s%.17g", s, a->c < 0 ? "-" : "+", fabs(a->c));
    return s;
}

/* ------------------------------------------------------------- unrolling */

typedef struct {
    Model *m;
    Circuit *c;
    const char *lv[16];
    long lval[16];
    int nlv;
    char *measured;
    int cond_bit, cond_val; /* inside an if: the condition; cond_bit < 0 otherwise */
    /* frame of the user-defined gate being expanded, if any */
    const CStmt *gdef;
    const Affine *gparams;
    const int *gqubits;
    int gdepth;
} CEnv;

static QInput *find_input(Circuit *c, const char *name)
{
    for (int i = 0; i < c->ninputs; i++)
        if (!strcmp(c->inputs[i].name, name))
            return &c->inputs[i];
    return NULL;
}

static Affine cev(CEnv *e, const Expr *x);

static long cint(CEnv *e, const Expr *x, const char *what)
{
    Affine a = cev(e, x);
    if (a.nt)
        die_at(x->loc, "%s must not depend on circuit inputs", what);
    if (a.c != floor(a.c) || fabs(a.c) > 1e9)
        die_at(x->loc, "%s must be an integer (got %g)", what, a.c);
    return (long)a.c;
}

static Affine cev(CEnv *e, const Expr *x)
{
    Circuit *c = e->c;
    double v;
    switch (x->k) {
    case EX_NUM:
        return aff_const(x->num);
    case EX_VAR: {
        if (e->gdef)
            for (int i = 0; i < e->gdef->npnames; i++)
                if (!strcmp(e->gdef->pnames[i], x->name))
                    return e->gparams[i];
        for (int i = e->nlv - 1; i >= 0; i--)
            if (!strcmp(e->lv[i], x->name))
                return aff_const((double)e->lval[i]);
        for (int i = 0; i < c->nlconsts; i++)
            if (!strcmp(c->lconsts[i].name, x->name))
                return aff_const(c->lconsts[i].val);
        QInput *in = find_input(c, x->name);
        if (in) {
            if (in->is_array)
                die_at(x->loc, "input array '%s' needs an index", x->name);
            return aff_term(in->base);
        }
        if (model_const(e->m, x->name, &v) || builtin_const(x->name, &v))
            return aff_const(v);
        die_at(x->loc, "unknown identifier '%s' in circuit '%s'", x->name, c->name);
    }
    case EX_INDEX: {
        QInput *in = find_input(c, x->name);
        if (!in || !in->is_array)
            die_at(x->loc, "'%s' is not an input array of circuit '%s'", x->name, c->name);
        long k = cint(e, x->b, "input index");
        if (k < 0 || k >= in->len)
            die_at(x->loc, "index %ld is outside input '%s' (length %d)", k, in->name, in->len);
        return aff_term(in->base + (int)k);
    }
    case EX_UN: {
        Affine a = cev(e, x->a);
        if (x->op == OP_NEG)
            return aff_scale(a, -1);
        if (a.nt)
            die_at(x->loc, "logical operators cannot be applied to circuit inputs");
        return aff_const(a.c == 0.0);
    }
    case EX_BIN: {
        Affine a = cev(e, x->a), b = cev(e, x->b);
        if (x->op == OP_ADD) return aff_add(a, b, 1);
        if (x->op == OP_SUB) return aff_add(a, b, -1);
        if (x->op == OP_MUL) {
            if (!b.nt) return aff_scale(a, b.c);
            if (!a.nt) return aff_scale(b, a.c);
            die_at(x->loc, "gate angles must be affine in the circuit inputs (product of two inputs)");
        }
        if (x->op == OP_DIV && !b.nt)
            return aff_scale(a, 1.0 / b.c);
        if (a.nt || b.nt)
            die_at(x->loc, "gate angles must be affine in the circuit inputs");
        return aff_const(ex_apply_bin(x->op, a.c, b.c));
    }
    case EX_CALL: {
        double args[4];
        ex_fn_arity_ok(x->name, x->nargs, x->loc);
        for (int i = 0; i < x->nargs; i++) {
            Affine a = cev(e, x->args[i]);
            if (a.nt)
                die_at(x->loc, "gate angles must be affine in the circuit inputs (function of an input)");
            args[i] = a.c;
        }
        return aff_const(ex_apply_fn(x->name, args, x->nargs));
    }
    default:
        break;
    }
    return aff_const(0);
}

static void push_op(CEnv *e, int kind, int q0, int q1, Affine ang, Loc loc)
{
    Circuit *c = e->c;
    if (e->measured[q0] || (kind == QG_CX && e->measured[q1]))
        c->dynamic = 1; /* an operation after a measurement of the same qubit */
    if (kind == QG_RESET || e->cond_bit >= 0)
        c->dynamic = 1;
    if (c->nsrc >= MAX_OPS)
        die_at(loc, "circuit '%s' is too large (more than %d operations)", c->name, MAX_OPS);
    QOp o = {kind, q0, q1, ang, loc, 0, -1, e->cond_bit, e->cond_val, -1};
    PUSH(c->src, c->nsrc, o);
}

static void g1(CEnv *e, int kind, int q, Loc loc) { push_op(e, kind, q, 0, aff_const(0), loc); }
static void gr(CEnv *e, int kind, int q, Affine a, Loc loc) { push_op(e, kind, q, 0, a, loc); }
static void gcx(CEnv *e, int c, int t, Loc loc) { push_op(e, QG_CX, c, t, aff_const(0), loc); }

typedef struct {
    const char *name;
    int nparams, nqubits;
} GateSpec;

static const GateSpec gates[] = {
    {"id", 0, 1},  {"x", 0, 1},   {"y", 0, 1},      {"z", 0, 1},   {"h", 0, 1},   {"s", 0, 1},   {"sdg", 0, 1},
    {"t", 0, 1},   {"tdg", 0, 1}, {"sx", 0, 1},     {"sxdg", 0, 1}, {"rx", 1, 1},  {"ry", 1, 1},  {"rz", 1, 1},
    {"p", 1, 1},   {"phase", 1, 1}, {"u1", 1, 1},   {"u2", 2, 1},  {"u3", 3, 1},  {"u", 3, 1},   {"U", 3, 1},
    {"cx", 0, 2},  {"CX", 0, 2},  {"cnot", 0, 2},   {"cz", 0, 2},  {"cy", 0, 2},  {"swap", 0, 2},
    {"cp", 1, 2},  {"cphase", 1, 2}, {"cu1", 1, 2}, {"crz", 1, 2}, {"cry", 1, 2}, {"crx", 1, 2},
    {"rzz", 1, 2}, {"rxx", 1, 2}, {"ryy", 1, 2},    {NULL, 0, 0},
};

static void emit_gate(CEnv *e, const char *n, const Affine *A, const int *q, Loc loc)
{
    static const struct {
        const char *n;
        int k;
    } simple[] = {{"x", QG_X}, {"y", QG_Y}, {"z", QG_Z}, {"h", QG_H}, {"s", QG_S}, {"sdg", QG_SDG},
                  {"t", QG_T}, {"tdg", QG_TDG}, {"sx", QG_SX}, {"sxdg", QG_SXDG}, {NULL, 0}};
    for (int i = 0; simple[i].n; i++)
        if (!strcmp(n, simple[i].n)) {
            g1(e, simple[i].k, q[0], loc);
            return;
        }
    if (!strcmp(n, "id")) return;
    if (!strcmp(n, "rx")) { gr(e, QG_RX, q[0], A[0], loc); return; }
    if (!strcmp(n, "ry")) { gr(e, QG_RY, q[0], A[0], loc); return; }
    if (!strcmp(n, "rz")) { gr(e, QG_RZ, q[0], A[0], loc); return; }
    if (!strcmp(n, "p") || !strcmp(n, "phase") || !strcmp(n, "u1")) { gr(e, QG_P, q[0], A[0], loc); return; }
    if (!strcmp(n, "u2")) { /* U(pi/2, phi, lambda) = RZ(phi) RY(pi/2) RZ(lambda) up to phase */
        gr(e, QG_RZ, q[0], A[1], loc);
        gr(e, QG_RY, q[0], aff_const(PI / 2), loc);
        gr(e, QG_RZ, q[0], A[0], loc);
        return;
    }
    if (!strcmp(n, "u3") || !strcmp(n, "u") || !strcmp(n, "U")) { /* U(theta, phi, lambda) */
        gr(e, QG_RZ, q[0], A[2], loc);
        gr(e, QG_RY, q[0], A[0], loc);
        gr(e, QG_RZ, q[0], A[1], loc);
        return;
    }
    if (q[0] == q[1])
        die_at(loc, "gate '%s' is applied to the same qubit twice", n);
    if (!strcmp(n, "cx") || !strcmp(n, "CX") || !strcmp(n, "cnot")) { gcx(e, q[0], q[1], loc); return; }
    if (!strcmp(n, "cz")) {
        g1(e, QG_H, q[1], loc), gcx(e, q[0], q[1], loc), g1(e, QG_H, q[1], loc);
        return;
    }
    if (!strcmp(n, "cy")) {
        g1(e, QG_SDG, q[1], loc), gcx(e, q[0], q[1], loc), g1(e, QG_S, q[1], loc);
        return;
    }
    if (!strcmp(n, "swap")) {
        gcx(e, q[0], q[1], loc), gcx(e, q[1], q[0], loc), gcx(e, q[0], q[1], loc);
        return;
    }
    if (!strcmp(n, "cp") || !strcmp(n, "cphase") || !strcmp(n, "cu1")) {
        gr(e, QG_P, q[0], aff_scale(A[0], 0.5), loc);
        gcx(e, q[0], q[1], loc);
        gr(e, QG_P, q[1], aff_scale(A[0], -0.5), loc);
        gcx(e, q[0], q[1], loc);
        gr(e, QG_P, q[1], aff_scale(A[0], 0.5), loc);
        return;
    }
    if (!strcmp(n, "crz") || !strcmp(n, "crx")) {
        int x = !strcmp(n, "crx"); /* RX = H RZ H */
        if (x) g1(e, QG_H, q[1], loc);
        gr(e, QG_RZ, q[1], aff_scale(A[0], 0.5), loc);
        gcx(e, q[0], q[1], loc);
        gr(e, QG_RZ, q[1], aff_scale(A[0], -0.5), loc);
        gcx(e, q[0], q[1], loc);
        if (x) g1(e, QG_H, q[1], loc);
        return;
    }
    if (!strcmp(n, "cry")) {
        gr(e, QG_RY, q[1], aff_scale(A[0], 0.5), loc);
        gcx(e, q[0], q[1], loc);
        gr(e, QG_RY, q[1], aff_scale(A[0], -0.5), loc);
        gcx(e, q[0], q[1], loc);
        return;
    }
    if (!strcmp(n, "rzz") || !strcmp(n, "rxx") || !strcmp(n, "ryy")) {
        int x = !strcmp(n, "rxx"), y = !strcmp(n, "ryy");
        for (int k = 0; k < 2; k++) {
            if (x) g1(e, QG_H, q[k], loc);
            if (y) gr(e, QG_RX, q[k], aff_const(PI / 2), loc);
        }
        gcx(e, q[0], q[1], loc);
        gr(e, QG_RZ, q[1], A[0], loc);
        gcx(e, q[0], q[1], loc);
        for (int k = 0; k < 2; k++) {
            if (x) g1(e, QG_H, q[k], loc);
            if (y) gr(e, QG_RX, q[k], aff_const(-PI / 2), loc);
        }
        return;
    }
    die_at(loc, "internal: gate '%s' has no expansion", n);
}

/* Resolve a quantum operand to a list of qubit indices. */
static int qarg_qubits(CEnv *e, const QArg *a, int **out)
{
    Circuit *c = e->c;
    int *v = NULL, n = 0;
    if (e->gdef) { /* inside a gate body only the formal qubits exist */
        if (a->reg && !a->idx)
            for (int i = 0; i < e->gdef->nqnames; i++)
                if (!strcmp(e->gdef->qnames[i], a->reg)) {
                    PUSH(v, n, e->gqubits[i]);
                    *out = v;
                    return n;
                }
        die_at(a->loc, "inside gate '%s' only its formal qubits can be used", e->gdef->name);
    }
    for (int i = 0; i < c->nqregs; i++)
        if (!strcmp(c->qregs[i].name, a->reg)) {
            if (a->idx) {
                long k = cint(e, a->idx, "qubit index");
                if (k < 0 || k >= c->qregs[i].len)
                    die_at(a->loc, "qubit index %ld is outside '%s' (size %d)", k, a->reg, c->qregs[i].len);
                PUSH(v, n, c->qregs[i].base + (int)k);
            } else
                for (int k = 0; k < c->qregs[i].len; k++)
                    PUSH(v, n, c->qregs[i].base + k);
            *out = v;
            return n;
        }
    die_at(a->loc, "'%s' is not a qubit register of circuit '%s'", a->reg, c->name);
}

static int carg_bits(CEnv *e, const QArg *a, int **out)
{
    Circuit *c = e->c;
    int *v = NULL, n = 0;
    if (a->reg)
        for (int i = 0; i < c->ncregs; i++)
            if (!strcmp(c->cregs[i].name, a->reg)) {
                if (a->idx) {
                    long k = cint(e, a->idx, "bit index");
                    if (k < 0 || k >= c->cregs[i].len)
                        die_at(a->loc, "bit index %ld is outside '%s' (size %d)", k, a->reg, c->cregs[i].len);
                    PUSH(v, n, c->cregs[i].base + (int)k);
                } else
                    for (int k = 0; k < c->cregs[i].len; k++)
                        PUSH(v, n, c->cregs[i].base + k);
                *out = v;
                return n;
            }
    die_at(a->loc, "measurement target is not a classical register of circuit '%s'", c->name);
}

static void cexec(CEnv *e, CStmt **ss, int n)
{
    Circuit *c = e->c;
    for (int si = 0; si < n; si++) {
        CStmt *s = ss[si];
        switch (s->k) {
        case CS_QDECL:
        case CS_CDECL: {
            if (e->nlv)
                die_at(s->loc, "declarations are not allowed inside a for loop");
            long len = s->e ? cint(e, s->e, "register size") : 1;
            if (len < 1 || len > MAX_QUBITS)
                die_at(s->loc, "register size must be between 1 and %d", MAX_QUBITS);
            for (int i = 0; i < c->nqregs; i++)
                if (!strcmp(c->qregs[i].name, s->name))
                    die_at(s->loc, "register '%s' is declared twice", s->name);
            for (int i = 0; i < c->ncregs; i++)
                if (!strcmp(c->cregs[i].name, s->name))
                    die_at(s->loc, "register '%s' is declared twice", s->name);
            if (s->k == CS_QDECL) {
                if (c->nq + len > MAX_QUBITS)
                    die_at(s->loc, "circuit '%s' exceeds %d qubits", c->name, MAX_QUBITS);
                QReg r = {s->name, (int)len, c->nq};
                PUSH(c->qregs, c->nqregs, r);
                c->nq += (int)len;
            } else {
                if (c->nc + len > MAX_QUBITS)
                    die_at(s->loc, "circuit '%s' exceeds %d classical bits", c->name, MAX_QUBITS);
                QReg r = {s->name, (int)len, c->nc};
                PUSH(c->cregs, c->ncregs, r);
                c->meas = xrealloc(c->meas, sizeof(int) * (size_t)(c->nc + len));
                for (int k = 0; k < len; k++)
                    c->meas[c->nc + k] = -1;
                c->nc += (int)len;
            }
            break;
        }
        case CS_INPUT: {
            if (e->nlv)
                die_at(s->loc, "declarations are not allowed inside a for loop");
            long len = s->is_array ? cint(e, s->e, "input array size") : 1;
            if (len < 1 || len > 100000)
                die_at(s->loc, "input array size must be between 1 and 100000");
            if (find_input(c, s->name))
                die_at(s->loc, "input '%s' is declared twice", s->name);
            QInput in = {s->name, (int)len, c->nelems, s->is_array};
            PUSH(c->inputs, c->ninputs, in);
            c->nelems += (int)len;
            break;
        }
        case CS_CONST: {
            Affine a = cev(e, s->e);
            if (a.nt)
                die_at(s->loc, "const '%s' must not depend on circuit inputs", s->name);
            ConstDef d = {s->name, a.c, s->loc};
            PUSH(c->lconsts, c->nlconsts, d);
            break;
        }
        case CS_FOR: {
            long lo = cint(e, s->lo, "loop bound"), hi = cint(e, s->hi, "loop bound");
            long step = s->step ? cint(e, s->step, "loop step") : 1;
            if (step == 0)
                die_at(s->loc, "loop step must not be zero");
            if (e->nlv >= 16)
                die_at(s->loc, "for loops are nested too deeply");
            if ((hi - lo) / step > 1000000)
                die_at(s->loc, "for loop has too many iterations");
            e->lv[e->nlv] = s->name;
            e->nlv++;
            for (long v = lo; step > 0 ? v <= hi : v >= hi; v += step) {
                e->lval[e->nlv - 1] = v;
                cexec(e, s->body, s->nbody);
            }
            e->nlv--;
            break;
        }
        case CS_GATEDEF: {
            if (e->nlv || e->gdef)
                die_at(s->loc, "gate definitions must be at the top level of the circuit");
            for (int i = 0; i < c->ngdefs; i++)
                if (!strcmp(c->gdefs[i]->name, s->name))
                    die_at(s->loc, "gate '%s' is defined twice", s->name);
            for (int i = 0; i < s->nbody; i++)
                if (s->body[i]->k != CS_GATE)
                    die_at(s->body[i]->loc, "a gate body may only contain gate calls");
            if (e->cond_bit >= 0)
                die_at(s->loc, "gate definitions must be at the top level of the circuit");
            PUSH(c->gdefs, c->ngdefs, s);
            break;
        }
        case CS_GATE: {
            const CStmt *ud = NULL;
            for (int i = 0; i < c->ngdefs; i++)
                if (!strcmp(c->gdefs[i]->name, s->name))
                    ud = c->gdefs[i];
            if (ud) { /* user-defined gate: expand its body with the actuals bound */
                if (s->nangles != ud->npnames || s->nqargs != ud->nqnames)
                    die_at(s->loc, "gate '%s' takes %d parameter(s) and %d qubit(s)", ud->name, ud->npnames, ud->nqnames);
                if (e->gdepth >= 32)
                    die_at(s->loc, "gate definitions are nested too deeply (recursive definition?)");
                Affine *ga = xalloc(sizeof(Affine) * (size_t)(ud->npnames + 1));
                for (int i = 0; i < s->nangles; i++)
                    ga[i] = cev(e, s->angles[i]);
                int **ql = xalloc(sizeof(int *) * (size_t)(ud->nqnames + 1));
                int *qn = xalloc(sizeof(int) * (size_t)(ud->nqnames + 1)), L = 1;
                for (int i = 0; i < s->nqargs; i++) {
                    qn[i] = qarg_qubits(e, &s->qargs[i], &ql[i]);
                    if (qn[i] > 1) {
                        if (L > 1 && qn[i] != L)
                            die_at(s->loc, "register operands of '%s' have different sizes", ud->name);
                        L = qn[i];
                    }
                }
                for (int b = 0; b < L; b++) {
                    int *gq = xalloc(sizeof(int) * (size_t)(ud->nqnames + 1));
                    for (int i = 0; i < s->nqargs; i++) {
                        gq[i] = ql[i][qn[i] > 1 ? b : 0];
                        for (int j = 0; j < i; j++)
                            if (gq[j] == gq[i])
                                die_at(s->loc, "gate '%s' is applied to the same qubit twice", ud->name);
                    }
                    CEnv save = *e;
                    e->gdef = ud, e->gparams = ga, e->gqubits = gq, e->gdepth++;
                    e->nlv = 0;
                    cexec(e, ud->body, ud->nbody);
                    e->gdef = save.gdef, e->gparams = save.gparams, e->gqubits = save.gqubits, e->gdepth = save.gdepth;
                    e->nlv = save.nlv;
                }
                break;
            }
            const GateSpec *g = NULL;
            for (int i = 0; gates[i].name; i++)
                if (!strcmp(gates[i].name, s->name))
                    g = &gates[i];
            if (!g)
                die_at(s->loc, "gate '%s' is not supported (single-qubit standard gates, cx, cz, cy, swap, cp, crx, cry, crz, rxx, ryy, rzz)",
                       s->name);
            if (s->nangles != g->nparams)
                die_at(s->loc, "gate '%s' takes %d parameter%s, got %d", g->name, g->nparams, g->nparams == 1 ? "" : "s", s->nangles);
            if (s->nqargs != g->nqubits)
                die_at(s->loc, "gate '%s' acts on %d qubit%s, got %d operand%s", g->name, g->nqubits, g->nqubits == 1 ? "" : "s",
                       s->nqargs, s->nqargs == 1 ? "" : "s");
            Affine A[3];
            for (int i = 0; i < s->nangles; i++)
                A[i] = cev(e, s->angles[i]);
            int *ql[2] = {NULL, NULL}, qn[2] = {1, 1}, L = 1;
            for (int i = 0; i < s->nqargs; i++) {
                qn[i] = qarg_qubits(e, &s->qargs[i], &ql[i]);
                if (qn[i] > 1) {
                    if (L > 1 && qn[i] != L)
                        die_at(s->loc, "register operands of '%s' have different sizes", g->name);
                    L = qn[i];
                }
            }
            for (int b = 0; b < L; b++) {
                int q[2] = {0, 0};
                for (int i = 0; i < s->nqargs; i++)
                    q[i] = ql[i][qn[i] > 1 ? b : 0];
                emit_gate(e, g->name, A, q, s->loc);
            }
            break;
        }
        case CS_MEASURE: {
            int *ql, *cl;
            int nq = qarg_qubits(e, &s->mq, &ql), nc = carg_bits(e, &s->mc, &cl);
            if (nq != nc)
                die_at(s->loc, "measure: %d qubit%s but %d classical bit%s", nq, nq == 1 ? "" : "s", nc, nc == 1 ? "" : "s");
            for (int i = 0; i < nq; i++) {
                if (e->cond_bit >= 0 && cl[i] == e->cond_bit)
                    die_at(s->loc, "measure writes classical bit %d, the condition of the enclosing if: the condition would be re-read after the write (OpenQASM 3 evaluates it once); measure into another bit", cl[i]);
                push_op(e, QG_MEASURE, ql[i], 0, aff_const(0), s->loc);
                c->src[c->nsrc - 1].mbit = cl[i];
                c->meas[cl[i]] = ql[i];
                e->measured[ql[i]] = 1;
            }
            break;
        }
        case CS_RESET: {
            int *ql;
            int nq = qarg_qubits(e, &s->mq, &ql);
            for (int i = 0; i < nq; i++)
                push_op(e, QG_RESET, ql[i], 0, aff_const(0), s->loc);
            break;
        }
        case CS_IF: {
            int *cl;
            if (e->cond_bit >= 0)
                die_at(s->loc, "nested 'if' is not supported: a condition is one classical bit");
            if (e->gdef)
                die_at(s->loc, "'if' is not allowed inside a gate definition");
            if (carg_bits(e, &s->mc, &cl) != 1)
                die_at(s->loc, "the condition of 'if' must be a single classical bit (for example c[0] or c[0] == 1)");
            e->cond_bit = cl[0];
            e->cond_val = s->cval;
            cexec(e, s->body, s->nbody);
            if (s->nebody) {
                e->cond_val = !s->cval;
                cexec(e, s->ebody, s->nebody);
            }
            e->cond_bit = -1;
            c->dynamic = 1;
            break;
        }
        }
    }
}

/* -------------------------------------------------------------- peephole */

static int touches(const QOp *o, int q) { return o->q0 == q || (o->kind == QG_CX && o->q1 == q); }

/* A classical bit rewritten by a measurement changes what later conditions
 * on that bit mean; the peephole pass never moves operations, so only
 * adjacency on a qubit matters here. */
static int prev_live(const QOp *out, int from, int q)
{
    for (int i = from; i >= 0; i--)
        if (!out[i].dead && touches(&out[i], q))
            return i;
    return -1;
}

static int inverse_pair(int a, int b)
{
    if (a == b)
        return a == QG_X || a == QG_Y || a == QG_Z || a == QG_H;
    return (a == QG_S && b == QG_SDG) || (a == QG_SDG && b == QG_S) || (a == QG_T && b == QG_TDG) || (a == QG_TDG && b == QG_T) ||
           (a == QG_SX && b == QG_SXDG) || (a == QG_SXDG && b == QG_SX);
}

/* Merge adjacent rotations about the same axis, cancel adjacent inverse
 * pairs and drop identity rotations. "Adjacent" means no other operation on
 * the same qubit in between. */
static QOp *peephole(const QOp *in, int n, int nq, int *nout)
{
    QOp *out = xalloc(sizeof(QOp) * (size_t)(n + 1));
    int m = 0;
    int *last = xalloc(sizeof(int) * (size_t)(nq + 1));
    for (int q = 0; q < nq; q++)
        last[q] = -1;
    for (int i = 0; i < n; i++) {
        QOp o = in[i];
        if (o.kind == QG_ID)
            continue;
        if (o.kind == QG_P)
            o.kind = QG_RZ; /* equal up to global phase; nothing here is quantum-controlled any more */
        if (o.kind == QG_MEASURE || o.kind == QG_RESET || o.cbit >= 0) {
            /* never merged, and nothing is merged across it */
            out[m] = o;
            last[o.q0] = m;
            if (o.kind == QG_CX)
                last[o.q1] = m;
            m++;
            continue;
        }
        if (o.kind == QG_CX) {
            int lc = last[o.q0], lt = last[o.q1];
            if (lc >= 0 && lc == lt && out[lc].kind == QG_CX && out[lc].cbit < 0 && out[lc].q0 == o.q0 && out[lc].q1 == o.q1) {
                out[lc].dead = 1;
                last[o.q0] = prev_live(out, lc - 1, o.q0);
                last[o.q1] = prev_live(out, lc - 1, o.q1);
                continue;
            }
            out[m] = o;
            last[o.q0] = last[o.q1] = m++;
            continue;
        }
        int q = o.q0, l = last[q];
        if (is_rot(o.kind) && o.ang.nt == 0 && zero_mod_2pi(o.ang.c))
            continue;
        if (l >= 0 && out[l].kind != QG_CX && out[l].kind != QG_MEASURE && out[l].kind != QG_RESET && out[l].cbit < 0) {
            if (is_rot(o.kind) && out[l].kind == o.kind) {
                out[l].ang = aff_add(out[l].ang, o.ang, 1);
                if (out[l].ang.nt == 0 && zero_mod_2pi(out[l].ang.c)) {
                    out[l].dead = 1;
                    last[q] = prev_live(out, l - 1, q);
                }
                continue;
            }
            if (!is_rot(o.kind) && inverse_pair(out[l].kind, o.kind)) {
                out[l].dead = 1;
                last[q] = prev_live(out, l - 1, q);
                continue;
            }
        }
        out[m] = o;
        last[q] = m++;
    }
    int k = 0;
    for (int i = 0; i < m; i++)
        if (!out[i].dead) {
            if (is_rot(out[i].kind))
                out[i].ang.c = wrap_pi(out[i].ang.c);
            out[k++] = out[i];
        }
    *nout = k;
    return out;
}

/* ------------------------------------------------ translation validation */

static fz_qop_t *bind_ops(const QOp *ops, int n, const double *in)
{
    fz_qop_t *r = xalloc(sizeof(fz_qop_t) * (size_t)(n + 1));
    for (int i = 0; i < n; i++) {
        r[i].kind = (uint8_t)ops[i].kind;
        r[i].cval = (uint8_t)ops[i].cval;
        r[i].q0 = (uint16_t)ops[i].q0;
        r[i].q1 = (uint16_t)ops[i].q1;
        r[i].slot = -1;
        r[i].cbit = ops[i].cbit;
        r[i].mbit = ops[i].mbit;
        r[i].angle = aff_eval(&ops[i].ang, in);
    }
    return r;
}

/* Exact distribution over the classical bits of a dynamic circuit: follow
 * every measurement outcome that has non-zero probability. */
typedef struct {
    const fz_qop_t *ops;
    int nops, nq, nc;
    double *out;
    long branches;
} Branch;

static void branch_run(Branch *B, int from, double complex *psi, uint64_t creg, double weight)
{
    const size_t dim = (size_t)1 << B->nq;
    for (int k = from; k < B->nops; k++) {
        const fz_qop_t *o = &B->ops[k];
        if (o->cbit >= 0 && (int)((creg >> o->cbit) & 1) != o->cval)
            continue;
        if (o->kind == FZQ_MEASURE || o->kind == FZQ_RESET) {
            const double p1 = fzq_prob1(psi, B->nq, o->q0);
            for (int v = 0; v < 2; v++) {
                const double p = v ? p1 : 1 - p1;
                if (p < 1e-14)
                    continue;
                if (++B->branches > 2000000)
                    die("circuit has too many measurement branches to enumerate exactly");
                double complex *cp = xalloc(sizeof *cp * dim);
                memcpy(cp, psi, sizeof *cp * dim);
                fzq_collapse(cp, B->nq, o->q0, v, p);
                uint64_t cr = creg;
                if (o->kind == FZQ_MEASURE)
                    cr = (cr & ~(1ull << o->mbit)) | ((uint64_t)v << o->mbit);
                else if (v) {
                    double complex x[4];
                    fzq_matrix(FZQ_X, 0, x);
                    fzq_apply1(cp, B->nq, o->q0, x);
                }
                branch_run(B, k + 1, cp, cr, weight * p);
                free(cp);
            }
            return;
        }
        if (o->kind == FZQ_CX)
            fzq_applycx(psi, B->nq, o->q0, o->q1);
        else {
            double complex g[4];
            fzq_matrix(o->kind, o->angle, g);
            fzq_apply1(psi, B->nq, o->q0, g);
        }
    }
    B->out[creg] += weight;
}

/* Distribution over the 2^nc classical outcomes (bit b of the index is
 * classical bit b). Works for static and dynamic circuits. */
void circuit_outcomes(const Circuit *c, const double *in, int use_source, double *out)
{
    const size_t dim = (size_t)1 << c->nq, odim = (size_t)1 << c->nc;
    for (size_t i = 0; i < odim; i++)
        out[i] = 0;
    if (!c->dynamic) {
        double *pr = xalloc(sizeof(double) * dim);
        circuit_probs(c, in, use_source, pr);
        for (size_t i = 0; i < dim; i++) {
            size_t o = 0;
            for (int b = 0; b < c->nc; b++)
                if (c->meas[b] >= 0 && ((i >> c->meas[b]) & 1))
                    o |= (size_t)1 << b;
            out[o] += pr[i];
        }
        return;
    }
    double complex *psi = xalloc(sizeof *psi * dim);
    psi[0] = 1;
    Branch B = {use_source ? bind_ops(c->src, c->nsrc, in) : bind_ops(c->ops, c->nops, in), use_source ? c->nsrc : c->nops, c->nq, c->nc, out, 0};
    branch_run(&B, 0, psi, 0, 1.0);
}

/* Outcome probabilities of a static circuit over all 2^n bit patterns (index bit q = qubit q). */
void circuit_probs(const Circuit *c, const double *in, int use_source, double *out)
{
    size_t dim = (size_t)1 << c->nq;
    double complex *psi = xalloc(sizeof(double complex) * dim);
    /* the unrolled source of a static circuit still lists its measurements; skip them */
    int n = 0;
    const QOp *src = use_source ? c->src : c->ops;
    const int nsrc = use_source ? c->nsrc : c->nops;
    QOp *g = xalloc(sizeof(QOp) * (size_t)(nsrc + 1));
    for (int i = 0; i < nsrc; i++)
        if (src[i].kind != QG_MEASURE)
            g[n++] = src[i];
    fzq_run(psi, c->nq, bind_ops(g, n, in), n, NULL);
    for (size_t i = 0; i < dim; i++)
        out[i] = creal(psi[i]) * creal(psi[i]) + cimag(psi[i]) * cimag(psi[i]);
}

/* Compare the unrolled source with the final operation list for random
 * input values. Static circuits: equal states up to a global phase.
 * Dynamic circuits: equal distributions over the classical outcomes. Runs
 * for circuits small enough to check instantly. */
static void verify_ops(Circuit *c)
{
    double *in = xalloc(sizeof(double) * (size_t)(c->nelems + 1));
    uint64_t rng = 0x243F6A8885A308D3ull;
    if (c->dynamic) {
        if (c->nq > 10 || c->nc > 12 || c->n_meas + c->n_reset > 14)
            return;
        const size_t od = (size_t)1 << c->nc;
        double *a = xalloc(sizeof(double) * od), *b = xalloc(sizeof(double) * od);
        for (int trial = 0; trial < 3; trial++) {
            for (int i = 0; i < c->nelems; i++) {
                rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                in[i] = ((double)(rng >> 11) * (1.0 / 9007199254740992.0) - 0.5) * 2 * PI;
            }
            circuit_outcomes(c, in, 1, a);
            circuit_outcomes(c, in, 0, b);
            for (size_t i = 0; i < od; i++)
                if (fabs(a[i] - b[i]) > 1e-9)
                    die_at(c->loc, "internal: circuit '%s' changed meaning during optimisation (outcome %zu: %.12g vs %.12g). Please report this.",
                           c->name, i, a[i], b[i]);
        }
        c->verified = 2;
        return;
    }
    if (c->nq > 14)
        return;
    size_t dim = (size_t)1 << c->nq;
    double complex *a = xalloc(sizeof(double complex) * dim), *b = xalloc(sizeof(double complex) * dim);
    QOp *g = xalloc(sizeof(QOp) * (size_t)(c->nsrc + 1));
    int ng = 0;
    for (int i = 0; i < c->nsrc; i++)
        if (c->src[i].kind != QG_MEASURE)
            g[ng++] = c->src[i];
    for (int trial = 0; trial < 4; trial++) {
        for (int i = 0; i < c->nelems; i++) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            in[i] = ((double)(rng >> 11) * (1.0 / 9007199254740992.0) - 0.5) * 2 * PI * (trial == 3 ? 3.0 : 1.0);
        }
        fzq_run(a, c->nq, bind_ops(g, ng, in), ng, NULL);
        fzq_run(b, c->nq, bind_ops(c->ops, c->nops, in), c->nops, NULL);
        size_t best = 0;
        for (size_t i = 1; i < dim; i++)
            if (cabs(a[i]) > cabs(a[best]))
                best = i;
        double complex phase = b[best] / a[best];
        double err = 0;
        for (size_t i = 0; i < dim; i++) {
            double d = cabs(b[i] - phase * a[i]);
            if (d > err)
                err = d;
        }
        if (!(err < 1e-9) || fabs(cabs(phase) - 1) > 1e-9)
            die_at(c->loc, "internal: circuit '%s' changed meaning during optimisation (error %.3g). Please report this.", c->name, err);
    }
    c->verified = 1;
}

/* ------------------------------------------------------------------ main */

void circuit_build(Model *m, Circuit *c)
{
    CEnv env = {0};
    env.m = m;
    env.c = c;
    env.measured = xalloc(MAX_QUBITS + 1);
    env.cond_bit = -1;
    cexec(&env, c->body, c->nbody);
    if (c->nq < 1)
        die_at(c->loc, "circuit '%s' declares no qubits", c->name);
    for (int b = 0; b < c->nc; b++)
        if (c->meas[b] < 0)
            warn_at(c->loc, "circuit '%s': classical bit %d is never measured and will always read 0", c->name, b);
    if (c->dynamic && c->nc > 64 * 64)
        die_at(c->loc, "circuit '%s': a dynamic circuit is limited to 4096 classical bits", c->name);

    /* A static circuit keeps its measurements as the map `meas`, applied
     * after the last gate; only a dynamic circuit has them in the list. */
    QOp *pre = xalloc(sizeof(QOp) * (size_t)(c->nsrc + 1));
    int npre = 0;
    for (int i = 0; i < c->nsrc; i++) {
        if (c->src[i].kind == QG_MEASURE) {
            c->n_meas++;
            if (!c->dynamic)
                continue;
        }
        if (c->src[i].kind == QG_RESET)
            c->n_reset++;
        if (c->src[i].cbit >= 0)
            c->n_cond++;
        pre[npre++] = c->src[i];
    }
    if (m->no_opt) {
        c->ops = pre;
        c->nops = npre;
    } else {
        c->ops = peephole(pre, npre, c->nq, &c->nops);
        verify_ops(c);
    }

    /* parameter slots and statistics */
    int *lev = xalloc(sizeof(int) * (size_t)c->nq);
    for (int i = 0; i < c->nops; i++) {
        QOp *o = &c->ops[i];
        o->slot = -1;
        if (o->ang.nt) {
            for (int s = 0; s < c->nslots; s++)
                if (aff_equal(&c->slots[s], &o->ang))
                    o->slot = s;
            if (o->slot < 0) {
                o->slot = c->nslots;
                PUSH(c->slots, c->nslots, o->ang);
            }
        }
        int two = o->kind == QG_CX;
        int l = lev[o->q0];
        if (two && lev[o->q1] > l)
            l = lev[o->q1];
        l++;
        lev[o->q0] = l;
        if (two)
            lev[o->q1] = l;
        if (l > c->depth)
            c->depth = l;
        if (two)
            c->n_2q++;
        else if (o->kind != QG_MEASURE && o->kind != QG_RESET)
            c->n_1q++;
    }
    if (c->nops > 0x7fffffff / 2 || c->nslots > 65535)
        die_at(c->loc, "circuit '%s' is too large", c->name);
}
