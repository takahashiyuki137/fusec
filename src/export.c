#include <string.h>
#include <stdlib.h>
/* fusec - circuit export: hand a frozen circuit to other tool chains.
 *
 * The exported text describes the logical circuit only, in the notation of
 * the receiving tool: OpenQASM 3 (read by Qiskit and others) or a CUDA-Q
 * Python kernel. Everything the receiving side must do to run it on a
 * particular machine is its own business and is not prepared here.
 */
#include "model.h"

static const char *flat_input(const Circuit *c, int elem)
{
    for (int k = 0; k < c->ninputs; k++)
        if (elem >= c->inputs[k].base && elem < c->inputs[k].base + c->inputs[k].len)
            return c->inputs[k].is_array ? xfmt("%s_%d", c->inputs[k].name, elem - c->inputs[k].base) : c->inputs[k].name;
    return xfmt("in%d", elem);
}

void export_qasm3(FILE *f, Model *m, Circuit *c)
{
    int uses_sxdg = 0;
    for (int i = 0; i < c->nops; i++)
        uses_sxdg |= c->ops[i].kind == QG_SXDG;
    fprintf(f, "OPENQASM 3.0;\ninclude \"stdgates.inc\";\n// circuit '%s' of model '%s', exported by fusec %s (logical circuit; inputs are the circuit parameters)\n",
            c->name, m->name, FUSEC_VERSION);
    if (uses_sxdg)
        fputs("gate sxdg a { s a; h a; s a; }\n", f);
    for (int e = 0; e < c->nelems; e++)
        fprintf(f, "input float[64] %s;\n", flat_input(c, e));
    fprintf(f, "qubit[%d] q;\n", c->nq);
    if (c->nc)
        fprintf(f, "bit[%d] c;\n", c->nc);
    for (int i = 0; i < c->nops; i++) {
        const QOp *o = &c->ops[i];
        if (o->cbit >= 0)
            fprintf(f, o->cval ? "if (c[%d]) { " : "if (!c[%d]) { ", o->cbit);
        switch (o->kind) {
        case QG_CX:
            fprintf(f, "cx q[%d], q[%d];", o->q0, o->q1);
            break;
        case QG_MEASURE:
            fprintf(f, "c[%d] = measure q[%d];", o->mbit, o->q0);
            break;
        case QG_RESET:
            fprintf(f, "reset q[%d];", o->q0);
            break;
        default:
            if (qg_is_rot(o->kind))
                fprintf(f, "%s(%s) q[%d];", qg_name(o->kind), affine_qasm(c, &o->ang), o->q0);
            else
                fprintf(f, "%s q[%d];", qg_name(o->kind), o->q0);
        }
        fputs(o->cbit >= 0 ? " }\n" : "\n", f);
    }
    if (!c->dynamic)
        for (int b = 0; b < c->nc; b++)
            if (c->meas[b] >= 0)
                fprintf(f, "c[%d] = measure q[%d];\n", b, c->meas[b]);
}

/* angle as a Python expression over the flat parameter list p */
static char *py_affine(const Affine *a)
{
    char *s = xstrdup("");
    for (int i = 0; i < a->nt; i++) {
        const char *sign = a->a[i] < 0 ? "-" : (i ? "+" : "");
        double mag = fabs(a->a[i]);
        if (mag == 1.0)
            s = xfmt("%s%sp[%d]", s, sign, a->elem[i]);
        else
            s = xfmt("%s%s%.17g*p[%d]", s, sign, mag, a->elem[i]);
    }
    if (a->nt == 0)
        return xfmt("%.17g", a->c);
    if (a->c != 0.0)
        s = xfmt("%s%s%.17g", s, a->c < 0 ? "-" : "+", fabs(a->c));
    return s;
}

/* Names the kernel cannot have: Python keywords and the names its body uses. */
static const char *const cudaq_reserved[] = {
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
    "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
    "not", "or", "pass", "raise", "return", "try", "while", "with", "yield", "match", "case", "type", "_",
    "cudaq", "q", "p", "list", "bool", "float", "int", "range", "len", "print", "x", "y", "z", "h", "s", "t",
    "sdg", "tdg", "rx", "ry", "rz", "r1", "u3", "swap", "cx", "cy", "cz", "ch", "mz", "mx", "my", "reset", "sx",
    "sxdg", "adj", "ctrl", NULL};

void export_cudaq(FILE *f, Model *m, Circuit *c)
{
    for (int i = 0; cudaq_reserved[i]; i++)
        if (!strcmp(c->name, cudaq_reserved[i])) {
            fprintf(stderr, "fusec: error: circuit name %s cannot be a CUDA-Q kernel name (Python keyword or a name the kernel body uses); rename the circuit\n", c->name);
            exit(1);
        }
    if (!strncmp(c->name, "c", 1) && c->name[1] && strspn(c->name + 1, "0123456789") == strlen(c->name + 1)) {
        fprintf(stderr, "fusec: error: circuit name %s cannot be a CUDA-Q kernel name (the kernel body uses it); rename the circuit\n", c->name);
        exit(1);
    }
    fprintf(f, "# circuit '%s' of model '%s', exported by fusec %s as a CUDA-Q kernel.\n", c->name, m->name, FUSEC_VERSION);
    fputs("# Logical circuit only. One call is one shot; the kernel returns the classical bits [c0, c1, ...].\n", f);
    if (c->nelems) {
        fputs("# p is the flat list of circuit parameters:\n", f);
        for (int e = 0; e < c->nelems; e++)
            fprintf(f, "#   p[%d] = %s\n", e, flat_input(c, e));
    }
    fputs("# sx / sxdg are written as rx(+-pi/2), which is the same gate up to a global phase.\n", f);
    fprintf(f, "import cudaq\n\n\n@cudaq.kernel\ndef %s(%s) -> list[bool]:\n    q = cudaq.qvector(%d)\n", c->name,
            c->nelems ? "p: list[float]" : "", c->nq);
    for (int b = 0; b < c->nc; b++)
        fprintf(f, "    c%d = False\n", b);
    for (int i = 0; i < c->nops; i++) {
        const QOp *o = &c->ops[i];
        const char *ind = "    ";
        if (o->cbit >= 0) {
            fprintf(f, "    if %sc%d:\n", o->cval ? "" : "not ", o->cbit);
            ind = "        ";
        }
        char *q0 = xfmt("q[%d]", o->q0);
        switch (o->kind) {
        case QG_ID: fprintf(f, "%spass\n", ind); break;
        case QG_X: case QG_Y: case QG_Z: case QG_H: case QG_S: case QG_T:
            fprintf(f, "%s%s(%s)\n", ind, qg_name(o->kind), q0);
            break;
        case QG_SDG: fprintf(f, "%ss.adj(%s)\n", ind, q0); break;
        case QG_TDG: fprintf(f, "%st.adj(%s)\n", ind, q0); break;
        case QG_SX: fprintf(f, "%srx(1.5707963267948966, %s)\n", ind, q0); break;
        case QG_SXDG: fprintf(f, "%srx(-1.5707963267948966, %s)\n", ind, q0); break;
        case QG_RX: case QG_RY: case QG_RZ:
            fprintf(f, "%s%s(%s, %s)\n", ind, qg_name(o->kind), py_affine(&o->ang), q0);
            break;
        case QG_P: fprintf(f, "%sr1(%s, %s)\n", ind, py_affine(&o->ang), q0); break;
        case QG_CX: fprintf(f, "%sx.ctrl(q[%d], q[%d])\n", ind, o->q0, o->q1); break;
        case QG_MEASURE: fprintf(f, "%sc%d = bool(mz(%s))\n", ind, o->mbit, q0); break;
        case QG_RESET: fprintf(f, "%sreset(%s)\n", ind, q0); break;
        }
    }
    if (!c->dynamic)
        for (int b = 0; b < c->nc; b++)
            if (c->meas[b] >= 0)
                fprintf(f, "    c%d = bool(mz(q[%d]))\n", b, c->meas[b]);
    fputs("    return [", f);
    for (int b = 0; b < c->nc; b++)
        fprintf(f, "%sc%d", b ? ", " : "", b);
    fprintf(f, "]\n\n\n# shots = cudaq.run(%s, %sshots_count=1000)   # one list [c0, c1, ...] per shot\n", c->name, c->nelems ? "params, " : "");
}
