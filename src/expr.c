/* fusec - expressions: parsing, constant folding, symbolic differentiation,
 * evaluation and C emission. Shared by the equation, circuit and loop
 * front ends. */
#include "model.h"

static Expr *mk(ExKind k, Loc loc)
{
    Expr *e = xalloc(sizeof *e);
    e->k = k;
    e->loc = loc;
    e->len = 1;
    return e;
}

Expr *ex_num(double v)
{
    Loc none = {0};
    Expr *e = mk(EX_NUM, none);
    e->num = v;
    return e;
}

Expr *ex_var(const char *name, Loc loc)
{
    Expr *e = mk(EX_VAR, loc);
    e->name = name;
    return e;
}

Expr *ex_load(const char *buf, const char *var)
{
    Loc none = {0};
    Expr *e = mk(EX_LOAD, none);
    e->name = buf;
    e->ixk = IX_VAR;
    e->ixvar = var;
    return e;
}

Expr *ex_load_c(const char *buf, int c)
{
    Expr *e = ex_load(buf, NULL);
    e->ixk = IX_CONST;
    e->ixc = c;
    return e;
}

Expr *ex_load_tab(const char *buf, const char *tab, const char *var)
{
    Expr *e = ex_load(buf, var);
    e->ixk = IX_TAB;
    e->ixtab = tab;
    return e;
}

Expr *ex_load_e(const char *buf, Expr *idx)
{
    Expr *e = ex_load(buf, NULL);
    e->ixk = IX_EXPR;
    e->ixe = idx;
    return e;
}

Expr *ex_sym(SymKind sym, const char *name)
{
    Loc none = {0};
    Expr *e = mk(EX_SYM, none);
    e->sym = sym;
    e->name = name;
    return e;
}

Expr *ex_rand(int tag, const char *var, int normal, int tick)
{
    Loc none = {0};
    Expr *e = mk(EX_RAND, none);
    e->rtag = tag;
    e->ixvar = var;
    e->rnormal = normal;
    e->rtick = tick;
    return e;
}

Expr *ex_un(Op op, Expr *a, Loc loc)
{
    Expr *e = mk(EX_UN, loc);
    e->op = op;
    e->a = a;
    return e;
}

Expr *ex_bin(Op op, Expr *a, Expr *b, Loc loc)
{
    Expr *e = mk(EX_BIN, loc);
    e->op = op;
    e->a = a;
    e->b = b;
    return e;
}

Expr *ex_call(const char *name, Expr **args, int n, Loc loc)
{
    Expr *e = mk(EX_CALL, loc);
    e->name = name;
    e->args = args;
    e->nargs = n;
    return e;
}

Expr *ex_call1(const char *name, Expr *a)
{
    Loc none = {0};
    Expr **args = xalloc(sizeof *args);
    args[0] = a;
    return ex_call(name, args, 1, none);
}

Expr *ex_call2(const char *name, Expr *a, Expr *b)
{
    Loc none = {0};
    Expr **args = xalloc(sizeof *args * 2);
    args[0] = a, args[1] = b;
    return ex_call(name, args, 2, none);
}

Expr *ex_call3(const char *name, Expr *a, Expr *b, Expr *c)
{
    Loc none = {0};
    Expr **args = xalloc(sizeof *args * 3);
    args[0] = a, args[1] = b, args[2] = c;
    return ex_call(name, args, 3, none);
}

Expr *ex_clone(const Expr *e)
{
    if (!e)
        return NULL;
    Expr *c = xalloc(sizeof *c);
    *c = *e;
    c->a = ex_clone(e->a);
    c->b = ex_clone(e->b);
    if (e->nargs) {
        c->args = xalloc(sizeof *c->args * (size_t)e->nargs);
        for (int i = 0; i < e->nargs; i++)
            c->args[i] = ex_clone(e->args[i]);
    }
    return c;
}

/* ------------------------------------------------------------- functions */

typedef struct {
    const char *name;
    int amin, amax;
    int cost; /* abstract operation units used by the latency model */
} Fn;

static const Fn fns[] = {
    {"exp", 1, 1, 20},   {"log", 1, 1, 20},     {"log10", 1, 1, 20}, {"log1p", 1, 1, 20}, {"expm1", 1, 1, 20},
    {"sqrt", 1, 1, 4},   {"sin", 1, 1, 20},     {"cos", 1, 1, 20},   {"tan", 1, 1, 25},   {"asin", 1, 1, 25},
    {"acos", 1, 1, 25},  {"atan", 1, 1, 25},    {"sinh", 1, 1, 25},  {"cosh", 1, 1, 25},  {"tanh", 1, 1, 25},
    {"abs", 1, 1, 1},    {"floor", 1, 1, 2},    {"ceil", 1, 1, 2},   {"sign", 1, 1, 2},   {"int", 1, 1, 2},
    {"clip", 3, 3, 3},   {"min", 2, 2, 2},      {"max", 2, 2, 2},    {"sigmoid", 1, 1, 25},
    {"exprel", 1, 1, 25}, {"ifelse", 3, 3, 2},  {"atan2", 2, 2, 30}, {"pow", 2, 2, 40},   {"mod", 2, 2, 6},
    /* compiler-generated only ('%' cannot appear in a source identifier):
     *   %since_ge(L, n)  1 if (k - L) >= n, computed in integers; L is an integer load
     *   %elapsed(L)      k - L as a number */
    {"%since_ge", 2, 2, 2}, {"%elapsed", 1, 1, 1},
    {NULL, 0, 0, 0},
};

/* Functions that have a bit-reproducible implementation in runtime/fz_math.h. */
int ex_fn_portable(const char *name)
{
    static const char *const ok[] = {"exp", "log", "log10", "sqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh", "abs", "floor",
                                     "ceil", "sign", "int", "clip", "min", "max", "sigmoid", "ifelse", "pow", "mod", "expm1",
                                     "%since_ge", "%elapsed", NULL};
    name = ex_fn_canon(name);
    for (int i = 0; ok[i]; i++)
        if (!strcmp(ok[i], name))
            return 1;
    return 0;
}

const char *ex_fn_canon(const char *name)
{
    if (!strcmp(name, "arcsin")) return "asin";
    if (!strcmp(name, "arccos")) return "acos";
    if (!strcmp(name, "arctan")) return "atan";
    if (!strcmp(name, "ln")) return "log";
    return name;
}

static const Fn *fn_find(const char *name)
{
    name = ex_fn_canon(name);
    for (int i = 0; fns[i].name; i++)
        if (!strcmp(fns[i].name, name))
            return &fns[i];
    return NULL;
}

int ex_is_fn(const char *name, int nargs)
{
    const Fn *f = fn_find(name);
    return f && nargs >= f->amin && nargs <= f->amax;
}

int ex_fn_arity_ok(const char *name, int nargs, Loc loc)
{
    const Fn *f = fn_find(name);
    if (!f)
        die_at(loc, "unknown function '%s'", name);
    if (nargs < f->amin || nargs > f->amax)
        die_at(loc, "function '%s' takes %d argument%s, got %d", name, f->amin, f->amin == 1 ? "" : "s", nargs);
    return 1;
}

static double fz_mod(double a, double b) { return a - b * floor(a / b); }

double ex_apply_fn(const char *name, const double *a, int n)
{
    name = ex_fn_canon(name);
    (void)n;
    if (!strcmp(name, "exp")) return exp(a[0]);
    if (!strcmp(name, "log")) return log(a[0]);
    if (!strcmp(name, "log10")) return log10(a[0]);
    if (!strcmp(name, "log1p")) return log1p(a[0]);
    if (!strcmp(name, "expm1")) return expm1(a[0]);
    if (!strcmp(name, "sqrt")) return sqrt(a[0]);
    if (!strcmp(name, "sin")) return sin(a[0]);
    if (!strcmp(name, "cos")) return cos(a[0]);
    if (!strcmp(name, "tan")) return tan(a[0]);
    if (!strcmp(name, "asin")) return asin(a[0]);
    if (!strcmp(name, "acos")) return acos(a[0]);
    if (!strcmp(name, "atan")) return atan(a[0]);
    if (!strcmp(name, "sinh")) return sinh(a[0]);
    if (!strcmp(name, "cosh")) return cosh(a[0]);
    if (!strcmp(name, "tanh")) return tanh(a[0]);
    if (!strcmp(name, "abs")) return fabs(a[0]);
    if (!strcmp(name, "floor")) return floor(a[0]);
    if (!strcmp(name, "ceil")) return ceil(a[0]);
    if (!strcmp(name, "sign")) return (a[0] > 0) - (a[0] < 0);
    if (!strcmp(name, "int")) return trunc(a[0]);
    if (!strcmp(name, "clip")) return a[0] < a[1] ? a[1] : (a[0] > a[2] ? a[2] : a[0]);
    if (!strcmp(name, "min")) return fmin(a[0], a[1]);
    if (!strcmp(name, "max")) return fmax(a[0], a[1]);
    if (!strcmp(name, "sigmoid")) return 1.0 / (1.0 + exp(-a[0]));
    if (!strcmp(name, "exprel")) return fabs(a[0]) < 1e-16 ? 1.0 : expm1(a[0]) / a[0];
    if (!strcmp(name, "ifelse")) return a[0] != 0.0 ? a[1] : a[2];
    if (!strcmp(name, "atan2")) return atan2(a[0], a[1]);
    if (!strcmp(name, "pow")) return pow(a[0], a[1]);
    if (!strcmp(name, "mod")) return fz_mod(a[0], a[1]);
    return NAN;
}

double ex_apply_bin(Op op, double a, double b)
{
    switch (op) {
    case OP_ADD: return a + b;
    case OP_SUB: return a - b;
    case OP_MUL: return a * b;
    case OP_DIV: return a / b;
    case OP_MOD: return fz_mod(a, b);
    case OP_POW: return pow(a, b);
    case OP_LT: return a < b;
    case OP_LE: return a <= b;
    case OP_GT: return a > b;
    case OP_GE: return a >= b;
    case OP_EQ: return a == b;
    case OP_NE: return a != b;
    case OP_AND: return (a != 0.0) && (b != 0.0);
    case OP_OR: return (a != 0.0) || (b != 0.0);
    default: return NAN;
    }
}

int builtin_const(const char *name, double *v)
{
    static const struct {
        const char *n;
        double v;
    } tab[] = {
        {"pi", 3.14159265358979323846}, {"inf", INFINITY}, {"True", 1}, {"true", 1}, {"False", 0}, {"false", 0},
        {"second", 1},  {"ms", 1e-3},   {"us", 1e-6},   {"ns", 1e-9},
        {"Hz", 1},      {"kHz", 1e3},   {"MHz", 1e6},
        {"volt", 1},    {"mV", 1e-3},   {"uV", 1e-6},
        {"amp", 1},     {"mA", 1e-3},   {"uA", 1e-6},   {"nA", 1e-9},  {"pA", 1e-12},
        {"siemens", 1}, {"mS", 1e-3},   {"uS", 1e-6},   {"nS", 1e-9},  {"pS", 1e-12},
        {"farad", 1},   {"uF", 1e-6},   {"nF", 1e-9},   {"pF", 1e-12},
        {"ohm", 1},     {"kohm", 1e3},  {"Mohm", 1e6},
        {"meter", 1},   {"metre", 1},   {"cm", 1e-2},   {"mm", 1e-3},  {"um", 1e-6},
        {NULL, 0},
    };
    for (int i = 0; tab[i].n; i++)
        if (!strcmp(tab[i].n, name)) {
            *v = tab[i].v;
            return 1;
        }
    return 0;
}

/* --------------------------------------------------------------- parsing */

static Expr *p_or(PS *p);

static Expr *p_primary(PS *p)
{
    Tok *t = ps_peek(p);
    if (t->k == T_NUM) {
        p->pos++;
        Expr *e = ex_num(t->num);
        e->loc = t->loc;
        return e;
    }
    if (t->k == T_ID) {
        p->pos++;
        const char *name = t->s;
        /* member access: G1.v (no whitespace handling needed, tokens only) */
        if (p->v[p->pos].k == T_P && !strcmp(p->v[p->pos].s, ".") && p->v[p->pos + 1].k == T_ID) {
            name = xfmt("%s.%s", name, p->v[p->pos + 1].s);
            p->pos += 2;
        }
        return ex_var(name, t->loc);
    }
    if (ps_eat_p(p, "(")) {
        p->depth++;
        Expr *e = p_or(p);
        ps_need_p(p, ")");
        p->depth--;
        return e;
    }
    die_at(t->loc, "expected an expression but found %s", tok_desc(t));
}

Expr *parse_postfix(PS *p)
{
    Expr *e = p_primary(p);
    for (;;) {
        Tok *t = ps_peek(p);
        if (t->k == T_P && !strcmp(t->s, "(") && e->k == EX_VAR) {
            p->pos++;
            p->depth++;
            Expr **args = NULL;
            int n = 0;
            if (!ps_is_p(p, ")")) {
                do {
                    Expr *a = p_or(p);
                    PUSH(args, n, a);
                } while (ps_eat_p(p, ","));
            }
            ps_need_p(p, ")");
            p->depth--;
            e = ex_call(e->name, args, n, e->loc);
        } else if (t->k == T_P && !strcmp(t->s, "[")) {
            if (e->k != EX_VAR)
                die_at(t->loc, "only a variable can be indexed");
            p->pos++;
            p->depth++;
            Expr *ix = p_or(p);
            ps_need_p(p, "]");
            p->depth--;
            Expr *n = mk(EX_INDEX, e->loc);
            n->a = e;
            n->b = ix;
            n->name = e->name;
            e = n;
        } else
            break;
    }
    return e;
}

static Expr *p_unary(PS *p);

static Expr *p_power(PS *p)
{
    Expr *base = parse_postfix(p);
    Tok *t = ps_peek(p);
    if (t->k == T_P && (!strcmp(t->s, "**") || !strcmp(t->s, "^"))) {
        p->pos++;
        Expr *ex = p_unary(p); /* right associative, binds tighter than unary minus on its left */
        return ex_bin(OP_POW, base, ex, t->loc);
    }
    return base;
}

static Expr *p_unary(PS *p)
{
    Tok *t = ps_peek(p);
    if (t->k == T_P && !strcmp(t->s, "-")) {
        p->pos++;
        return ex_un(OP_NEG, p_unary(p), t->loc);
    }
    if (t->k == T_P && !strcmp(t->s, "+")) {
        p->pos++;
        return p_unary(p);
    }
    return p_power(p);
}

static Expr *p_mul(PS *p)
{
    Expr *e = p_unary(p);
    for (;;) {
        Tok *t = ps_peek(p);
        Op op;
        if (t->k != T_P)
            break;
        if (!strcmp(t->s, "*")) op = OP_MUL;
        else if (!strcmp(t->s, "/")) op = OP_DIV;
        else if (!strcmp(t->s, "%")) op = OP_MOD;
        else break;
        p->pos++;
        e = ex_bin(op, e, p_unary(p), t->loc);
    }
    return e;
}

static Expr *p_add(PS *p)
{
    Expr *e = p_mul(p);
    for (;;) {
        Tok *t = ps_peek(p);
        Op op;
        if (t->k != T_P)
            break;
        if (!strcmp(t->s, "+")) op = OP_ADD;
        else if (!strcmp(t->s, "-")) op = OP_SUB;
        else break;
        p->pos++;
        e = ex_bin(op, e, p_mul(p), t->loc);
    }
    return e;
}

static Expr *p_cmp(PS *p)
{
    Expr *e = p_add(p);
    for (;;) {
        Tok *t = ps_peek(p);
        Op op;
        if (t->k != T_P)
            break;
        if (!strcmp(t->s, "<")) op = OP_LT;
        else if (!strcmp(t->s, "<=")) op = OP_LE;
        else if (!strcmp(t->s, ">")) op = OP_GT;
        else if (!strcmp(t->s, ">=")) op = OP_GE;
        else if (!strcmp(t->s, "==")) op = OP_EQ;
        else if (!strcmp(t->s, "!=")) op = OP_NE;
        else break;
        p->pos++;
        e = ex_bin(op, e, p_add(p), t->loc);
    }
    return e;
}

static Expr *p_not(PS *p)
{
    Tok *t = ps_peek(p);
    if ((t->k == T_ID && !strcmp(t->s, "not")) || (t->k == T_P && !strcmp(t->s, "!"))) {
        p->pos++;
        return ex_un(OP_NOT, p_not(p), t->loc);
    }
    return p_cmp(p);
}

static Expr *p_and(PS *p)
{
    Expr *e = p_not(p);
    for (;;) {
        Tok *t = ps_peek(p);
        if ((t->k == T_ID && !strcmp(t->s, "and")) || (t->k == T_P && !strcmp(t->s, "&&"))) {
            p->pos++;
            e = ex_bin(OP_AND, e, p_not(p), t->loc);
        } else
            break;
    }
    return e;
}

static Expr *p_or(PS *p)
{
    Expr *e = p_and(p);
    for (;;) {
        Tok *t = ps_peek(p);
        if ((t->k == T_ID && !strcmp(t->s, "or")) || (t->k == T_P && !strcmp(t->s, "||"))) {
            p->pos++;
            e = ex_bin(OP_OR, e, p_and(p), t->loc);
        } else
            break;
    }
    return e;
}

Expr *parse_expr(PS *p) { return p_or(p); }

/* ------------------------------------------------------------ evaluation */

int ex_eval_with(const Expr *e, VarFn fn, void *ctx, double *out)
{
    double a, b;
    switch (e->k) {
    case EX_NUM:
        *out = e->num;
        return 1;
    case EX_VAR:
    case EX_INDEX:
        if (fn && fn(ctx, e, out))
            return 1;
        if (e->k == EX_VAR && builtin_const(e->name, out))
            return 1;
        return 0;
    case EX_LOAD:
    case EX_SYM:
    case EX_RAND:
        return 0;
    case EX_UN:
        if (!ex_eval_with(e->a, fn, ctx, &a))
            return 0;
        *out = e->op == OP_NEG ? -a : (double)(a == 0.0);
        return 1;
    case EX_BIN:
        if (!ex_eval_with(e->a, fn, ctx, &a) || !ex_eval_with(e->b, fn, ctx, &b))
            return 0;
        *out = ex_apply_bin(e->op, a, b);
        return 1;
    case EX_CALL: {
        double args[4];
        if (e->reduce || e->nargs > 4 || !ex_is_fn(e->name, e->nargs))
            return 0;
        for (int i = 0; i < e->nargs; i++)
            if (!ex_eval_with(e->args[i], fn, ctx, &args[i]))
                return 0;
        *out = ex_apply_fn(e->name, args, e->nargs);
        return 1;
    }
    }
    return 0;
}

/* Constants only: a resolved tree where every leaf is a number. Builtin
 * names are not consulted, because a resolved tree no longer contains any. */
int ex_eval(const Expr *e, double *out)
{
    if (e->k == EX_VAR || e->k == EX_INDEX || e->k == EX_LOAD || e->k == EX_SYM || e->k == EX_RAND)
        return 0;
    if (e->k == EX_NUM) {
        *out = e->num;
        return 1;
    }
    if (e->k == EX_UN) {
        double a;
        if (!ex_eval(e->a, &a))
            return 0;
        *out = e->op == OP_NEG ? -a : (double)(a == 0.0);
        return 1;
    }
    if (e->k == EX_BIN) {
        double a, b;
        if (!ex_eval(e->a, &a) || !ex_eval(e->b, &b))
            return 0;
        *out = ex_apply_bin(e->op, a, b);
        return 1;
    }
    double args[4];
    if (e->reduce || e->nargs > 4 || !ex_is_fn(e->name, e->nargs))
        return 0;
    for (int i = 0; i < e->nargs; i++)
        if (!ex_eval(e->args[i], &args[i]))
            return 0;
    *out = ex_apply_fn(e->name, args, e->nargs);
    return 1;
}

/* ------------------------------------------------------- simplification */

static int is_num(const Expr *e, double v) { return e->k == EX_NUM && e->num == v; }

Expr *ex_simplify(Expr *e)
{
    if (!e)
        return NULL;
    switch (e->k) {
    case EX_NUM:
    case EX_VAR:
    case EX_LOAD:
    case EX_SYM:
    case EX_RAND:
        return e;
    case EX_INDEX:
        e->b = ex_simplify(e->b);
        return e;
    case EX_UN:
        e->a = ex_simplify(e->a);
        if (e->a->k == EX_NUM) {
            Expr *r = ex_num(e->op == OP_NEG ? -e->a->num : (double)(e->a->num == 0.0));
            r->len = e->len;
            return r;
        }
        if (e->op == OP_NEG && e->a->k == EX_UN && e->a->op == OP_NEG)
            return e->a->a;
        return e;
    case EX_BIN: {
        e->a = ex_simplify(e->a);
        e->b = ex_simplify(e->b);
        Expr *a = e->a, *b = e->b;
        if (a->k == EX_NUM && b->k == EX_NUM) {
            Expr *r = ex_num(ex_apply_bin(e->op, a->num, b->num));
            r->len = e->len;
            return r;
        }
        switch (e->op) {
        case OP_ADD:
            if (is_num(a, 0)) return b;
            if (is_num(b, 0)) return a;
            break;
        case OP_SUB:
            if (is_num(b, 0)) return a;
            if (is_num(a, 0)) return ex_simplify(ex_un(OP_NEG, b, e->loc));
            break;
        case OP_MUL:
            if (is_num(a, 1)) return b;
            if (is_num(b, 1)) return a;
            if (is_num(a, 0) || is_num(b, 0)) return ex_num(0);
            if (is_num(a, -1)) return ex_simplify(ex_un(OP_NEG, b, e->loc));
            if (is_num(b, -1)) return ex_simplify(ex_un(OP_NEG, a, e->loc));
            break;
        case OP_DIV:
            if (is_num(b, 1)) return a;
            if (is_num(a, 0)) return ex_num(0);
            if (is_num(b, -1)) return ex_simplify(ex_un(OP_NEG, a, e->loc));
            break;
        case OP_POW:
            if (is_num(b, 1)) return a;
            if (is_num(b, 0)) return ex_num(1);
            break;
        default:
            break;
        }
        return e;
    }
    case EX_CALL: {
        int all = 1;
        for (int i = 0; i < e->nargs; i++) {
            e->args[i] = ex_simplify(e->args[i]);
            if (e->args[i]->k != EX_NUM)
                all = 0;
        }
        if (all && !e->reduce && e->nargs <= 4 && ex_is_fn(e->name, e->nargs)) {
            double a[4];
            for (int i = 0; i < e->nargs; i++)
                a[i] = e->args[i]->num;
            Expr *r = ex_num(ex_apply_fn(e->name, a, e->nargs));
            r->len = e->len;
            return r;
        }
        return e;
    }
    }
    return e;
}

/* --------------------------------------------------- symbolic operations */

int ex_same_var(const Expr *a, const Expr *b)
{
    if (a->k != EX_LOAD || b->k != EX_LOAD || strcmp(a->name, b->name) || a->ixk != b->ixk)
        return 0;
    switch (a->ixk) {
    case IX_VAR: return !strcmp(a->ixvar, b->ixvar);
    case IX_CONST: return a->ixc == b->ixc;
    case IX_TAB: return !strcmp(a->ixvar, b->ixvar) && !strcmp(a->ixtab, b->ixtab);
    case IX_EXPR: return a->ixe == b->ixe;
    }
    return 0;
}

int ex_uses_rand(const Expr *e)
{
    if (!e)
        return 0;
    if (e->k == EX_RAND)
        return 1;
    if (ex_uses_rand(e->a) || ex_uses_rand(e->b))
        return 1;
    for (int i = 0; i < e->nargs; i++)
        if (ex_uses_rand(e->args[i]))
            return 1;
    return 0;
}

/* The first function used by e that has no portable implementation. */
const char *ex_first_nonportable(const Expr *e)
{
    const char *r = NULL;
    if (!e)
        return NULL;
    if (e->k == EX_CALL && !e->reduce && !ex_fn_portable(e->name))
        return ex_fn_canon(e->name);
    if (e->k == EX_BIN && e->op == OP_POW && !(e->b->k == EX_NUM && e->b->num == 2.0) && !ex_fn_portable("pow"))
        return "pow";
    if (e->k == EX_LOAD && e->ixk == IX_EXPR && (r = ex_first_nonportable(e->ixe)))
        return r;
    if ((r = ex_first_nonportable(e->a)) || (r = ex_first_nonportable(e->b)))
        return r;
    for (int i = 0; i < e->nargs; i++)
        if ((r = ex_first_nonportable(e->args[i])))
            return r;
    return NULL;
}

int ex_depends(const Expr *e, const Expr *var)
{
    if (!e)
        return 0;
    if (e->k == EX_LOAD)
        return ex_same_var(e, var);
    if (e->k == EX_NUM || e->k == EX_SYM || e->k == EX_RAND || e->k == EX_VAR)
        return 0;
    if (ex_depends(e->a, var) || ex_depends(e->b, var))
        return 1;
    for (int i = 0; i < e->nargs; i++)
        if (ex_depends(e->args[i], var))
            return 1;
    return 0;
}

Expr *ex_subst(const Expr *e, const Expr *var, const Expr *repl)
{
    if (!e)
        return NULL;
    if (e->k == EX_LOAD && ex_same_var(e, var))
        return ex_clone(repl);
    Expr *c = xalloc(sizeof *c);
    *c = *e;
    c->a = ex_subst(e->a, var, repl);
    c->b = ex_subst(e->b, var, repl);
    if (e->nargs) {
        c->args = xalloc(sizeof *c->args * (size_t)e->nargs);
        for (int i = 0; i < e->nargs; i++)
            c->args[i] = ex_subst(e->args[i], var, repl);
    }
    return c;
}

static Expr *B(Op op, Expr *a, Expr *b)
{
    Loc none = {0};
    return ex_bin(op, a, b, none);
}

#define call1 ex_call1

/* d e / d var. Returns NULL when the expression is not differentiable by
 * these rules; callers then fall back to a method that does not need it. */
Expr *ex_diff(const Expr *e, const Expr *var)
{
    Loc none = {0};
    if (!ex_depends(e, var))
        return ex_num(0);
    switch (e->k) {
    case EX_LOAD:
        return ex_num(1);
    case EX_UN: {
        if (e->op != OP_NEG)
            return NULL;
        Expr *da = ex_diff(e->a, var);
        return da ? ex_un(OP_NEG, da, none) : NULL;
    }
    case EX_BIN: {
        Expr *da = ex_diff(e->a, var), *db = ex_diff(e->b, var);
        if (!da || !db)
            return NULL;
        switch (e->op) {
        case OP_ADD: return B(OP_ADD, da, db);
        case OP_SUB: return B(OP_SUB, da, db);
        case OP_MUL: return B(OP_ADD, B(OP_MUL, da, ex_clone(e->b)), B(OP_MUL, ex_clone(e->a), db));
        case OP_DIV:
            if (!ex_depends(e->b, var))
                return B(OP_DIV, da, ex_clone(e->b));
            return B(OP_DIV, B(OP_SUB, B(OP_MUL, da, ex_clone(e->b)), B(OP_MUL, ex_clone(e->a), db)),
                     B(OP_MUL, ex_clone(e->b), ex_clone(e->b)));
        case OP_POW:
            if (ex_depends(e->b, var))
                return NULL;
            return B(OP_MUL, B(OP_MUL, ex_clone(e->b), B(OP_POW, ex_clone(e->a), B(OP_SUB, ex_clone(e->b), ex_num(1)))), da);
        default:
            return NULL;
        }
    }
    case EX_CALL: {
        if (e->nargs != 1 || e->reduce)
            return NULL;
        const char *n = ex_fn_canon(e->name);
        Expr *u = e->args[0], *du = ex_diff(u, var), *d = NULL;
        if (!du)
            return NULL;
        if (!strcmp(n, "exp")) d = call1("exp", ex_clone(u));
        else if (!strcmp(n, "log")) d = B(OP_DIV, ex_num(1), ex_clone(u));
        else if (!strcmp(n, "sin")) d = call1("cos", ex_clone(u));
        else if (!strcmp(n, "cos")) d = ex_un(OP_NEG, call1("sin", ex_clone(u)), none);
        else if (!strcmp(n, "tanh")) d = B(OP_SUB, ex_num(1), B(OP_POW, call1("tanh", ex_clone(u)), ex_num(2)));
        else if (!strcmp(n, "sqrt")) d = B(OP_DIV, ex_num(0.5), call1("sqrt", ex_clone(u)));
        else if (!strcmp(n, "sigmoid"))
            d = B(OP_MUL, call1("sigmoid", ex_clone(u)), B(OP_SUB, ex_num(1), call1("sigmoid", ex_clone(u))));
        else
            return NULL;
        return B(OP_MUL, d, du);
    }
    default:
        return NULL;
    }
}

int ex_opcount(const Expr *e)
{
    if (!e)
        return 0;
    switch (e->k) {
    case EX_NUM: return 0;
    case EX_VAR: return 1;
    case EX_LOAD: return 1; /* one load */
    case EX_SYM: return 1;
    case EX_RAND: return e->rtick ? (e->rnormal ? 60 : 12) : 1;
    case EX_INDEX: return 2;
    case EX_UN: return 1 + ex_opcount(e->a);
    case EX_BIN: return (e->op == OP_POW ? 40 : e->op == OP_DIV ? 4 : 1) + ex_opcount(e->a) + ex_opcount(e->b);
    case EX_CALL: {
        int n = 0;
        const Fn *f = fn_find(e->name);
        for (int i = 0; i < e->nargs; i++)
            n += ex_opcount(e->args[i]);
        return n + (f ? f->cost : 1);
    }
    }
    return 0;
}

/* -------------------------------------------------------------- printing */

static void sb_put(char **s, const char *add)
{
    size_t a = *s ? strlen(*s) : 0, b = strlen(add);
    *s = xrealloc(*s, a + b + 1);
    memcpy(*s + a, add, b + 1);
}

const char *ex_op_text(Op op)
{
    switch (op) {
    case OP_ADD: return "+";
    case OP_SUB: return "-";
    case OP_MUL: return "*";
    case OP_DIV: return "/";
    case OP_MOD: return "%";
    case OP_POW: return "**";
    case OP_LT: return "<";
    case OP_LE: return "<=";
    case OP_GT: return ">";
    case OP_GE: return ">=";
    case OP_EQ: return "==";
    case OP_NE: return "!=";
    case OP_AND: return "and";
    case OP_OR: return "or";
    case OP_NEG: return "-";
    case OP_NOT: return "not";
    }
    return "?";
}

static void str_rec(char **s, const Expr *e)
{
    switch (e->k) {
    case EX_NUM:
        sb_put(s, xfmt("%.10g", e->num));
        break;
    case EX_VAR:
        sb_put(s, e->name);
        break;
    case EX_LOAD:
        sb_put(s, e->name);
        sb_put(s, "[");
        switch (e->ixk) {
        case IX_VAR: sb_put(s, e->ixvar); break;
        case IX_CONST: sb_put(s, xfmt("%d", e->ixc)); break;
        case IX_TAB: sb_put(s, xfmt("%s[%s]", e->ixtab, e->ixvar)); break;
        case IX_EXPR: str_rec(s, e->ixe); break;
        }
        sb_put(s, "]");
        break;
    case EX_SYM:
        sb_put(s, e->sym == SYM_T ? "t" : e->sym == SYM_K ? "k" : e->sym == SYM_STRESS ? "stress" : e->name);
        break;
    case EX_RAND:
        sb_put(s, xfmt("%s#%d(%s%s)", e->rnormal ? "randn" : "rand", e->rtag, e->rtick ? "k, " : "", e->ixvar));
        break;
    case EX_INDEX:
        sb_put(s, e->name);
        sb_put(s, "[");
        str_rec(s, e->b);
        sb_put(s, "]");
        break;
    case EX_UN:
        sb_put(s, e->op == OP_NEG ? "-" : "not ");
        sb_put(s, "(");
        str_rec(s, e->a);
        sb_put(s, ")");
        break;
    case EX_BIN:
        sb_put(s, "(");
        str_rec(s, e->a);
        sb_put(s, xfmt(" %s ", ex_op_text(e->op)));
        str_rec(s, e->b);
        sb_put(s, ")");
        break;
    case EX_CALL:
        sb_put(s, e->name);
        sb_put(s, "(");
        for (int i = 0; i < e->nargs; i++) {
            if (i)
                sb_put(s, ", ");
            str_rec(s, e->args[i]);
        }
        sb_put(s, ")");
        break;
    }
}

char *ex_str(const Expr *e)
{
    char *s = NULL;
    sb_put(&s, "");
    if (e)
        str_rec(&s, e);
    return s;
}

void emit_double(FILE *f, double v)
{
    if (isnan(v)) {
        fputs("FZ_NAN", f);
        return;
    }
    if (isinf(v)) {
        fputs(v > 0 ? "FZ_INF" : "(-FZ_INF)", f);
        return;
    }
    char buf[48];
    snprintf(buf, sizeof buf, "%.17g", v);
    if (!strpbrk(buf, ".eEn"))
        strcat(buf, ".0");
    if (v < 0 || (v == 0 && signbit(v)))
        fprintf(f, "(%s)", buf);
    else
        fputs(buf, f);
}

/* buf[index] without the conversion applied to integer buffers. */
void ex_emit_lvalue(FILE *f, const Expr *e)
{
    if (e->k != EX_LOAD)
        die_at(e->loc, "internal: expected a buffer element");
    fprintf(f, "%s[", e->name);
    switch (e->ixk) {
    case IX_VAR: fputs(e->ixvar, f); break;
    case IX_CONST: fprintf(f, "%d", e->ixc); break;
    case IX_TAB: fprintf(f, "%s[%s]", e->ixtab, e->ixvar); break;
    case IX_EXPR:
        fputs("(int64_t)(", f);
        ex_emit(f, e->ixe);
        fputs(")", f);
        break;
    }
    fputs("]", f);
}

/* C emission of a resolved expression. Everything is parenthesised; the C
 * compiler does not care and it removes any precedence question. */
void ex_emit(FILE *f, const Expr *e)
{
    switch (e->k) {
    case EX_NUM:
        emit_double(f, e->num);
        break;
    case EX_VAR:
        die_at(e->loc, "internal: unresolved name '%s' reached code generation", e->name);
    case EX_LOAD:
        if (e->isint)
            fputs("(double)", f);
        ex_emit_lvalue(f, e);
        break;
    case EX_SYM:
        switch (e->sym) {
        case SYM_T: fputs("t", f); break;
        case SYM_K: fputs("(double)k", f); break;
        case SYM_IDX: fprintf(f, "(double)%s", e->name); break;
        case SYM_LOCAL: fputs(e->name, f); break;
        case SYM_STRESS: fputs("(double)fz_g_stress", f); break;
        }
        break;
    case EX_RAND:
        if (e->rtick)
            fprintf(f, "%s(fz_g_seed, %du, k, (uint64_t)%s)", e->rnormal ? "fz_randn_t" : "fz_rand01_t", e->rtag, e->ixvar);
        else
            fprintf(f, "%s(seed, %du, (uint64_t)%s)", e->rnormal ? "fz_randn" : "fz_rand01", e->rtag, e->ixvar);
        break;
    case EX_INDEX:
        die_at(e->loc, "internal: unresolved index reached code generation");
    case EX_UN:
        if (e->op == OP_NEG) {
            fputs("(-", f);
            ex_emit(f, e->a);
            fputs(")", f);
        } else {
            fputs("(double)(", f);
            ex_emit(f, e->a);
            fputs(" == 0.0)", f);
        }
        break;
    case EX_BIN:
        switch (e->op) {
        case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV:
            fputs("(", f);
            ex_emit(f, e->a);
            fprintf(f, " %s ", ex_op_text(e->op));
            ex_emit(f, e->b);
            fputs(")", f);
            break;
        case OP_MOD:
            fputs("fz_mod(", f);
            ex_emit(f, e->a);
            fputs(", ", f);
            ex_emit(f, e->b);
            fputs(")", f);
            break;
        case OP_POW:
            if (e->b->k == EX_NUM && e->b->num == 2.0) {
                fputs("fz_sq(", f);
                ex_emit(f, e->a);
                fputs(")", f);
            } else {
                fputs("fz_m_pow(", f);
                ex_emit(f, e->a);
                fputs(", ", f);
                ex_emit(f, e->b);
                fputs(")", f);
            }
            break;
        case OP_LT: case OP_LE: case OP_GT: case OP_GE: case OP_EQ: case OP_NE:
            fputs("(double)(", f);
            ex_emit(f, e->a);
            fprintf(f, " %s ", ex_op_text(e->op));
            ex_emit(f, e->b);
            fputs(")", f);
            break;
        case OP_AND: case OP_OR:
            fputs("(double)((", f);
            ex_emit(f, e->a);
            fprintf(f, " != 0.0) %s (", e->op == OP_AND ? "&&" : "||");
            ex_emit(f, e->b);
            fputs(" != 0.0))", f);
            break;
        default:
            die_at(e->loc, "internal: bad binary operator");
        }
        break;
    case EX_CALL: {
        const char *n = ex_fn_canon(e->name);
        if (e->reduce)
            die_at(e->loc, "internal: reduction was not hoisted before code generation");
        if (!strcmp(n, "ifelse")) {
            fputs("((", f);
            ex_emit(f, e->args[0]);
            fputs(" != 0.0) ? ", f);
            ex_emit(f, e->args[1]);
            fputs(" : ", f);
            ex_emit(f, e->args[2]);
            fputs(")", f);
            break;
        }
        if (!strcmp(n, "%since_ge")) { /* integer arithmetic on the tick counter */
            fputs("(double)((k - (int64_t)", f);
            ex_emit_lvalue(f, e->args[0]);
            fputs(") >= (int64_t)", f);
            ex_emit(f, e->args[1]);
            fputs(")", f);
            break;
        }
        if (!strcmp(n, "%elapsed")) {
            fputs("(double)(k - (int64_t)", f);
            ex_emit_lvalue(f, e->args[0]);
            fputs(")", f);
            break;
        }
        const char *cn;
        if (!strcmp(n, "abs")) cn = "__builtin_fabs";
        else if (!strcmp(n, "int")) cn = "__builtin_trunc";
        else if (!strcmp(n, "floor")) cn = "__builtin_floor";
        else if (!strcmp(n, "ceil")) cn = "__builtin_ceil";
        else if (!strcmp(n, "sqrt")) cn = "__builtin_sqrt";
        else if (!strcmp(n, "min")) cn = "fz_fmin";
        else if (!strcmp(n, "max")) cn = "fz_fmax";
        else if (!strcmp(n, "sign")) cn = "fz_sign";
        else if (!strcmp(n, "clip")) cn = "fz_clip";
        else if (!strcmp(n, "sigmoid")) cn = "fz_sigmoid";
        else if (!strcmp(n, "exprel")) cn = "fz_exprel";
        else if (!strcmp(n, "mod")) cn = "fz_mod";
        else cn = xfmt("fz_m_%s", n); /* libm, or runtime/fz_math.h with FZ_MATH_PORTABLE */
        fprintf(f, "%s(", cn);
        for (int i = 0; i < e->nargs; i++) {
            if (i)
                fputs(", ", f);
            ex_emit(f, e->args[i]);
        }
        fputs(")", f);
        break;
    }
    }
}

/* ------------------------------------------------------------ resolution */

Expr *ex_resolve(const Expr *e, LookupFn fn, void *ctx)
{
    if (!e)
        return NULL;
    switch (e->k) {
    case EX_NUM:
        return ex_clone(e);
    case EX_LOAD:
    case EX_SYM:
    case EX_RAND:
        return ex_clone(e);
    case EX_VAR:
    case EX_INDEX: {
        Expr *r = fn(ctx, e);
        if (r)
            return r;
        double v;
        if (e->k == EX_VAR && builtin_const(e->name, &v)) {
            r = ex_num(v);
            r->loc = e->loc;
            return r;
        }
        die_at(e->loc, "unknown identifier '%s'", e->name);
    }
    case EX_UN:
        return ex_un(e->op, ex_resolve(e->a, fn, ctx), e->loc);
    case EX_BIN:
        return ex_bin(e->op, ex_resolve(e->a, fn, ctx), ex_resolve(e->b, fn, ctx), e->loc);
    case EX_CALL: {
        /* Scopes may give some calls a special meaning (reductions, rand). */
        Expr *r = fn(ctx, e);
        if (r)
            return r;
        ex_fn_arity_ok(e->name, e->nargs, e->loc);
        Expr **args = xalloc(sizeof *args * (size_t)(e->nargs ? e->nargs : 1));
        for (int i = 0; i < e->nargs; i++)
            args[i] = ex_resolve(e->args[i], fn, ctx);
        return ex_call(e->name, args, e->nargs, e->loc);
    }
    }
    return NULL;
}
