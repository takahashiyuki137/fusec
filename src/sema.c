/* fusec - semantic analysis: constants, neuron groups, synapses, loop.
 *
 * Neuron and synapse semantics follow Brian2:
 *   - each differential equation is advanced from the state at the start of
 *     the step (all new values are computed before any is stored);
 *   - exponential_euler treats the other variables as constant over the step;
 *   - event-driven synaptic variables are advanced analytically from
 *     `lastupdate` when a pre or post event touches the synapse.
 */
#include "model.h"

static int rand_tag = 0;
int g_uses_tick_rand = 0;

#define FZ_NEVER_D (-2305843009213693952.0) /* (double)(INT64_MIN / 4): "has not happened yet" */

/* ------------------------------------------------------------- constants */

int model_const(Model *m, const char *name, double *v)
{
    for (int i = 0; i < m->nconsts; i++)
        if (!strcmp(m->consts[i].name, name)) {
            *v = m->consts[i].val;
            return 1;
        }
    if (m->has_dt && !strcmp(name, "dt")) {
        *v = m->dt;
        return 1;
    }
    return 0;
}

static int const_var(void *ctx, const Expr *v, double *out)
{
    if (v->k != EX_VAR)
        return 0;
    return model_const(ctx, v->name, out);
}

/* Report the first name that is not a constant, for a useful message. */
static const Expr *first_nonconst(Model *m, const Expr *e)
{
    double v;
    if (!e)
        return NULL;
    if (e->k == EX_VAR)
        return (model_const(m, e->name, &v) || builtin_const(e->name, &v)) ? NULL : e;
    if (e->k == EX_INDEX)
        return e;
    if (e->k == EX_CALL && !ex_is_fn(e->name, e->nargs))
        return e;
    const Expr *r = first_nonconst(m, e->a);
    if (!r)
        r = first_nonconst(m, e->b);
    for (int i = 0; !r && i < e->nargs; i++)
        r = first_nonconst(m, e->args[i]);
    return r;
}

double const_eval(Model *m, Expr *e, const char *what)
{
    double v;
    if (!ex_eval_with(e, const_var, m, &v)) {
        const Expr *bad = first_nonconst(m, e);
        if (bad)
            die_at(bad->loc, "%s must be a compile-time constant, but '%s' is not one", what, bad->name);
        die_at(e->loc, "%s must be a compile-time constant", what);
    }
    return v;
}

long const_int(Model *m, Expr *e, const char *what)
{
    double v = const_eval(m, e, what);
    if (!(v == floor(v)) || fabs(v) > 1e9)
        die_at(e->loc, "%s must be an integer (got %g)", what, v);
    return (long)v;
}

void check_name(const char *name, Loc loc, const char *what)
{
    static const char *const reserved[] = {"i", "j", "k", "t", "dt", "b", "N", "pi", "shots", NULL};
    if (name[0] == '_' || strstr(name, "__"))
        die_at(loc, "%s name '%s' may not start with '_' or contain '__'", what, name);
    for (int i = 0; reserved[i]; i++)
        if (!strcmp(name, reserved[i]))
            die_at(loc, "'%s' is reserved and cannot be used as a %s name", name, what);
}

/* rand() / randn(): a counter-based draw. In init code it depends on (seed,
 * call site, element); elsewhere also on the tick, so the value does not
 * depend on evaluation order and is the same on every execution target. */
static int is_rand_call(const Expr *v, int *normal)
{
    if (v->k != EX_CALL || v->nargs != 0)
        return 0;
    *normal = !strcmp(v->name, "randn");
    return *normal || !strcmp(v->name, "rand");
}

static Expr *rand_expr(const char *idx, int normal, int tick)
{
    if (tick)
        g_uses_tick_rand = 1;
    return ex_rand(++rand_tag, idx, normal, tick);
}

static Expr *int_load(const char *buf, const char *idx)
{
    Expr *r = ex_load(buf, idx);
    r->isint = 1;
    return r;
}

/* Brian2: lastspike reads -1e4 s until the neuron has spiked once. */
static Expr *lastspike_expr(Model *m, NGroup *g, const char *idx)
{
    Loc none = {0};
    const char *buf = xfmt("G_%s__0ls", g->name);
    return ex_call3("ifelse", ex_bin(OP_EQ, int_load(buf, idx), ex_num(FZ_NEVER_D), none), ex_num(-1e4),
                    ex_bin(OP_MUL, int_load(buf, idx), ex_num(m->dt), none));
}

/* --------------------------------------------------------- neuron groups */

typedef struct {
    Model *m;
    NGroup *g;
    int in_init;
} NCtx;

static NVar *group_var(NGroup *g, const char *name)
{
    for (int i = 0; i < g->nvars; i++)
        if (!strcmp(g->vars[i].name, name))
            return &g->vars[i];
    return NULL;
}

static Expr *ng_lookup(void *vctx, const Expr *v)
{
    NCtx *c = vctx;
    NGroup *g = c->g;
    double cv;
    int normal;
    if (v->k == EX_CALL) {
        if (is_rand_call(v, &normal)) {
            if (g->in_diff)
                die_at(v->loc, "%s() cannot appear in a differential equation: write the noise term with xi", v->name);
            return rand_expr("i", normal, !c->in_init);
        }
        return NULL;
    }
    if (v->k == EX_INDEX)
        die_at(v->loc, "indexing is not allowed in neuron equations");
    NVar *nv = group_var(g, v->name);
    if (nv)
        return ex_load(nv->cname, "i");
    if (!strcmp(v->name, "xi")) {
        if (!g->in_diff)
            die_at(v->loc, "xi is only meaningful in a differential equation");
        return ex_load("%xi", "i"); /* placeholder, removed by the integrator */
    }
    for (int i = 0; i < g->neqs; i++)
        if (g->eqs[i].kind == EQ_SUB && !strcmp(g->eqs[i].name, v->name)) {
            if (++g->depth > 32)
                die_at(v->loc, "subexpression '%s' refers to itself", v->name);
            Expr *r = ex_resolve(g->eqs[i].rhs, ng_lookup, c);
            g->depth--;
            return r;
        }
    if (!strcmp(v->name, "t")) return ex_sym(SYM_T, NULL);
    if (!strcmp(v->name, "dt")) return ex_num(c->m->dt);
    if (!strcmp(v->name, "i")) return ex_sym(SYM_IDX, "i");
    if (!strcmp(v->name, "N")) return ex_num(g->n);
    if (!strcmp(v->name, "not_refractory"))
        return int_load(xfmt("G_%s__0nr", g->name), "i");
    if (!strcmp(v->name, "lastspike"))
        return lastspike_expr(c->m, g, "i");
    if (model_const(c->m, v->name, &cv))
        return ex_num(cv);
    return NULL;
}

/* Resolve an assignment list whose targets must be stored variables. */
static Assigns resolve_assigns(Assigns in, LookupFn fn, void *ctx, const char *where)
{
    Assigns out = {0};
    for (int i = 0; i < in.n; i++) {
        Assign a = in.v[i];
        if (a.lhs->k != EX_VAR)
            die_at(a.loc, "%s: the left-hand side must be a variable", where);
        Expr *l = fn(ctx, a.lhs);
        if (!l || l->k != EX_LOAD || l->isint)
            die_at(a.loc, "%s: '%s' is not an assignable variable here", where, a.lhs->name);
        a.lhs = l;
        a.rhs = ex_simplify(ex_resolve(a.rhs, fn, ctx));
        PUSH(out.v, out.n, a);
    }
    return out;
}

static int assigns_ops(Assigns a)
{
    int n = 0;
    for (int i = 0; i < a.n; i++)
        n += ex_opcount(a.v[i].rhs) + 1 + (a.v[i].cop >= 0);
    return n;
}

/* Linear analysis of f = a + b*x. Returns 0 when f is not linear in x. */
static int linear_parts(Expr *f, Expr *x, Expr **a, Expr **b)
{
    Expr *d = ex_diff(f, x);
    if (!d)
        return 0;
    d = ex_simplify(d);
    if (ex_depends(d, x))
        return 0;
    Expr *zero = ex_num(0);
    *a = ex_simplify(ex_subst(f, x, zero));
    *b = d;
    return 1;
}

/* x(t + h) for dx/dt = a + b*x with a, b held constant over h. If `decay`
 * is given it stands for exp(b*h) (a tabulated value). */
static Expr *linear_step(Expr *x, Expr *a, Expr *b, Expr *h, Expr *decay)
{
    Loc none = {0};
    double bv;
    if (ex_eval(b, &bv) && bv == 0.0)
        return ex_simplify(ex_bin(OP_ADD, ex_clone(x), ex_bin(OP_MUL, ex_clone(a), ex_clone(h), none), none));
    if (!decay) {
        Expr **arg = xalloc(sizeof *arg);
        arg[0] = ex_bin(OP_MUL, ex_clone(b), ex_clone(h), none);
        decay = ex_call("exp", arg, 1, none);
    }
    double av;
    if (ex_eval(a, &av) && av == 0.0)
        return ex_simplify(ex_bin(OP_MUL, ex_clone(x), decay, none));
    Expr *ba = ex_bin(OP_DIV, ex_clone(a), ex_clone(b), none);
    return ex_simplify(ex_bin(OP_SUB, ex_bin(OP_MUL, ex_bin(OP_ADD, ex_clone(x), ba, none), decay, none), ex_clone(ba), none));
}

static void analyze_group(Model *m, NGroup *g)
{
    Loc none = {0};
    check_name(g->name, g->loc, "neuron group");
    long n = const_int(m, g->n_expr, "neuron group size");
    if (n < 1 || n > 1000000)
        die_at(g->loc, "neuron group '%s': size must be between 1 and 1000000", g->name);
    g->n = (int)n;
    if (g->refractory) {
        double r = const_eval(m, g->refractory, "refractory period");
        if (r < 0)
            die_at(g->refractory->loc, "refractory period must not be negative");
        g->has_ref = 1;
        /* Brian2: timestep(r, dt) = int((r + 1e-3*dt)/dt) */
        g->ref_steps = (long)floor((r + 1e-3 * m->dt) / m->dt);
    }
    for (int i = 0; i < g->neqs; i++) {
        Eq *e = &g->eqs[i];
        check_name(e->name, e->loc, "variable");
        for (int j = 0; j < i; j++)
            if (!strcmp(g->eqs[j].name, e->name))
                die_at(e->loc, "variable '%s' is defined twice in group '%s'", e->name, g->name);
        if (e->event_driven)
            die_at(e->loc, "(event-driven) is only meaningful in synapses");
        if (e->kind == EQ_SUB)
            continue;
        NVar v = {e->name, xfmt("G_%s__%s", g->name, e->name), e->kind == EQ_DIFF};
        PUSH(g->vars, g->nvars, v);
    }
    g->upd = xalloc(sizeof *g->upd * (size_t)(g->nvars + 1));
    g->upd_unless = xalloc(sizeof *g->upd_unless * (size_t)(g->nvars + 1));
    g->upd_method = xalloc(sizeof *g->upd_method * (size_t)(g->nvars + 1));

    const char *method = g->method ? g->method : "auto";
    if (!strcmp(method, "linear"))
        method = "exact";
    if (strcmp(method, "auto") && strcmp(method, "euler") && strcmp(method, "exponential_euler") && strcmp(method, "exact"))
        die_at(g->method_loc, "unknown integration method '%s' (euler, exponential_euler, exact)", method);

    NCtx ctx = {m, g, 0};
    Expr *h = ex_num(m->dt);
    int vi = 0;
    for (int i = 0; i < g->neqs; i++) {
        Eq *e = &g->eqs[i];
        if (e->kind == EQ_SUB)
            continue;
        if (e->kind == EQ_PARAM) {
            vi++;
            continue;
        }
        Expr *x = ex_load(g->vars[vi].cname, "i");
        g->in_diff = 1;
        Expr *f = ex_simplify(ex_resolve(e->rhs, ng_lookup, &ctx));
        g->in_diff = 0;
        /* stochastic term: f = f0 + sigma * xi, integrated by Euler-Maruyama */
        Expr *xi = ex_load("%xi", "i"), *sigma = NULL;
        if (ex_depends(f, xi)) {
            Expr *f0 = NULL;
            if (!linear_parts(f, xi, &f0, &sigma))
                die_at(e->loc, "d%s/dt must be linear in xi", e->name);
            for (int j = 0; j < g->nvars; j++)
                if (g->vars[j].is_diff && ex_depends(sigma, ex_load(g->vars[j].cname, "i")))
                    die_at(e->loc, "the coefficient of xi in d%s/dt depends on '%s': only additive noise is supported", e->name,
                           g->vars[j].name);
            if (strcmp(method, "auto") && strcmp(method, "euler"))
                die_at(e->loc, "d%s/dt has a noise term: only method 'euler' (Euler-Maruyama) integrates it", e->name);
            f = f0;
        }
        Expr *a = NULL, *b = NULL;
        int lin = linear_parts(f, x, &a, &b);
        const char *used;
        if (sigma || !strcmp(method, "euler") || (!lin && !strcmp(method, "auto"))) {
            g->upd[vi] = ex_simplify(ex_bin(OP_ADD, ex_clone(x), ex_bin(OP_MUL, ex_clone(h), f, none), none));
            used = "euler";
            if (sigma) {
                Expr *dw = ex_bin(OP_MUL, ex_bin(OP_MUL, sigma, ex_num(sqrt(m->dt)), none), rand_expr("i", 1, 1), none);
                g->upd[vi] = ex_bin(OP_ADD, g->upd[vi], ex_simplify(dw), none);
                used = "euler (Euler-Maruyama)";
            }
        } else {
            if (!lin)
                die_at(e->loc, "d%s/dt is not linear in %s, so method '%s' does not apply (use euler)", e->name, e->name, method);
            if (!strcmp(method, "exact")) {
                /* exact is implemented for uncoupled linear equations only */
                for (int j = 0; j < g->nvars; j++)
                    if (j != vi && g->vars[j].is_diff && ex_depends(f, ex_load(g->vars[j].cname, "i")))
                        die_at(e->loc,
                               "d%s/dt depends on the differential variable '%s': method 'exact' is only implemented for "
                               "uncoupled linear equations (use exponential_euler or euler)",
                               e->name, g->vars[j].name);
            }
            g->upd[vi] = linear_step(x, a, b, h, NULL);
            used = !strcmp(method, "exact") ? "exact" : "exponential_euler";
        }
        g->upd_method[vi] = used;
        g->upd_unless[vi] = e->unless_ref && g->has_ref;
        g->ops_update += ex_opcount(g->upd[vi]) + 2;
        vi++;
    }
    if (g->threshold) {
        g->thr = ex_simplify(ex_resolve(g->threshold, ng_lookup, &ctx));
        g->ops_thr = ex_opcount(g->thr) + 3;
    }
    g->reset_r = resolve_assigns(g->reset, ng_lookup, &ctx, "reset");
    g->ops_reset = assigns_ops(g->reset_r);
    ctx.in_init = 1;
    g->init_r = resolve_assigns(g->init, ng_lookup, &ctx, "init");
}

/* -------------------------------------------------------------- synapses */

typedef struct {
    Model *m;
    SGroup *s;
    int in_init;
    int in_diff;
} SCtx;

static Expr *sg_neuron_var(Model *m, NGroup *g, const char *name, const char *idx)
{
    NVar *nv = group_var(g, name);
    if (nv) {
        Expr *r = ex_load(nv->cname, idx);
        /* Brian2: a variable marked (unless refractory) is not written by
         * synapses while its neuron is refractory ("conditional write") */
        if (g->has_ref)
            for (int i = 0; i < g->neqs; i++)
                if (g->eqs[i].unless_ref && !strcmp(g->eqs[i].name, name))
                    r->guard = int_load(xfmt("G_%s__0nr", g->name), idx);
        return r;
    }
    if (!strcmp(name, "lastspike"))
        return lastspike_expr(m, g, idx);
    if (!strcmp(name, "not_refractory"))
        return int_load(xfmt("G_%s__0nr", g->name), idx);
    return NULL;
}

static Expr *sg_lookup(void *vctx, const Expr *v)
{
    SCtx *c = vctx;
    SGroup *s = c->s;
    double cv;
    int normal;
    if (v->k == EX_CALL) {
        if (is_rand_call(v, &normal)) {
            if (c->in_diff)
                die_at(v->loc, "%s() cannot appear in a differential equation", v->name);
            return rand_expr("s", normal, !c->in_init);
        }
        return NULL;
    }
    if (v->k == EX_INDEX)
        die_at(v->loc, "indexing is not allowed in synaptic code");
    const char *n = v->name;
    for (int i = 0; i < s->nvars; i++)
        if (!strcmp(s->vars[i].name, n))
            return ex_load(s->vars[i].cname, "s");
    for (int i = 0; i < s->neqs; i++)
        if (s->eqs[i].kind == EQ_SUB && !strcmp(s->eqs[i].name, n)) {
            if (++s->depth > 32)
                die_at(v->loc, "subexpression '%s' refers to itself", n);
            Expr *r = ex_resolve(s->eqs[i].rhs, sg_lookup, c);
            s->depth--;
            return r;
        }
    size_t len = strlen(n);
    if (len > 4 && !strcmp(n + len - 4, "_pre")) {
        Expr *r = sg_neuron_var(c->m, s->pre, xstrndup(n, len - 4), "ipre");
        if (r)
            return r;
    }
    if (len > 5 && !strcmp(n + len - 5, "_post")) {
        Expr *r = sg_neuron_var(c->m, s->post, xstrndup(n, len - 5), "ipost");
        if (r)
            return r;
    }
    if (!strcmp(n, "i")) return ex_sym(SYM_IDX, "ipre");
    if (!strcmp(n, "j")) return ex_sym(SYM_IDX, "ipost");
    if (!strcmp(n, "N_pre")) return ex_num(s->pre->n);
    if (!strcmp(n, "N_post")) return ex_num(s->post->n);
    if (!strcmp(n, "t")) return ex_sym(SYM_T, NULL);
    if (!strcmp(n, "dt")) return ex_num(c->m->dt);
    if (!strcmp(n, "lastupdate")) {
        Loc none = {0};
        if (!s->has_ed)
            die_at(v->loc, "lastupdate is only available when the synapses have event-driven variables");
        return ex_bin(OP_MUL, int_load(xfmt("S_%s__0lu", s->name), "s"), ex_num(c->m->dt), none);
    }
    /* Brian2: a name without suffix that is not synaptic refers to the postsynaptic neuron */
    if (group_var(s->post, n))
        return sg_neuron_var(c->m, s->post, n, "ipost");
    if (model_const(c->m, n, &cv))
        return ex_num(cv);
    return NULL;
}

static uint64_t splitmix(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static NGroup *find_group(Model *m, const char *name)
{
    for (int i = 0; i < m->ngroups; i++)
        if (!strcmp(m->groups[i]->name, name))
            return m->groups[i];
    return NULL;
}

static SGroup *find_syn(Model *m, const char *name)
{
    for (int i = 0; i < m->nsyns; i++)
        if (!strcmp(m->syns[i]->name, name))
            return m->syns[i];
    return NULL;
}

static void analyze_syn(Model *m, SGroup *s)
{
    check_name(s->name, s->loc, "synapse group");
    if (find_group(m, s->name))
        die_at(s->loc, "'%s' is already the name of a neuron group", s->name);
    s->pre = find_group(m, s->pre_name);
    s->post = find_group(m, s->post_name);
    if (!s->pre)
        die_at(s->loc, "synapses '%s': unknown presynaptic group '%s'", s->name, s->pre_name);
    if (!s->post)
        die_at(s->loc, "synapses '%s': unknown postsynaptic group '%s'", s->name, s->post_name);
    if (s->conn == CONN_NONE)
        die_at(s->loc, "synapses '%s': missing 'connect:' rule", s->name);

    /* connectivity, generated in (pre, post) lexicographic order */
    int np = s->pre->n, nq = s->post->n, n = 0;
    int *pre = NULL, *post = NULL;
    if (s->conn == CONN_ONE_TO_ONE && np != nq)
        die_at(s->conn_loc, "one_to_one needs groups of equal size (%d vs %d)", np, nq);
    if (s->conn == CONN_PAIRS) {
        char *seen = xalloc((size_t)np * (size_t)nq);
        for (int k = 0; k < s->npairs; k++) {
            long a = const_int(m, s->pair_e[2 * k], "synapse pair index");
            long b = const_int(m, s->pair_e[2 * k + 1], "synapse pair index");
            if (a < 0 || a >= np || b < 0 || b >= nq)
                die_at(s->pair_e[2 * k]->loc, "pair (%ld, %ld) is outside %d x %d", a, b, np, nq);
            if (seen[a * nq + b])
                die_at(s->pair_e[2 * k]->loc, "pair (%ld, %ld) is listed twice", a, b);
            seen[a * nq + b] = 1;
        }
        for (int a = 0; a < np; a++)
            for (int b = 0; b < nq; b++)
                if (seen[(size_t)a * (size_t)nq + (size_t)b]) {
                    int tmp = n;
                    PUSH(pre, tmp, a);
                    PUSH(post, n, b);
                }
    } else {
        double prob = 1.0;
        uint64_t seed = 0;
        if (s->conn == CONN_RANDOM) {
            prob = const_eval(m, s->conn_p, "connection probability");
            if (prob < 0 || prob > 1)
                die_at(s->conn_loc, "connection probability must be in [0, 1]");
            seed = (uint64_t)const_int(m, s->conn_seed, "connection seed");
        }
        if ((double)np * (double)nq > 4e7)
            die_at(s->conn_loc, "synapses '%s': %d x %d candidate pairs is too many for this version", s->name, np, nq);
        for (int a = 0; a < np; a++)
            for (int b = 0; b < nq; b++) {
                int keep = 1;
                if (s->conn == CONN_ONE_TO_ONE)
                    keep = a == b;
                else if (s->conn == CONN_ALL_NOSELF)
                    keep = a != b;
                else if (s->conn == CONN_RANDOM) {
                    uint64_t h = splitmix(splitmix(seed) ^ splitmix(((uint64_t)a << 32) | (uint64_t)b));
                    keep = (double)(h >> 11) * (1.0 / 9007199254740992.0) < prob;
                }
                if (keep) {
                    int tmp = n;
                    PUSH(pre, tmp, a);
                    PUSH(post, n, b);
                }
            }
    }
    if (n == 0)
        die_at(s->conn_loc, "synapses '%s' has no connections", s->name);
    s->nsyn = n;
    s->spre = pre;
    s->spost = post;
    s->pre_start = xalloc(sizeof(int) * (size_t)(np + 1));
    for (int k = 0; k < n; k++)
        s->pre_start[pre[k] + 1]++;
    for (int a = 0; a < np; a++)
        s->pre_start[a + 1] += s->pre_start[a];
    s->post_start = xalloc(sizeof(int) * (size_t)(nq + 1));
    for (int k = 0; k < n; k++)
        s->post_start[post[k] + 1]++;
    for (int b = 0; b < nq; b++)
        s->post_start[b + 1] += s->post_start[b];
    s->post_list = xalloc(sizeof(int) * (size_t)n);
    int *fill = xalloc(sizeof(int) * (size_t)(nq + 1));
    for (int k = 0; k < n; k++)
        s->post_list[s->post_start[post[k]] + fill[post[k]]++] = k;

    /* variables */
    for (int i = 0; i < s->neqs; i++) {
        Eq *e = &s->eqs[i];
        check_name(e->name, e->loc, "variable");
        for (int j = 0; j < i; j++)
            if (!strcmp(s->eqs[j].name, e->name))
                die_at(e->loc, "variable '%s' is defined twice in synapses '%s'", e->name, s->name);
        if (e->unless_ref)
            die_at(e->loc, "(unless refractory) is only meaningful in neuron groups");
        if (e->kind == EQ_SUB)
            continue;
        if (e->kind == EQ_DIFF && !e->event_driven)
            die_at(e->loc, "synaptic differential equations must be (event-driven) in this version");
        SVar v = {e->name, xfmt("S_%s__%s", s->name, e->name), e->kind == EQ_DIFF, NULL, NULL, NULL, 0, 0, NULL};
        if (v.event_driven)
            s->has_ed = 1;
        PUSH(s->vars, s->nvars, v);
    }
    /* delays: Brian2 rounds delay / dt to the nearest tick */
    for (int w = 0; w < 2; w++) {
        if (!s->delay_e[w])
            continue;
        double d = const_eval(m, s->delay_e[w], "synaptic delay");
        if (d < 0)
            die_at(s->delay_e[w]->loc, "a synaptic delay must not be negative");
        double steps = floor(d / m->dt + 0.5);
        if (steps > 100000)
            die_at(s->delay_e[w]->loc, "synaptic delay of %g ticks is too long (limit 100000)", steps);
        s->delay[w] = (int)steps;
        NGroup *src = w == 0 ? s->pre : s->post;
        if (s->delay[w] > 0 && src->hist < s->delay[w] + 1)
            src->hist = s->delay[w] + 1;
    }
    SCtx ctx = {m, s, 0, 0};
    int vi = 0, ed_ops = 0;
    for (int i = 0; i < s->neqs; i++) {
        Eq *e = &s->eqs[i];
        if (e->kind == EQ_SUB)
            continue;
        if (e->kind == EQ_DIFF) {
            Expr *x = ex_load(s->vars[vi].cname, "s");
            ctx.in_diff = 1;
            Expr *f = ex_simplify(ex_resolve(e->rhs, sg_lookup, &ctx));
            ctx.in_diff = 0;
            if (!linear_parts(f, x, &s->vars[vi].ea, &s->vars[vi].eb))
                die_at(e->loc, "event-driven equation for '%s' must be linear in '%s'", e->name, e->name);
            /* For a constant decay rate b < 0 the factor exp(b * n * dt) depends only on the
             * integer number of elapsed ticks n. It is tabulated up to the point where it is
             * exactly 0, so the hot loop needs no exp() and the result is bit-identical. */
            double bv, tn = 0;
            Expr *decay = NULL;
            if (ex_eval(s->vars[vi].eb, &bv) && bv < 0)
                tn = ceil(750.0 / (-bv * m->dt)) + 2;
            if (tn >= 3 && tn <= 1048576) {
                s->vars[vi].tab_n = (int)tn;
                s->vars[vi].tab_b = bv;
                s->vars[vi].tab_name = xfmt("S_%s__0d_%s", s->name, e->name);
                decay = ex_sym(SYM_LOCAL, xfmt("fz_d%d", vi));
            }
            s->vars[vi].upd = linear_step(x, s->vars[vi].ea, s->vars[vi].eb, ex_sym(SYM_LOCAL, "fz_el"), decay);
            ed_ops += (decay ? 6 : 26) + ex_opcount(s->vars[vi].ea) + ex_opcount(s->vars[vi].eb);
        }
        vi++;
    }
    s->on_pre_r = resolve_assigns(s->on_pre, sg_lookup, &ctx, "on_pre");
    s->on_post_r = resolve_assigns(s->on_post, sg_lookup, &ctx, "on_post");
    s->ops_pre = s->on_pre_r.n ? assigns_ops(s->on_pre_r) + ed_ops + 2 : 0;
    s->ops_post = s->on_post_r.n ? assigns_ops(s->on_post_r) + ed_ops + 2 : 0;
    ctx.in_init = 1;
    s->init_r = resolve_assigns(s->init, sg_lookup, &ctx, "init");
}

/* --------------------------------------------------------------- vectors */

Vec *find_vec(Model *m, const char *qname)
{
    for (int i = 0; i < m->nvecs; i++)
        if (!strcmp(m->vecs[i]->qname, qname))
            return m->vecs[i];
    return NULL;
}

static Vec *add_vec(Model *m, const char *qname, const char *cname, int len, VecKind kind, Loc loc, void *owner)
{
    if (find_vec(m, qname))
        die_at(loc, "'%s' is already defined", qname);
    Vec *v = xalloc(sizeof *v);
    v->qname = qname;
    v->cname = cname;
    v->len = len;
    v->kind = kind;
    v->loc = loc;
    v->owner = owner;
    v->id = m->nvecs;
    PUSH(m->vecs, m->nvecs, v);
    return v;
}

/* ------------------------------------------------------------------ loop */

typedef struct {
    Model *m;
    int curlen;
    int readout, nc;
    int in_reduce;
    int in_init;
    int ival; /* during index evaluation */
} LCtx;

static int idx_var(void *vctx, const Expr *v, double *out)
{
    LCtx *c = vctx;
    if (v->k != EX_VAR)
        return 0;
    if (!strcmp(v->name, "i")) {
        *out = c->ival;
        return 1;
    }
    return model_const(c->m, v->name, out);
}

/* Evaluate an index expression for every element and return a load of
 * buf at that index: a constant, the loop variable, or an entry of a
 * generated table. All bounds are checked here, at compile time. */
static Expr *make_index(LCtx *c, const char *buf, const Expr *idx, int range, Loc loc, const char *what)
{
    int n = c->curlen < 1 ? 1 : c->curlen;
    int *tab = xalloc(sizeof(int) * (size_t)n);
    int all_same = 1, identity = 1;
    for (int i = 0; i < n; i++) {
        double v;
        c->ival = i;
        if (!ex_eval_with(idx, idx_var, c, &v))
            die_at(loc, "index of '%s' must depend only on i and constants", what);
        if (v != floor(v))
            die_at(loc, "index of '%s' is not an integer for i = %d (got %g)", what, i, v);
        if (v < 0 || v >= range)
            die_at(loc, "index of '%s' is out of range for i = %d: %g is not in [0, %d)", what, i, v, range);
        tab[i] = (int)v;
        if (tab[i] != tab[0])
            all_same = 0;
        if (tab[i] != i)
            identity = 0;
    }
    if (all_same)
        return ex_load_c(buf, tab[0]);
    if (identity)
        return ex_load(buf, "i");
    Model *m = c->m;
    for (int t = 0; t < m->nidxtabs; t++)
        if (m->idxtabs[t].n == n && !memcmp(m->idxtabs[t].v, tab, sizeof(int) * (size_t)n))
            return ex_load_tab(buf, xfmt("fz_ix%d", t), "i");
    IdxTab it = {tab, n};
    PUSH(m->idxtabs, m->nidxtabs, it);
    return ex_load_tab(buf, xfmt("fz_ix%d", m->nidxtabs - 1), "i");
}

static int reduce_kind(const Expr *v)
{
    if (v->k != EX_CALL)
        return 0;
    if (!strcmp(v->name, "sum")) return 1;
    if (!strcmp(v->name, "mean")) return 2;
    if (!strcmp(v->name, "max") && v->nargs == 1) return 3;
    if (!strcmp(v->name, "min") && v->nargs == 1) return 4;
    return 0;
}

/* Length an unresolved expression would naturally have: the length of the
 * vectors it uses element-wise. 0 when it uses none. */
static int natural_len(Model *m, const Expr *e)
{
    if (!e)
        return 0;
    if (e->k == EX_VAR) {
        Vec *v = find_vec(m, e->name);
        return v && v->len > 1 ? v->len : 0;
    }
    if (e->k == EX_INDEX || reduce_kind(e))
        return 0;
    int n = natural_len(m, e->a), b = natural_len(m, e->b);
    if (b > n)
        n = b;
    for (int i = 0; i < e->nargs; i++) {
        int a = natural_len(m, e->args[i]);
        if (a > n)
            n = a;
    }
    return n;
}

static int uses_i(const Expr *e)
{
    if (!e)
        return 0;
    if (e->k == EX_VAR)
        return !strcmp(e->name, "i");
    if (reduce_kind(e))
        return 0;
    if (uses_i(e->a) || uses_i(e->b))
        return 1;
    for (int i = 0; i < e->nargs; i++)
        if (uses_i(e->args[i]))
            return 1;
    return 0;
}

static int fix_len(Expr *e)
{
    if (!e)
        return 1;
    if (e->k == EX_NUM)
        return e->len = 1;
    if (e->k == EX_VAR || e->k == EX_LOAD || e->k == EX_SYM || e->k == EX_RAND)
        return e->len < 1 ? (e->len = 1) : e->len;
    if (e->reduce)
        return e->len = 1;
    int n = fix_len(e->a), b = fix_len(e->b);
    if (b > n)
        n = b;
    for (int i = 0; i < e->nargs; i++) {
        int a = fix_len(e->args[i]);
        if (a > n)
            n = a;
    }
    return e->len = n;
}

static Expr *loop_lookup(void *vctx, const Expr *v)
{
    LCtx *c = vctx;
    Model *m = c->m;
    double cv;
    int normal;
    if (v->k == EX_CALL) {
        if (is_rand_call(v, &normal)) {
            if (c->readout)
                die_at(v->loc, "%s() is not available in a readout expression", v->name);
            Expr *r = rand_expr("i", normal, !c->in_init);
            r->len = c->curlen;
            return r;
        }
        int red = reduce_kind(v);
        if (!red)
            return NULL;
        if (v->nargs != 1)
            die_at(v->loc, "%s() takes one vector argument", v->name);
        if (c->readout || c->in_init)
            die_at(v->loc, "%s() is not available here", v->name);
        if (c->in_reduce)
            die_at(v->loc, "nested reductions are not supported");
        int L = natural_len(m, v->args[0]);
        if (L == 0)
            die_at(v->loc, "cannot infer the length of the argument of %s(): use a vector element-wise", v->name);
        LCtx inner = *c;
        inner.curlen = L;
        inner.in_reduce = 1;
        Expr **args = xalloc(sizeof *args);
        args[0] = ex_simplify(ex_resolve(v->args[0], loop_lookup, &inner));
        fix_len(args[0]);
        Expr *r = ex_call(v->name, args, 1, v->loc);
        r->reduce = red;
        r->num = L;
        r->len = 1;
        return r;
    }
    if (v->k == EX_INDEX) {
        if (c->readout) {
            if (strcmp(v->name, "b"))
                die_at(v->loc, "a readout expression can only index the shot bits b[...]");
            Expr *r = make_index(c, "fz_b", v->b, c->nc, v->loc, "b");
            r->isint = 1;
            r->len = c->curlen;
            return r;
        }
        if (c->in_init)
            die_at(v->loc, "init expressions cannot read other vectors");
        Vec *vec = find_vec(m, v->name);
        if (!vec)
            die_at(v->loc, "unknown vector '%s'", v->name);
        Expr *r = make_index(c, vec->cname, v->b, vec->len, v->loc, v->name);
        r->isint = vec->isint;
        r->vec = vec;
        r->len = c->curlen;
        return r;
    }
    if (!strcmp(v->name, "i")) {
        Expr *r = ex_sym(SYM_IDX, "i");
        r->len = c->curlen;
        return r;
    }
    if (c->readout) {
        if (!strcmp(v->name, "b")) {
            if (c->curlen > c->nc)
                die_at(v->loc, "readout length %d exceeds the %d classical bits", c->curlen, c->nc);
            Expr *r = ex_load("fz_b", "i");
            r->isint = 1;
            r->len = c->curlen;
            return r;
        }
        if (!strcmp(v->name, "shots") || find_vec(m, v->name))
            die_at(v->loc, "a readout expression may only use b[...], i and constants");
    } else if (!c->in_init) {
        if (!strcmp(v->name, "k")) return ex_sym(SYM_K, NULL);
        if (!strcmp(v->name, "t")) return ex_sym(SYM_T, NULL);
        Vec *vec = find_vec(m, v->name);
        if (vec) {
            Expr *r;
            if (vec->len == 1)
                r = ex_load_c(vec->cname, 0);
            else if (vec->len == c->curlen)
                r = ex_load(vec->cname, "i");
            else
                die_at(v->loc, "length mismatch: '%s' has %d elements but this statement works on %d", v->name, vec->len,
                       c->curlen);
            r->isint = vec->isint;
            r->vec = vec;
            r->len = vec->len;
            return r;
        }
    }
    if (model_const(m, v->name, &cv))
        return ex_num(cv);
    return NULL;
}

static void add_unique(Vec ***arr, int *n, Vec *v)
{
    for (int i = 0; i < *n; i++)
        if ((*arr)[i] == v)
            return;
    PUSH(*arr, *n, v);
}

static void collect_reads(const Expr *e, LStmt *s)
{
    if (!e)
        return;
    if (e->k == EX_LOAD && e->vec)
        add_unique(&s->reads, &s->nreads, e->vec);
    collect_reads(e->a, s);
    collect_reads(e->b, s);
    for (int i = 0; i < e->nargs; i++)
        collect_reads(e->args[i], s);
}

static int reads_shifted(const Expr *e, const Vec *dst)
{
    if (!e)
        return 0;
    if (e->k == EX_LOAD && e->vec == dst && e->ixk != IX_VAR && dst->len > 1)
        return 1;
    if (e->reduce)
        return 0; /* hoisted: evaluated before the assignment loop */
    if (reads_shifted(e->a, dst) || reads_shifted(e->b, dst))
        return 1;
    for (int i = 0; i < e->nargs; i++)
        if (reads_shifted(e->args[i], dst))
            return 1;
    return 0;
}

/* Operation counts for the latency model: reductions run once over their own
 * length; the rest runs once per element. */
static int reduce_ops(const Expr *e)
{
    if (!e)
        return 0;
    if (e->reduce)
        return (int)e->num * (ex_opcount(e->args[0]) + 1);
    int n = reduce_ops(e->a) + reduce_ops(e->b);
    for (int i = 0; i < e->nargs; i++)
        n += reduce_ops(e->args[i]);
    return n;
}

static int reduce_excess(const Expr *e)
{
    if (!e)
        return 0;
    if (e->reduce)
        return ex_opcount(e) - 1;
    int n = reduce_excess(e->a) + reduce_excess(e->b);
    for (int i = 0; i < e->nargs; i++)
        n += reduce_excess(e->args[i]);
    return n;
}

static int elem_ops(const Expr *e) { return ex_opcount(e) - reduce_excess(e); }

static Circuit *find_circ(Model *m, const char *name)
{
    for (int i = 0; i < m->ncircs; i++)
        if (!strcmp(m->circs[i]->name, name))
            return m->circs[i];
    return NULL;
}

static Port *find_port(Model *m, const char *name)
{
    for (int i = 0; i < m->nports; i++)
        if (!strcmp(m->ports[i]->name, name))
            return m->ports[i];
    return NULL;
}

static int writable(const Vec *v) { return v->kind != VK_SPIKE && v->kind != VK_PORT_IN; }

static void analyze_lstmt(Model *m, LStmt *s)
{
    LCtx c = {m, 1, 0, 0, 0, 0, 0};
    s->dst_elem = -1;
    switch (s->k) {
    case LS_ASSIGN: {
        Expr *l = s->as.lhs;
        if (l->k != EX_VAR && l->k != EX_INDEX)
            die_at(s->loc, "the left-hand side of an assignment must be a vector or one of its elements");
        Vec *dst = find_vec(m, l->name);
        if (!dst)
            die_at(l->loc, "unknown vector '%s' (declare it with 'state', or use 'let')", l->name);
        if (!writable(dst))
            die_at(l->loc, "'%s' cannot be assigned", l->name);
        s->dst = dst;
        s->cop = s->as.cop;
        if (l->k == EX_INDEX) {
            long e = const_int(m, l->b, "element index on the left-hand side");
            if (e < 0 || e >= dst->len)
                die_at(l->loc, "element %ld is outside '%s' (length %d)", e, l->name, dst->len);
            s->dst_elem = (int)e;
            c.curlen = 1;
        } else
            c.curlen = dst->len;
        s->rhs_r = ex_simplify(ex_resolve(s->as.rhs, loop_lookup, &c));
        fix_len(s->rhs_r);
        s->needs_tmp = s->dst_elem < 0 && reads_shifted(s->rhs_r, dst);
        collect_reads(s->rhs_r, s);
        if (s->cop >= 0)
            add_unique(&s->reads, &s->nreads, dst);
        add_unique(&s->writes, &s->nwrites, dst);
        s->ops = c.curlen * (elem_ops(s->rhs_r) + 1) + reduce_ops(s->rhs_r);
        break;
    }
    case LS_LET: {
        check_name(s->name, s->loc, "let");
        int L = natural_len(m, s->rhs);
        if (L == 0 && uses_i(s->rhs))
            die_at(s->loc, "cannot infer the length of '%s': declare it with 'state %s[n] = 0;' and assign to it", s->name, s->name);
        c.curlen = L ? L : 1;
        s->rhs_r = ex_simplify(ex_resolve(s->rhs, loop_lookup, &c));
        fix_len(s->rhs_r);
        s->dst = add_vec(m, s->name, xfmt("L_%s", s->name), c.curlen, VK_LET, s->loc, NULL);
        s->cop = -1;
        collect_reads(s->rhs_r, s);
        add_unique(&s->writes, &s->nwrites, s->dst);
        s->ops = c.curlen * (elem_ops(s->rhs_r) + 1) + reduce_ops(s->rhs_r);
        break;
    }
    case LS_SAMPLE: {
        Circuit *q = find_circ(m, s->circ_name);
        if (!q)
            die_at(s->loc, "unknown circuit '%s'", s->circ_name);
        s->circ = q;
        long shots = const_int(m, s->shots_e, "shots");
        if (shots < 1 || shots > 1000000)
            die_at(s->shots_e->loc, "shots must be between 1 and 1000000");
        s->shots = (int)shots;
        if (s->shots > q->max_shots)
            q->max_shots = s->shots;
        int ne = 0, given = 0;
        s->slot_src = xalloc(sizeof *s->slot_src * (size_t)(q->nelems + 1));
        for (int pass = 0; pass < 2; pass++) {
            for (int a = 0; a < s->nargs; a++) {
                Expr *arg = s->args[a];
                if (arg->k != EX_VAR && arg->k != EX_INDEX)
                    die_at(arg->loc, "sample arguments must be vectors or single elements");
                Vec *v = find_vec(m, arg->name);
                if (!v)
                    die_at(arg->loc, "sample argument '%s' is not a vector", arg->name);
                if (v->isint)
                    die_at(arg->loc, "'%s' cannot be used as a circuit parameter", arg->name);
                int lo = 0, hi = v->len;
                if (arg->k == EX_INDEX) {
                    long e = const_int(m, arg->b, "sample argument index");
                    if (e < 0 || e >= v->len)
                        die_at(arg->loc, "element %ld is outside '%s' (length %d)", e, arg->name, v->len);
                    lo = (int)e, hi = lo + 1;
                }
                if (pass == 0) {
                    given += hi - lo;
                    continue;
                }
                for (int e = lo; e < hi; e++)
                    s->slot_src[ne++] = ex_load_c(v->cname, e);
                add_unique(&s->reads, &s->nreads, v);
            }
            if (pass == 0 && given != q->nelems)
                die_at(s->loc, "circuit '%s' takes %d parameter value%s but %d %s given", q->name, q->nelems, q->nelems == 1 ? "" : "s",
                       given, given == 1 ? "was" : "were");
        }
        if (q->nc == 0)
            die_at(s->loc, "circuit '%s' measures nothing", q->name);
        s->ro_len = xalloc(sizeof(int) * (size_t)s->nro);
        s->ro_r = xalloc(sizeof(Expr *) * (size_t)s->nro);
        s->ro_dst = xalloc(sizeof(Vec *) * (size_t)s->nro);
        int ro_ops = 0;
        for (int r = 0; r < s->nro; r++) {
            check_name(s->ro_name[r], s->loc, "sample result");
            s->ro_len[r] = q->nc;
            if (s->ro_len_e[r]) {
                long L = const_int(m, s->ro_len_e[r], "readout length");
                if (L < 1 || L > 1000000)
                    die_at(s->ro_len_e[r]->loc, "readout length must be between 1 and 1000000");
                s->ro_len[r] = (int)L;
            }
            LCtx rc = {m, s->ro_len[r], 1, q->nc, 0, 0, 0};
            if (s->ro_e[r])
                s->ro_r[r] = ex_simplify(ex_resolve(s->ro_e[r], loop_lookup, &rc));
            else {
                Loc none = {0};
                s->ro_r[r] = loop_lookup(&rc, ex_var("b", none));
            }
            fix_len(s->ro_r[r]);
            s->ro_dst[r] = add_vec(m, s->ro_name[r], xfmt("L_%s", s->ro_name[r]), s->ro_len[r], VK_LET, s->loc, NULL);
            add_unique(&s->writes, &s->nwrites, s->ro_dst[r]);
            ro_ops += s->ro_len[r] * (ex_opcount(s->ro_r[r]) + 2);
        }
        s->dst = s->ro_dst[0];
        s->sample_id = m->nsamples++;
        s->ops = q->nelems + q->nslots * 3 + 4;
        s->ops2 = s->shots * (q->nc * 2 + ro_ops) + 4;
        break;
    }
    case LS_STEP: {
        if (!m->ngroups)
            die_at(s->loc, "'step' needs at least one neuron group");
        if (s->nstep_names == 0) {
            for (int i = 0; i < m->ngroups; i++)
                PUSH(s->sg, s->nsg, m->groups[i]);
            for (int i = 0; i < m->nsyns; i++)
                PUSH(s->ss, s->nss, m->syns[i]);
        } else {
            for (int i = 0; i < s->nstep_names; i++) {
                NGroup *g = find_group(m, s->step_names[i]);
                SGroup *y = find_syn(m, s->step_names[i]);
                if (g)
                    PUSH(s->sg, s->nsg, g);
                else if (y)
                    PUSH(s->ss, s->nss, y);
                else
                    die_at(s->loc, "'%s' is neither a neuron group nor a synapse group", s->step_names[i]);
            }
            for (int i = 0; i < s->nss; i++) {
                int hp = 0, hq = 0;
                for (int j = 0; j < s->nsg; j++) {
                    hp |= s->sg[j] == s->ss[i]->pre;
                    hq |= s->sg[j] == s->ss[i]->post;
                }
                if (!hp || !hq)
                    die_at(s->loc, "synapses '%s' are stepped without both of their groups ('%s', '%s')", s->ss[i]->name,
                           s->ss[i]->pre->name, s->ss[i]->post->name);
            }
        }
        s->step_id = m->nsteps++;
        for (int i = 0; i < m->nvecs; i++) {
            Vec *v = m->vecs[i];
            int hit = 0;
            for (int j = 0; j < s->nsg; j++)
                hit |= v->owner == s->sg[j];
            for (int j = 0; j < s->nss; j++)
                hit |= v->owner == s->ss[j];
            if (hit) {
                add_unique(&s->reads, &s->nreads, v);
                add_unique(&s->writes, &s->nwrites, v);
            }
        }
        /* worst case: every neuron spikes, so every synapse runs both pathways */
        for (int j = 0; j < s->nsg; j++)
            s->ops += s->sg[j]->n * (s->sg[j]->ops_update + s->sg[j]->ops_thr + s->sg[j]->ops_reset + 2);
        for (int j = 0; j < s->nss; j++)
            s->ops += s->ss[j]->nsyn * (s->ss[j]->ops_pre + s->ss[j]->ops_post) + s->ss[j]->pre->n + s->ss[j]->post->n;
        break;
    }
    case LS_RECV:
    case LS_SEND: {
        Port *o = find_port(m, s->port_name);
        if (!o)
            die_at(s->loc, "unknown port '%s'", s->port_name);
        if ((s->k == LS_RECV) != (o->dir == 0))
            die_at(s->loc, "port '%s' is an %s port", o->name, o->dir ? "output" : "input");
        s->port = o;
        if (s->k == LS_RECV)
            add_unique(&s->writes, &s->nwrites, o->vec);
        else
            add_unique(&s->reads, &s->nreads, o->vec);
        s->ops = o->len * 2 + 4;
        break;
    }
    }
}

/* ------------------------------------------------------------------ main */

void analyze_model(Model *m)
{
    if ((m->ngroups || m->has_loop) && !m->has_dt)
        die("%s: 'dt = ...;' is required", m->file);
    check_name(m->name, (Loc){m->file, 1, 1}, "model");

    for (int i = 0; i < m->ngroups; i++) {
        for (int j = 0; j < i; j++)
            if (!strcmp(m->groups[i]->name, m->groups[j]->name))
                die_at(m->groups[i]->loc, "neuron group '%s' is defined twice", m->groups[i]->name);
        analyze_group(m, m->groups[i]);
    }
    for (int i = 0; i < m->nsyns; i++) {
        for (int j = 0; j < i; j++)
            if (!strcmp(m->syns[i]->name, m->syns[j]->name))
                die_at(m->syns[i]->loc, "synapse group '%s' is defined twice", m->syns[i]->name);
        analyze_syn(m, m->syns[i]);
    }
    for (int i = 0; i < m->ncircs; i++) {
        Circuit *c = m->circs[i];
        check_name(c->name, c->loc, "circuit");
        for (int j = 0; j < i; j++)
            if (!strcmp(c->name, m->circs[j]->name))
                die_at(c->loc, "circuit '%s' is defined twice", c->name);
        circuit_build(m, c);
    }

    /* vectors visible in the loop. States were pushed by the parser. */
    int nstate = m->nvecs;
    for (int i = 0; i < nstate; i++) {
        Vec *v = m->vecs[i];
        check_name(v->qname, v->loc, "state");
        for (int j = 0; j < i; j++)
            if (!strcmp(v->qname, m->vecs[j]->qname))
                die_at(v->loc, "state '%s' is defined twice", v->qname);
        if (find_group(m, v->qname) || find_syn(m, v->qname))
            die_at(v->loc, "'%s' is already the name of a group", v->qname);
        v->cname = xfmt("V_%s", v->qname);
        v->id = i;
        LCtx ic = {m, v->len, 0, 0, 0, 1, 0};
        v->init_r = ex_simplify(ex_resolve(v->init, loop_lookup, &ic));
    }
    for (int i = 0; i < m->ngroups; i++) {
        NGroup *g = m->groups[i];
        for (int j = 0; j < g->nvars; j++)
            add_vec(m, xfmt("%s.%s", g->name, g->vars[j].name), g->vars[j].cname, g->n, VK_GROUP, g->loc, g);
        Vec *sp = add_vec(m, xfmt("%s.spike", g->name), xfmt("G_%s__0spk", g->name), g->n, VK_SPIKE, g->loc, g);
        sp->isint = 1;
    }
    for (int i = 0; i < m->nsyns; i++) {
        SGroup *s = m->syns[i];
        for (int j = 0; j < s->nvars; j++)
            add_vec(m, xfmt("%s.%s", s->name, s->vars[j].name), s->vars[j].cname, s->nsyn, VK_SYN, s->loc, s);
    }
    for (int i = 0; i < m->nports; i++) {
        Port *o = m->ports[i];
        check_name(o->name, o->loc, "port");
        long n = const_int(m, o->len_e, "port length");
        if (n < 1 || n > 1000000)
            die_at(o->loc, "port '%s': length must be between 1 and 1000000", o->name);
        o->len = (int)n;
        if (o->is_bit && o->dir == 0)
            die_at(o->loc, "input ports carry f64 values in this version");
        o->vec = add_vec(m, o->name, xfmt("P_%s", o->name), o->len, o->dir ? VK_PORT_OUT : VK_PORT_IN, o->loc, o);
    }

    for (int i = 0; i < m->nloop; i++)
        analyze_lstmt(m, m->loop[i]);

    /* records */
    m->records = xalloc(sizeof *m->records * (size_t)(m->nrecords + 1));
    for (int i = 0; i < m->nrecords; i++) {
        Expr *e = m->record_e[i];
        if (e->k != EX_VAR)
            die_at(e->loc, "record takes whole vectors (for example G1.v)");
        Vec *v = find_vec(m, e->name);
        if (!v)
            die_at(e->loc, "unknown vector '%s' in record", e->name);
        m->records[i] = v;
    }
}
