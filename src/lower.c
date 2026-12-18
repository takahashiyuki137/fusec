/* fusec - lowering: Model + schedule -> fusion IR.
 *
 * Everything the generated program does per tick, and at initialisation, is
 * expressed here as buffers, blocks and tasks (see model.h). The C emitter,
 * the JSON writer and the report read only the result. Neuron and synapse
 * semantics (Brian2's slot order, refractoriness, event-driven variables,
 * delays) are spelled out as ordinary blocks, so a consumer of the IR needs
 * no knowledge of them.
 */
#include "model.h"

static IR *g_ir;
static Model *g_m;
static int g_red;

#define NEVER_D (-2305843009213693952.0)

IRBuf *ir_find_buf(IR *ir, const char *name)
{
    for (int i = 0; i < ir->nbufs; i++)
        if (!strcmp(ir->bufs[i].name, name))
            return &ir->bufs[i];
    return NULL;
}

static void add_buf(const char *name, const char *qname, BufType ty, BufRole role, int len, const char *note)
{
    if (ir_find_buf(g_ir, name))
        die("internal: buffer '%s' is defined twice", name);
    IRBuf b = {name, qname, ty, role, len > 0 ? len : 1, NULL, 0, note};
    PUSH(g_ir->bufs, g_ir->nbufs, b);
}

static void add_table(const char *name, const int *v, int n, const char *note)
{
    add_buf(name, NULL, BT_I32, BR_TABLE, n, note);
    int *copy = xalloc(sizeof(int) * (size_t)(n > 0 ? n : 1));
    if (n > 0)
        memcpy(copy, v, sizeof(int) * (size_t)n);
    g_ir->bufs[g_ir->nbufs - 1].idata = copy;
}

static BufType buf_type(const char *name)
{
    IRBuf *b = ir_find_buf(g_ir, name);
    if (!b)
        die("internal: unknown buffer '%s'", name);
    return b->ty;
}

/* ------------------------------------------------------------- builders */

static IRBlock blk(IRBlockKind k, const char *note, const char *var, int n)
{
    IRBlock b;
    memset(&b, 0, sizeof b);
    b.k = k;
    b.note = note;
    b.var = var;
    b.n = n;
    return b;
}

static void b_local(IRBlock *b, const char *name, Expr *rhs)
{
    IRStmt s;
    memset(&s, 0, sizeof s);
    s.k = ST_LOCAL;
    s.local = name;
    s.rhs = rhs;
    s.cop = -1;
    PUSH(b->st, b->nst, s);
}

static void b_store(IRBlock *b, Expr *dst, Expr *rhs, int cop, Expr *guard)
{
    IRStmt s;
    memset(&s, 0, sizeof s);
    s.k = ST_STORE;
    s.dst = dst;
    s.ty = buf_type(dst->name);
    s.rhs = rhs;
    s.cop = cop;
    s.guard = guard;
    PUSH(b->st, b->nst, s);
}

static void b_assigns(IRBlock *b, Assigns as)
{
    for (int i = 0; i < as.n; i++)
        b_store(b, as.v[i].lhs, as.v[i].rhs, as.v[i].cop, as.v[i].lhs->guard);
}

static Expr *local(const char *name) { return ex_sym(SYM_LOCAL, name); }

static Expr *iload(const char *buf, const char *var)
{
    Expr *e = ex_load(buf, var);
    e->isint = 1;
    return e;
}

static Expr *bin(Op op, Expr *a, Expr *b)
{
    Loc none = {0};
    return ex_bin(op, a, b, none);
}

static void f_push(IRFunc *f, IRBlock b) { PUSH(f->b, f->nb, b); }

/* ---------------------------------------------------------------- buffers */

static void lower_buffers(Model *m)
{
    for (int i = 0; i < m->ngroups; i++) {
        NGroup *g = m->groups[i];
        for (int j = 0; j < g->nvars; j++)
            add_buf(g->vars[j].cname, xfmt("%s.%s", g->name, g->vars[j].name), BT_F64, BR_STATE, g->n, NULL);
        add_buf(xfmt("G_%s__0spk", g->name), xfmt("%s.spike", g->name), BT_U8, BR_STATE, g->n, "1 where the element fired in this tick");
        add_buf(xfmt("G_%s__0nr", g->name), NULL, BT_U8, BR_STATE, g->n, "not refractory");
        add_buf(xfmt("G_%s__0ls", g->name), NULL, BT_I64, BR_STATE, g->n, "tick of the last event");
        if (g->hist)
            add_buf(xfmt("G_%s__0sph", g->name), NULL, BT_U8, BR_STATE, g->hist * g->n, "event flags of the last ticks, one row per tick");
    }
    for (int i = 0; i < m->nsyns; i++) {
        SGroup *s = m->syns[i];
        add_table(xfmt("S_%s__0pre", s->name), s->spre, s->nsyn, "connection -> source element");
        add_table(xfmt("S_%s__0post", s->name), s->spost, s->nsyn, "connection -> target element");
        add_table(xfmt("S_%s__0prestart", s->name), s->pre_start, s->pre->n + 1, "connections of a source element: [start[e], start[e+1])");
        add_table(xfmt("S_%s__0poststart", s->name), s->post_start, s->post->n + 1, "positions in postlist of a target element");
        add_table(xfmt("S_%s__0postlist", s->name), s->post_list, s->nsyn, "connection indices grouped by target element");
        for (int j = 0; j < s->nvars; j++) {
            add_buf(s->vars[j].cname, xfmt("%s.%s", s->name, s->vars[j].name), BT_F64, BR_STATE, s->nsyn, NULL);
            if (s->vars[j].tab_n)
                add_buf(s->vars[j].tab_name, NULL, BT_F64, BR_TABLE, s->vars[j].tab_n, "exp(b * n * dt), filled at init");
        }
        if (s->has_ed)
            add_buf(xfmt("S_%s__0lu", s->name), NULL, BT_I64, BR_STATE, s->nsyn, "tick of the last update");
    }
    for (int i = 0; i < m->nvecs; i++) {
        Vec *v = m->vecs[i];
        if (v->kind == VK_STATE || v->kind == VK_LET || v->kind == VK_PORT_IN || v->kind == VK_PORT_OUT)
            add_buf(v->cname, v->qname, BT_F64, BR_STATE, v->len, v->kind == VK_PORT_IN ? "input port" : v->kind == VK_PORT_OUT ? "output port" : NULL);
    }
    for (int i = 0; i < m->nidxtabs; i++)
        add_table(xfmt("fz_ix%d", i), m->idxtabs[i].v, m->idxtabs[i].n, "index table generated from a source index expression");
    for (int i = 0; i < m->nloop; i++) {
        LStmt *s = m->loop[i];
        if ((s->k == LS_ASSIGN || s->k == LS_LET) && s->needs_tmp)
            add_buf(xfmt("fz_tmp%d", s->idx), NULL, BT_F64, BR_SCRATCH, s->dst->len, NULL);
        if (s->k == LS_SAMPLE) {
            add_buf(xfmt("fz_sl%d", s->sample_id), NULL, BT_F64, BR_SCRATCH, s->circ->nslots, "parameter slots of this sample");
            add_buf(xfmt("fz_w%d", s->sample_id), NULL, BT_U64, BR_SCRATCH, s->shots * ((s->circ->nc + 63) / 64), "shot results");
        }
        if (s->k == LS_SEND && s->port->is_bit)
            add_buf(xfmt("fz_pw%d", s->idx), NULL, BT_U64, BR_SCRATCH, (s->port->len + 63) / 64, NULL);
    }
    /* state checksum: the vectors visible in the loop, except input ports */
    for (int i = 0; i < m->nvecs; i++)
        if (m->vecs[i]->kind != VK_PORT_IN)
            PUSH(g_ir->cks, g_ir->ncks, m->vecs[i]->cname);
    for (int i = 0; i < m->nrecords; i++) {
        int a = g_ir->nrec, b = g_ir->nrec;
        PUSH(g_ir->rec_name, a, m->records[i]->cname);
        PUSH(g_ir->rec_qname, b, m->records[i]->qname);
        PUSH(g_ir->rec_len, g_ir->nrec, m->records[i]->len);
    }
}

/* ------------------------------------------------------------------- init */

static void lower_init(Model *m)
{
    IRFunc *f = &g_ir->init;
    f->name = "init";
    for (int i = 0; i < m->ngroups; i++) {
        NGroup *g = m->groups[i];
        IRBlock b = blk(BK_MAP, xfmt("%s: clear", g->name), "i", g->n);
        for (int j = 0; j < g->nvars; j++)
            b_store(&b, ex_load(g->vars[j].cname, "i"), ex_num(0), -1, NULL);
        b_store(&b, ex_load(xfmt("G_%s__0spk", g->name), "i"), ex_num(0), -1, NULL);
        b_store(&b, ex_load(xfmt("G_%s__0nr", g->name), "i"), ex_num(1), -1, NULL);
        b_store(&b, ex_load(xfmt("G_%s__0ls", g->name), "i"), ex_num(NEVER_D), -1, NULL);
        f_push(f, b);
        if (g->hist) {
            IRBlock h = blk(BK_MAP, xfmt("%s: clear event history", g->name), "n", g->hist * g->n);
            b_store(&h, ex_load(xfmt("G_%s__0sph", g->name), "n"), ex_num(0), -1, NULL);
            f_push(f, h);
        }
        for (int j = 0; j < g->init_r.n; j++) {
            IRBlock a = blk(BK_MAP, xfmt("%s: init", g->name), "i", g->n);
            Assigns one = {&g->init_r.v[j], 1};
            b_assigns(&a, one);
            f_push(f, a);
        }
    }
    for (int i = 0; i < m->nsyns; i++) {
        SGroup *s = m->syns[i];
        IRBlock b = blk(BK_MAP, xfmt("%s: clear", s->name), "s", s->nsyn);
        for (int j = 0; j < s->nvars; j++)
            b_store(&b, ex_load(s->vars[j].cname, "s"), ex_num(0), -1, NULL);
        if (s->has_ed)
            b_store(&b, ex_load(xfmt("S_%s__0lu", s->name), "s"), ex_num(0), -1, NULL);
        f_push(f, b);
        for (int j = 0; j < s->nvars; j++)
            if (s->vars[j].tab_n) {
                IRBlock t = blk(BK_MAP, xfmt("%s.%s: decay factors", s->name, s->vars[j].name), "n", s->vars[j].tab_n);
                b_store(&t, ex_load(s->vars[j].tab_name, "n"),
                        ex_call1("exp", bin(OP_MUL, ex_num(s->vars[j].tab_b), bin(OP_MUL, ex_sym(SYM_IDX, "n"), ex_num(m->dt)))), -1, NULL);
                f_push(f, t);
            }
        for (int j = 0; j < s->init_r.n; j++) {
            IRBlock a = blk(BK_MAP, xfmt("%s: init", s->name), "s", s->nsyn);
            a.xvar[0] = "ipre", a.xtab[0] = xfmt("S_%s__0pre", s->name);
            a.xvar[1] = "ipost", a.xtab[1] = xfmt("S_%s__0post", s->name);
            Assigns one = {&s->init_r.v[j], 1};
            b_assigns(&a, one);
            f_push(f, a);
        }
    }
    for (int i = 0; i < m->nvecs; i++) {
        Vec *v = m->vecs[i];
        if (v->kind == VK_STATE) {
            IRBlock b = blk(BK_MAP, xfmt("state %s", v->qname), "i", v->len);
            b_store(&b, ex_load(v->cname, "i"), v->init_r, -1, NULL);
            f_push(f, b);
        } else if (v->kind == VK_LET || v->kind == VK_PORT_IN || v->kind == VK_PORT_OUT) {
            IRBlock b = blk(BK_MAP, xfmt("clear %s", v->qname), "i", v->len);
            b_store(&b, ex_load(v->cname, "i"), ex_num(0), -1, NULL);
            f_push(f, b);
        }
    }
}

/* ------------------------------------------------------------------- step */

/* row of the event history that holds tick (k - delay) */
static Expr *hist_index(NGroup *g, int delay, const char *var)
{
    Expr *row = ex_call2("mod", delay ? bin(OP_SUB, ex_sym(SYM_K, NULL), ex_num(delay)) : ex_sym(SYM_K, NULL), ex_num(g->hist));
    return bin(OP_ADD, bin(OP_MUL, row, ex_num(g->n)), ex_sym(SYM_IDX, var));
}

static void lower_pathway(Model *m, IRFunc *f, SGroup *s, int pre)
{
    Assigns as = pre ? s->on_pre_r : s->on_post_r;
    if (!as.n)
        return;
    NGroup *src = pre ? s->pre : s->post;
    const int delay = s->delay[pre ? 0 : 1];
    IRBlock b = blk(BK_EVENTS, xfmt("%s: %s pathway%s", s->name, pre ? "pre" : "post", delay ? xfmt(", delayed by %d tick(s)", delay) : ""),
                    pre ? "ipre" : "ipost", src->n);
    if (delay) {
        b.econd = ex_load_e(xfmt("G_%s__0sph", src->name), hist_index(src, delay, b.var));
        b.econd->isint = 1;
    } else
        b.econd = iload(xfmt("G_%s__0spk", src->name), b.var);
    b.start = xfmt("S_%s__0%sstart", s->name, pre ? "pre" : "post");
    b.list = pre ? NULL : xfmt("S_%s__0postlist", s->name);
    b.otab = xfmt("S_%s__0%s", s->name, pre ? "post" : "pre");
    b.ovar = pre ? "ipost" : "ipre";
    if (s->has_ed) {
        /* analytic update of event-driven variables from lastupdate to now */
        b_local(&b, "fz_n", ex_call1("%elapsed", iload(xfmt("S_%s__0lu", s->name), "s")));
        b_local(&b, "fz_el", bin(OP_MUL, local("fz_n"), ex_num(m->dt)));
        for (int j = 0; j < s->nvars; j++)
            if (s->vars[j].tab_n)
                b_local(&b, xfmt("fz_d%d", j),
                        ex_load_e(s->vars[j].tab_name, ex_call2("min", local("fz_n"), ex_num(s->vars[j].tab_n - 1))));
        int n = 0;
        for (int j = 0; j < s->nvars; j++)
            if (s->vars[j].event_driven)
                b_local(&b, xfmt("fz_e%d", n++), s->vars[j].upd);
        n = 0;
        for (int j = 0; j < s->nvars; j++)
            if (s->vars[j].event_driven)
                b_store(&b, ex_load(s->vars[j].cname, "s"), local(xfmt("fz_e%d", n++)), -1, NULL);
    }
    b_assigns(&b, as);
    if (s->has_ed)
        b_store(&b, ex_load(xfmt("S_%s__0lu", s->name), "s"), ex_sym(SYM_K, NULL), -1, NULL);
    f_push(f, b);
}

/* Brian2 slot order: state update, thresholds, synapses (pre, then post), resets. */
static void lower_step(Model *m, LStmt *st)
{
    IRFunc f = {xfmt("step%d", st->step_id), NULL, 0};
    for (int gi = 0; gi < st->nsg; gi++) {
        NGroup *g = st->sg[gi];
        int any = g->has_ref;
        for (int j = 0; j < g->nvars; j++)
            any |= g->vars[j].is_diff;
        if (!any)
            continue;
        IRBlock b = blk(BK_MAP, xfmt("%s: state update", g->name), "i", g->n);
        if (g->has_ref) {
            b_local(&b, "fz_nr", ex_call2("%since_ge", iload(xfmt("G_%s__0ls", g->name), "i"), ex_num((double)g->ref_steps)));
            b_store(&b, ex_load(xfmt("G_%s__0nr", g->name), "i"), local("fz_nr"), -1, NULL);
        }
        for (int j = 0; j < g->nvars; j++)
            if (g->vars[j].is_diff) {
                Expr *v = g->upd[j];
                if (g->upd_unless[j])
                    v = ex_call3("ifelse", local("fz_nr"), v, ex_load(g->vars[j].cname, "i"));
                b_local(&b, xfmt("fz_n%d", j), v);
                b.st[b.nst - 1].note = g->upd_method[j];
            }
        for (int j = 0; j < g->nvars; j++)
            if (g->vars[j].is_diff)
                b_store(&b, ex_load(g->vars[j].cname, "i"), local(xfmt("fz_n%d", j)), -1, NULL);
        f_push(&f, b);
    }
    for (int gi = 0; gi < st->nsg; gi++) {
        NGroup *g = st->sg[gi];
        if (!g->thr)
            continue;
        IRBlock b = blk(BK_MAP, xfmt("%s: threshold", g->name), "i", g->n);
        Expr *cond = g->thr;
        if (g->has_ref)
            cond = bin(OP_AND, cond, iload(xfmt("G_%s__0nr", g->name), "i"));
        b_local(&b, "fz_sp", bin(OP_OR, ex_sym(SYM_STRESS, NULL), cond));
        b_store(&b, ex_load(xfmt("G_%s__0spk", g->name), "i"), local("fz_sp"), -1, NULL);
        b_store(&b, ex_load(xfmt("G_%s__0ls", g->name), "i"), ex_sym(SYM_K, NULL), -1, local("fz_sp"));
        if (g->has_ref)
            b_store(&b, ex_load(xfmt("G_%s__0nr", g->name), "i"), ex_num(0), -1, local("fz_sp"));
        if (g->hist)
            b_store(&b, ex_load_e(xfmt("G_%s__0sph", g->name), hist_index(g, 0, "i")), local("fz_sp"), -1, NULL);
        f_push(&f, b);
    }
    for (int si = 0; si < st->nss; si++)
        lower_pathway(m, &f, st->ss[si], 1);
    for (int si = 0; si < st->nss; si++)
        lower_pathway(m, &f, st->ss[si], 0);
    for (int gi = 0; gi < st->nsg; gi++) {
        NGroup *g = st->sg[gi];
        if (!g->thr || !g->reset_r.n)
            continue;
        IRBlock b = blk(BK_MAP, xfmt("%s: reset", g->name), "i", g->n);
        b.filter = iload(xfmt("G_%s__0spk", g->name), "i");
        b_assigns(&b, g->reset_r);
        f_push(&f, b);
    }
    PUSH(g_ir->steps, g_ir->nsteps, f);
}

/* ------------------------------------------------------------------- tick */

/* Replace reductions by locals computed in fold blocks placed before the use. */
static Expr *hoist(IRTask *t, const Expr *e)
{
    if (!e)
        return NULL;
    if (e->reduce) {
        const char *acc = xfmt("fz_r%d", g_red++);
        IRBlock b = blk(BK_FOLD, NULL, "i", (int)e->num);
        b.acc = acc;
        b.fold = e->reduce;
        b.fexpr = e->args[0];
        PUSH(t->b, t->nb, b);
        return local(acc);
    }
    Expr *c = xalloc(sizeof *c);
    *c = *e;
    c->a = hoist(t, e->a);
    c->b = hoist(t, e->b);
    if (e->nargs) {
        c->args = xalloc(sizeof *c->args * (size_t)e->nargs);
        for (int i = 0; i < e->nargs; i++)
            c->args[i] = hoist(t, e->args[i]);
    }
    return c;
}

static void lower_assign(IRTask *t, LStmt *s)
{
    Vec *d = s->dst;
    Expr *rhs = hoist(t, s->rhs_r);
    if (s->dst_elem >= 0) {
        IRBlock b = blk(BK_MAP, NULL, "i", 1);
        b_store(&b, ex_load_c(d->cname, s->dst_elem), rhs, s->cop, NULL);
        PUSH(t->b, t->nb, b);
        return;
    }
    IRBlock b = blk(BK_MAP, NULL, "i", d->len);
    if (s->needs_tmp) {
        /* the right-hand side reads other elements of the destination: compute into a temporary first */
        const char *tmp = xfmt("fz_tmp%d", s->idx);
        b_store(&b, ex_load(tmp, "i"), s->cop >= 0 ? bin((Op)s->cop, ex_load(d->cname, "i"), rhs) : rhs, -1, NULL);
        PUSH(t->b, t->nb, b);
        IRBlock c = blk(BK_MAP, NULL, "i", d->len);
        b_store(&c, ex_load(d->cname, "i"), ex_load(tmp, "i"), -1, NULL);
        PUSH(t->b, t->nb, c);
        return;
    }
    b_store(&b, ex_load(d->cname, "i"), rhs, s->cop, NULL);
    PUSH(t->b, t->nb, b);
}

static void lower_submit(IRTask *t, LStmt *s)
{
    Circuit *c = s->circ;
    t->circ = c->id;
    t->sample_id = s->sample_id;
    t->shots = s->shots;
    t->slots = xfmt("fz_sl%d", s->sample_id);
    t->nslots = c->nslots;
    IRBlock b = blk(BK_MAP, "parameter slots: affine in the circuit inputs", "i", 1);
    if (c->nslots == 0)
        b_store(&b, ex_load_c(t->slots, 0), ex_num(0), -1, NULL);
    for (int k = 0; k < c->nslots; k++) {
        const Affine *a = &c->slots[k];
        Expr *e = ex_num(a->c);
        for (int j = 0; j < a->nt; j++) {
            Expr *term = s->slot_src[a->elem[j]];
            if (a->a[j] != 1.0)
                term = bin(OP_MUL, ex_num(a->a[j]), term);
            e = bin(OP_ADD, e, term);
        }
        b_store(&b, ex_load_c(t->slots, k), e, -1, NULL);
    }
    PUSH(t->b, t->nb, b);
}

static void lower_tick(Model *m)
{
    const Schedule *S = &m->sched;
    for (int o = 0; o < S->ntasks; o++) {
        const Task *st = &S->tasks[S->order[o]];
        LStmt *s = st->st;
        IRTask t;
        memset(&t, 0, sizeof t);
        t.label = st->label;
        t.loc = s->loc;
        t.start = st->start;
        t.end = st->end;
        switch (st->k) {
        case TK_HOST:
            if (s->k == LS_STEP) {
                t.k = TA_STEP;
                t.step_id = s->step_id;
            } else {
                t.k = TA_BLOCKS;
                lower_assign(&t, s);
            }
            break;
        case TK_SUBMIT:
            t.k = TA_SUBMIT;
            lower_submit(&t, s);
            break;
        case TK_COLLECT:
            t.k = TA_COLLECT;
            t.circ = s->circ->id;
            t.sample_id = s->sample_id;
            t.shots = s->shots;
            t.words = xfmt("fz_w%d", s->sample_id);
            t.W = (s->circ->nc + 63) / 64;
            t.nc = s->circ->nc;
            for (int r = 0; r < s->nro; r++) {
                IRReadout ro = {s->ro_dst[r]->cname, s->ro_len[r], s->ro_r[r]};
                PUSH(t.ro, t.nro, ro);
            }
            break;
        case TK_RECV:
        case TK_SEND:
            t.k = st->k == TK_RECV ? TA_RECV : TA_SEND;
            t.port = s->port->id;
            t.plen = s->port->len;
            t.is_bit = s->port->is_bit;
            t.pbuf = s->port->vec->cname;
            t.pwords = t.is_bit ? xfmt("fz_pw%d", s->idx) : NULL;
            break;
        }
        PUSH(g_ir->tasks, g_ir->ntasks, t);
    }
}

void lower_model(Model *m)
{
    g_ir = xalloc(sizeof *g_ir);
    g_m = m;
    g_red = 0;
    m->ir = g_ir;
    g_ir->uses_tick_rand = g_uses_tick_rand;
    lower_buffers(m);
    lower_init(m);
    for (int i = 0; i < m->nloop; i++)
        if (m->loop[i]->k == LS_STEP)
            lower_step(m, m->loop[i]);
    lower_tick(m);
}
