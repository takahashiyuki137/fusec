/* fusec - static schedule of one tick under the (dummy) latency model.
 *
 * Every loop statement becomes one or two tasks on the home site. A sample
 * statement is split into SUBMIT and COLLECT so that host work that does not
 * need the result is placed under the remote wait, and so that samples on
 * different remote sites overlap. The order found here is the order the
 * generated code executes; it preserves the meaning of the source order
 * because any two tasks that touch the same vector keep their order.
 */
#include "model.h"

static int has_site(const Latency *L, const char *s)
{
    for (int i = 0; i < L->nsites; i++)
        if (!strcmp(L->sites[i], s))
            return 1;
    return 0;
}

static double link_lat(Model *m, const char *from, const char *to, Loc loc)
{
    const Latency *L = &m->lat;
    if (!from || !to || !strcmp(from, to))
        return 0;
    for (int i = 0; i < L->nlinks; i++)
        if (!strcmp(L->links[i].from, from) && !strcmp(L->links[i].to, to))
            return L->links[i].v;
    if (L->present)
        die_at(loc, "latency model has no link %s -> %s", from, to);
    return 0;
}

typedef struct {
    Model *m;
    int shots;
} CostCtx;

static int cost_var(void *vctx, const Expr *v, double *out)
{
    CostCtx *c = vctx;
    if (v->k != EX_VAR)
        return 0;
    if (!strcmp(v->name, "shots")) {
        *out = c->shots;
        return 1;
    }
    return model_const(c->m, v->name, out);
}

static double sample_cost(Model *m, LStmt *s)
{
    const Latency *L = &m->lat;
    for (int i = 0; i < L->nscost; i++)
        if (!strcmp(L->scost[i].circ, s->circ->name)) {
            CostCtx c = {m, s->shots};
            double v;
            if (!ex_eval_with(L->scost[i].e, cost_var, &c, &v))
                die_at(L->scost[i].loc, "sample cost must be a constant expression (it may use 'shots')");
            if (!(v >= 0))
                die_at(L->scost[i].loc, "sample cost must not be negative");
            return v;
        }
    if (L->present)
        warn_at(s->loc, "latency model has no 'cost sample %s'; assuming 0", s->circ->name);
    return 0;
}

static int inter(Vec **a, int na, Vec **b, int nb)
{
    for (int i = 0; i < na; i++)
        for (int j = 0; j < nb; j++)
            if (a[i] == b[j])
                return 1;
    return 0;
}

static void task_sets(const Task *t, Vec ***r, int *nr, Vec ***w, int *nw)
{
    *nr = *nw = 0;
    *r = *w = NULL;
    switch (t->k) {
    case TK_HOST:
        *r = t->st->reads, *nr = t->st->nreads, *w = t->st->writes, *nw = t->st->nwrites;
        break;
    case TK_SUBMIT:
    case TK_SEND:
        *r = t->st->reads, *nr = t->st->nreads;
        break;
    case TK_COLLECT:
    case TK_RECV:
        *w = t->st->writes, *nw = t->st->nwrites;
        break;
    }
}

static int conflict(const Task *a, const Task *b)
{
    Vec **ra, **wa, **rb, **wb;
    int nra, nwa, nrb, nwb;
    task_sets(a, &ra, &nra, &wa, &nwa);
    task_sets(b, &rb, &nrb, &wb, &nwb);
    if (inter(wa, nwa, rb, nrb) || inter(wa, nwa, wb, nwb) || inter(ra, nra, wb, nwb))
        return 1;
    /* one job in flight per circuit; keep the order of operations on a port */
    if (a->k == TK_COLLECT && b->k == TK_SUBMIT && a->st->circ == b->st->circ)
        return 1;
    if ((a->k == TK_RECV || a->k == TK_SEND) && (b->k == TK_RECV || b->k == TK_SEND) && a->st->port == b->st->port)
        return 1;
    return 0;
}

void schedule_model(Model *m)
{
    Latency *L = &m->lat;
    Schedule *S = &m->sched;
    if (!m->has_loop)
        return;
    if (!L->home)
        L->home = L->nsites ? L->sites[0] : "host";
    if (L->present) {
        if (!L->nsites)
            die("%s: the latency block declares no sites", m->file);
        if (!has_site(L, L->home))
            die("%s: home site '%s' is not declared", m->file, L->home);
        for (int i = 0; i < L->nlinks; i++)
            if (!has_site(L, L->links[i].from) || !has_site(L, L->links[i].to))
                die_at(L->links[i].loc, "link %s -> %s uses an undeclared site", L->links[i].from, L->links[i].to);
        for (int i = 0; i < L->nlinks; i++)
            if (!(L->links[i].v >= 0))
                die_at(L->links[i].loc, "link latency must not be negative");
        for (int i = 0; i < m->ncircs; i++)
            if (m->circs[i]->site && !has_site(L, m->circs[i]->site))
                die_at(m->circs[i]->loc, "circuit '%s' is placed on '%s', which is not a declared site", m->circs[i]->name,
                       m->circs[i]->site);
        for (int i = 0; i < m->nports; i++)
            if (!has_site(L, m->ports[i]->site))
                die_at(m->ports[i]->loc, "port '%s' refers to undeclared site '%s'", m->ports[i]->name, m->ports[i]->site);
        for (int i = 0; i < L->nscost; i++) {
            int ok = 0;
            for (int j = 0; j < m->ncircs; j++)
                ok |= !strcmp(m->circs[j]->name, L->scost[i].circ);
            if (!ok)
                die_at(L->scost[i].loc, "'cost sample %s': no such circuit", L->scost[i].circ);
        }
    }
    for (int i = 0; i < L->ndeadlines; i++) {
        int ok = 0;
        for (int j = 0; j < m->nports; j++)
            ok |= !strcmp(m->ports[j]->name, L->deadlines[i].port) && m->ports[j]->dir == 1;
        if (!ok)
            die_at(L->deadlines[i].loc, "deadline refers to '%s', which is not an output port", L->deadlines[i].port);
    }
    if (!L->op_cost_set)
        L->op_cost = 1e-9;

    /* tasks, in source order */
    Task *T = NULL;
    int n = 0;
    for (int i = 0; i < m->nloop; i++) {
        LStmt *s = m->loop[i];
        Task t = {0};
        t.st = s;
        switch (s->k) {
        case LS_ASSIGN:
        case LS_LET:
        case LS_STEP:
            t.k = TK_HOST;
            t.dur = s->ops * L->op_cost;
            if (s->k == LS_STEP)
                t.label = xstrdup("step");
            else
                t.label = xfmt("%s%s = ...", s->dst->qname, s->dst_elem >= 0 ? xfmt("[%d]", s->dst_elem) : "");
            PUSH(T, n, t);
            break;
        case LS_SAMPLE: {
            const char *site = s->circ->site;
            t.k = TK_SUBMIT;
            t.dur = s->ops * L->op_cost;
            t.link_out = link_lat(m, L->home, site, s->loc);
            t.link_back = link_lat(m, site, L->home, s->loc);
            t.remote_end = sample_cost(m, s); /* holds the duration until scheduled */
            t.label = xfmt("submit %s (%d shot%s)", s->circ->name, s->shots, s->shots == 1 ? "" : "s");
            PUSH(T, n, t);
            Task c = {0};
            c.st = s;
            c.k = TK_COLLECT;
            c.dur = s->ops2 * L->op_cost;
            c.label = xfmt("collect %s -> %s", s->circ->name, s->ro_name[0]);
            for (int r = 1; r < s->nro; r++)
                c.label = xfmt("%s, %s", c.label, s->ro_name[r]);
            PUSH(T, n, c);
            break;
        }
        case LS_RECV:
            t.k = TK_RECV;
            t.dur = s->ops * L->op_cost;
            t.release = link_lat(m, s->port->site, L->home, s->loc);
            t.label = xfmt("recv %s", s->port->name);
            PUSH(T, n, t);
            break;
        case LS_SEND:
            t.k = TK_SEND;
            t.dur = s->ops * L->op_cost;
            t.link_out = link_lat(m, L->home, s->port->site, s->loc);
            t.label = xfmt("send %s", s->port->name);
            PUSH(T, n, t);
            break;
        }
    }
    for (int b = 0; b < n; b++)
        for (int a = 0; a < b; a++)
            if ((T[a].st == T[b].st && T[a].k == TK_SUBMIT && T[b].k == TK_COLLECT) || conflict(&T[a], &T[b]))
                PUSH(T[b].preds, T[b].npreds, a);

    /* greedy list scheduling on the home site; remote sites are serial too */
    double host = 0, *site_free = xalloc(sizeof(double) * (size_t)(L->nsites + 1));
    S->order = xalloc(sizeof(int) * (size_t)(n + 1));
    for (int done = 0; done < n; done++) {
        int best = -1;
        double best_est = 0;
        for (int i = 0; i < n; i++) {
            if (T[i].done)
                continue;
            int ready = 1;
            for (int p = 0; p < T[i].npreds; p++)
                ready &= T[T[i].preds[p]].done;
            if (!ready)
                continue;
            double rel = T[i].release;
            if (T[i].k == TK_COLLECT)
                rel = T[i - 1].remote_end + T[i - 1].link_back;
            double est = rel > host ? rel : host;
            if (best < 0 || est < best_est - 1e-15) {
                best = i;
                best_est = est;
            }
        }
        Task *t = &T[best];
        if (best_est > host)
            S->host_wait += best_est - host;
        t->start = best_est;
        t->end = t->start + t->dur;
        S->host_busy += t->dur;
        host = t->end;
        t->done = 1;
        S->order[done] = best;
        if (t->k == TK_SUBMIT) {
            double cost = t->remote_end, arrive = t->end + t->link_out;
            int si = -1;
            for (int i = 0; i < L->nsites; i++)
                if (t->st->circ->site && !strcmp(L->sites[i], t->st->circ->site))
                    si = i;
            double rs = arrive;
            if (si >= 0 && site_free[si] > rs)
                rs = site_free[si];
            t->remote_start = rs;
            t->remote_end = rs + cost;
            if (si >= 0)
                site_free[si] = t->remote_end;
        } else if (t->k == TK_SEND)
            t->arrival = t->end + t->link_out;
        if (t->end > S->makespan)
            S->makespan = t->end;
        if (t->k == TK_SEND && t->arrival > S->makespan)
            S->makespan = t->arrival;
    }
    S->tasks = T;
    S->ntasks = n;
    S->budget_ok = !L->has_budget || S->makespan + L->margin <= L->budget * (1 + 1e-12);
    S->deadlines_ok = 1;
    for (int d = 0; d < L->ndeadlines; d++)
        for (int i = 0; i < n; i++)
            if (T[i].k == TK_SEND && !strcmp(T[i].st->port->name, L->deadlines[d].port) && T[i].arrival > L->deadlines[d].v * (1 + 1e-12))
                S->deadlines_ok = 0;
}

static const char *us(double sec) { return xfmt("%.3f", sec * 1e6); }

void print_schedule(FILE *f, Model *m)
{
    const Latency *L = &m->lat;
    const Schedule *S = &m->sched;
    if (!m->has_loop)
        return;
    fprintf(f, "schedule of one tick (home site '%s'%s)\n", L->home,
            L->present ? ", latency model from the source file" : ", no latency block: remote and link costs are 0");
    fprintf(f, "  %-3s %12s %12s  %s\n", "#", "start [us]", "end [us]", "task");
    for (int k = 0; k < S->ntasks; k++) {
        const Task *t = &S->tasks[S->order[k]];
        fprintf(f, "  %-3d %12s %12s  %s", k, us(t->start), us(t->end), t->label);
        if (t->k == TK_SUBMIT)
            fprintf(f, "   [%s: %s .. %s, result at home %s]", t->st->circ->site ? t->st->circ->site : "local", us(t->remote_start),
                    us(t->remote_end), us(t->remote_end + t->link_back));
        if (t->k == TK_RECV && t->release > 0)
            fprintf(f, "   [data arrives %s]", us(t->release));
        if (t->k == TK_SEND)
            fprintf(f, "   [arrives at %s %s]", t->st->port->site, us(t->arrival));
        int jumped = 0;
        for (int k2 = k + 1; k2 < S->ntasks; k2++)
            jumped |= S->order[k2] < S->order[k];
        if (jumped)
            fprintf(f, "   (runs earlier than in the source)");
        fputc('\n', f);
    }
    fprintf(f, "  host compute %s us (op cost %s%.3g ns x static worst-case operation counts), host idle %s us\n", us(S->host_busy),
            L->op_cost_set ? "" : "default ", L->op_cost * 1e9, us(S->host_wait));
    fprintf(f, "  tick latency %s us", us(S->makespan));
    if (L->margin > 0)
        fprintf(f, " + margin %s us", us(L->margin));
    if (L->has_budget) {
        double slack = L->budget - S->makespan - L->margin;
        fprintf(f, "  vs budget %s us : %s (slack %s us)\n", us(L->budget), S->budget_ok ? "OK" : "OVER BUDGET", us(slack));
    } else
        fprintf(f, "  (no budget declared)\n");
    for (int d = 0; d < L->ndeadlines; d++)
        for (int i = 0; i < S->ntasks; i++) {
            const Task *t = &S->tasks[i];
            if (t->k == TK_SEND && !strcmp(t->st->port->name, L->deadlines[d].port))
                fprintf(f, "  deadline %s: arrives %s us vs %s us : %s\n", L->deadlines[d].port, us(t->arrival), us(L->deadlines[d].v),
                        t->arrival <= L->deadlines[d].v * (1 + 1e-12) ? "OK" : "MISSED");
        }
}
