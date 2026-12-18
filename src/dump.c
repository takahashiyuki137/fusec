/* fusec - textual IR listing and the human-readable report. */
#include "model.h"

static const char *cop_text(int op)
{
    switch (op) {
    case OP_ADD: return "+=";
    case OP_SUB: return "-=";
    case OP_MUL: return "*=";
    case OP_DIV: return "/=";
    default: return "=";
    }
}

static const char *type_name(BufType t)
{
    switch (t) {
    case BT_F64: return "f64";
    case BT_I64: return "i64";
    case BT_U8: return "u8";
    case BT_U64: return "u64";
    case BT_I32: return "i32";
    }
    return "?";
}

static int type_size(BufType t) { return t == BT_U8 ? 1 : t == BT_I32 ? 4 : 8; }

static void dump_stmt(FILE *f, const IRStmt *s, const char *ind)
{
    if (s->k == ST_LOCAL) {
        fprintf(f, "%slocal %s = %s%s\n", ind, s->local, ex_str(s->rhs), s->note ? xfmt("    ; %s", s->note) : "");
        return;
    }
    fprintf(f, "%s%s %s %s", ind, ex_str(s->dst), cop_text(s->cop), ex_str(s->rhs));
    if (s->guard)
        fprintf(f, "    if %s", ex_str(s->guard));
    fputc('\n', f);
}

static void dump_block(FILE *f, const IRBlock *b, const char *ind)
{
    char *in1 = xfmt("%s  ", ind);
    switch (b->k) {
    case BK_MAP:
        fprintf(f, "%smap %s < %d", ind, b->var, b->n);
        for (int x = 0; x < 2; x++)
            if (b->xvar[x])
                fprintf(f, ", %s = %s[%s]", b->xvar[x], b->xtab[x], b->var);
        if (b->filter)
            fprintf(f, " where %s", ex_str(b->filter));
        break;
    case BK_EVENTS:
        fprintf(f, "%sevents %s < %d where %s: ", ind, b->var, b->n, ex_str(b->econd));
        if (b->list)
            fprintf(f, "s = %s[q], q in %s[%s .. %s+1)", b->list, b->start, b->var, b->var);
        else
            fprintf(f, "s in %s[%s .. %s+1)", b->start, b->var, b->var);
        fprintf(f, ", %s = %s[s]", b->ovar, b->otab);
        break;
    case BK_FOLD:
        fprintf(f, "%sfold %s = %s over %s < %d of %s", ind, b->acc,
                b->fold == 1 ? "sum" : b->fold == 2 ? "mean" : b->fold == 3 ? "max" : "min", b->var, b->n, ex_str(b->fexpr));
        break;
    }
    if (b->note)
        fprintf(f, "    ; %s", b->note);
    fputc('\n', f);
    for (int i = 0; i < b->nst; i++)
        dump_stmt(f, &b->st[i], in1);
}

static void dump_ops(FILE *f, const Circuit *c, const QOp *ops, int n)
{
    for (int i = 0; i < n; i++) {
        const QOp *o = &ops[i];
        fprintf(f, "    %4d: %-7s", i, qg_name(o->kind));
        if (qg_is_rot(o->kind)) {
            if (o->slot >= 0)
                fprintf(f, " (slot %d)", o->slot);
            else
                fprintf(f, " (%s)", affine_str(c, &o->ang));
        }
        if (o->kind == QG_CX)
            fprintf(f, " q%d, q%d", o->q0, o->q1);
        else if (o->kind == QG_MEASURE)
            fprintf(f, " q%d -> c%d", o->q0, o->mbit);
        else
            fprintf(f, " q%d", o->q0);
        if (o->cbit >= 0)
            fprintf(f, "    if c%d == %d", o->cbit, o->cval);
        fputc('\n', f);
    }
}

void dump_ir(FILE *f, Model *m)
{
    const IR *ir = m->ir; /* NULL for a model without a loop block: only constants and circuits are listed then */
    fprintf(f, "fzir %d (text listing; the machine-readable form is 'fusec ir --json')\nmodel %s\ndt %.17g\n", FZIR_VERSION, m->name, m->dt);
    for (int i = 0; i < m->nconsts; i++)
        fprintf(f, "const %s = %.17g\n", m->consts[i].name, m->consts[i].val);

    if (ir) {
        fprintf(f, "\nbuffers (%d)\n", ir->nbufs);
        for (int i = 0; i < ir->nbufs; i++) {
            const IRBuf *b = &ir->bufs[i];
            fprintf(f, "  %-22s %s[%d] %s%s%s\n", b->name, type_name(b->ty), b->len,
                    b->role == BR_STATE ? "state" : b->role == BR_TABLE ? (b->idata ? "table" : "table (filled at init)") : "scratch",
                    b->qname ? xfmt("  = %s", b->qname) : "", b->note ? xfmt("    ; %s", b->note) : "");
        }
    }

    for (int i = 0; i < m->ncircs; i++) {
        Circuit *c = m->circs[i];
        fprintf(f, "\ncircuit %s  qubits %d  clbits %d  inputs %d  slots %d%s", c->name, c->nq, c->nc, c->nelems, c->nslots,
                c->dynamic ? "  dynamic" : "");
        if (c->site)
            fprintf(f, "  on %s", c->site);
        fputc('\n', f);
        for (int j = 0; j < c->ninputs; j++)
            fprintf(f, "  input %s%s\n", c->inputs[j].name, c->inputs[j].is_array ? xfmt("[%d]", c->inputs[j].len) : "");
        fprintf(f, "  operations (%d; unrolled source had %d):\n", c->nops, c->nsrc - (c->dynamic ? 0 : c->n_meas));
        dump_ops(f, c, c->ops, c->nops);
        fprintf(f, "  parameter slots (%d):\n", c->nslots);
        for (int s = 0; s < c->nslots; s++)
            fprintf(f, "    slot %d = %s\n", s, affine_str(c, &c->slots[s]));
        if (!c->dynamic) {
            fprintf(f, "  measure after the last gate:");
            for (int b = 0; b < c->nc; b++)
                fprintf(f, " c%d<-%s", b, c->meas[b] >= 0 ? xfmt("q%d", c->meas[b]) : "none");
            fputc('\n', f);
        }
    }

    if (!m->has_loop || !ir) {
        fprintf(f, "\nno loop block: nothing to schedule or generate\n");
        return;
    }
    fprintf(f, "\ninit\n");
    for (int i = 0; i < ir->init.nb; i++)
        dump_block(f, &ir->init.b[i], "  ");
    for (int s = 0; s < ir->nsteps; s++) {
        fprintf(f, "\n%s\n", ir->steps[s].name);
        for (int i = 0; i < ir->steps[s].nb; i++)
            dump_block(f, &ir->steps[s].b[i], "  ");
    }
    fprintf(f, "\ntick (scheduled order; modelled start .. end in microseconds)\n");
    for (int i = 0; i < ir->ntasks; i++) {
        const IRTask *t = &ir->tasks[i];
        fprintf(f, "  [%d] %-8s %10.3f .. %10.3f  %s\n", i,
                t->k == TA_BLOCKS ? "blocks" : t->k == TA_STEP ? "step" : t->k == TA_SUBMIT ? "submit" : t->k == TA_COLLECT ? "collect"
                                                                                                    : t->k == TA_RECV ? "recv" : "send",
                t->start * 1e6, t->end * 1e6, t->label);
        for (int b = 0; b < t->nb; b++)
            dump_block(f, &t->b[b], "      ");
        if (t->k == TA_STEP)
            fprintf(f, "      call step%d\n", t->step_id);
        if (t->k == TA_SUBMIT)
            fprintf(f, "      submit circuit %d with slots %s, %d shot(s)  (sample %d)\n", t->circ, t->slots, t->shots, t->sample_id);
        if (t->k == TA_COLLECT) {
            fprintf(f, "      collect sample %d into %s\n", t->sample_id, t->words);
            for (int r = 0; r < t->nro; r++)
                fprintf(f, "      readout %s[%d] = mean over shots of %s\n", t->ro[r].dst, t->ro[r].len, ex_str(t->ro[r].e));
        }
        if (t->k == TA_RECV)
            fprintf(f, "      port %d -> %s[%d]\n", t->port, t->pbuf, t->plen);
        if (t->k == TA_SEND)
            fprintf(f, "      %s[%d] -> port %d%s\n", t->pbuf, t->plen, t->port, t->is_bit ? " as bits" : "");
    }
    fprintf(f, "\nstate checksum covers:");
    for (int i = 0; i < ir->ncks; i++)
        fprintf(f, " %s", ir->cks[i]);
    fputs("\n\n", f);
    print_schedule(f, m);
}

void print_report(FILE *f, Model *m)
{
    fprintf(f, "fusec %s  model '%s'  (%s)\n", FUSEC_VERSION, m->name, m->file);
    if (m->has_dt)
        fprintf(f, "dt = %g s\n", m->dt);
    for (int i = 0; i < m->ngroups; i++) {
        NGroup *g = m->groups[i];
        fprintf(f, "neurons  %-10s n=%-6d", g->name, g->n);
        for (int j = 0; j < g->nvars; j++)
            if (g->vars[j].is_diff)
                fprintf(f, " %s:%s", g->vars[j].name, g->upd_method[j]);
        if (g->has_ref)
            fprintf(f, " refractory=%ld steps", g->ref_steps);
        fputc('\n', f);
    }
    for (int i = 0; i < m->nsyns; i++) {
        SGroup *s = m->syns[i];
        fprintf(f, "synapses %-10s %s -> %s, %d synapses%s", s->name, s->pre->name, s->post->name, s->nsyn,
                s->has_ed ? ", event-driven variables" : "");
        if (s->delay[0] || s->delay[1])
            fprintf(f, ", delay pre %d / post %d tick(s)", s->delay[0], s->delay[1]);
        fputc('\n', f);
    }
    for (int i = 0; i < m->ncircs; i++) {
        Circuit *c = m->circs[i];
        fprintf(f, "circuit  %-10s %d qubits, %d clbits, %d inputs%s\n", c->name, c->nq, c->nc, c->nelems,
                c->dynamic ? ", dynamic (mid-circuit measurement / reset / classical conditions)" : "");
        fprintf(f, "         %d operations after peephole optimisation (%d as written): %d single-qubit, %d two-qubit", c->nops,
                c->nsrc - (c->dynamic ? 0 : c->n_meas), c->n_1q, c->n_2q);
        if (c->dynamic)
            fprintf(f, ", %d measure, %d reset, %d conditioned", c->n_meas, c->n_reset, c->n_cond);
        fprintf(f, "; depth %d\n", c->depth);
        fprintf(f, "         parameter slots: %d; structure frozen; per-tick update touches %s\n", c->nslots,
                c->nslots == 0 ? "nothing" : "rotation angles only");
        fprintf(f, "         translation validation: %s\n",
                c->verified == 1   ? "passed (source and final circuits agree up to global phase)"
                : c->verified == 2 ? "passed (source and final circuits give the same outcome distribution)"
                : m->no_opt        ? "not needed (circuit kept as written)"
                                   : "skipped (circuit too large to check here)");
    }
    if (m->has_loop) {
        const IR *ir = m->ir;
        int ops = 0, nblk = ir->init.nb;
        long state = 0, table = 0, scratch = 0;
        for (int i = 0; i < m->nloop; i++)
            ops += m->loop[i]->ops + m->loop[i]->ops2;
        for (int i = 0; i < ir->nsteps; i++)
            nblk += ir->steps[i].nb;
        for (int i = 0; i < ir->ntasks; i++)
            nblk += ir->tasks[i].nb;
        for (int i = 0; i < ir->nbufs; i++) {
            long b = (long)ir->bufs[i].len * type_size(ir->bufs[i].ty);
            if (ir->bufs[i].role == BR_STATE)
                state += b;
            else if (ir->bufs[i].role == BR_TABLE)
                table += b;
            else
                scratch += b;
        }
        fprintf(f, "fusion IR %d buffers (state %ld bytes, tables %ld bytes, scratch %ld bytes), %d blocks, %d tasks per tick\n", ir->nbufs,
                state, table, scratch, nblk, ir->ntasks);
        fprintf(f, "loop     %d statements, static worst-case host work %d abstract operations per tick\n", m->nloop, ops);
        print_schedule(f, m);
    } else
        fprintf(f, "no loop block: nothing to schedule or generate\n");
}
