/* fusec - the fusion IR as JSON ("fzir", version 1).
 *
 * This is the complete lowered program: buffers, initialisation, the blocks
 * of every step, the task list of a tick and the frozen circuits. A consumer
 * needs nothing else to execute the model; tools/fzir_run.py is such a
 * consumer and is used by the test suite to check the generated C against
 * the IR. docs/IR.md describes the format.
 */
#include "model.h"

static void jstr(FILE *f, const char *s)
{
    fputc('"', f);
    for (; s && *s; s++) {
        if (*s == '"' || *s == '\\')
            fprintf(f, "\\%c", *s);
        else if ((unsigned char)*s < 0x20)
            fprintf(f, "\\u%04x", (unsigned char)*s);
        else
            fputc(*s, f);
    }
    fputc('"', f);
}

static void jnum(FILE *f, double v)
{
    if (isnan(v))
        fputs("\"nan\"", f);
    else if (isinf(v))
        fputs(v > 0 ? "\"inf\"" : "\"-inf\"", f);
    else if (v == 0 && signbit(v))
        fputs("-0.0", f);
    else
        fprintf(f, "%.17g", v);
}

static void jexpr(FILE *f, const Expr *e);

static void jindex(FILE *f, const Expr *e)
{
    switch (e->ixk) {
    case IX_VAR:
        fprintf(f, "[\"var\",\"%s\"]", e->ixvar);
        break;
    case IX_CONST:
        fprintf(f, "[\"const\",%d]", e->ixc);
        break;
    case IX_TAB:
        fprintf(f, "[\"tab\",\"%s\",\"%s\"]", e->ixtab, e->ixvar);
        break;
    case IX_EXPR:
        fputs("[\"expr\",", f);
        jexpr(f, e->ixe);
        fputs("]", f);
        break;
    }
}

static void jexpr(FILE *f, const Expr *e)
{
    switch (e->k) {
    case EX_NUM:
        jnum(f, e->num);
        break;
    case EX_LOAD:
        fprintf(f, "[\"%s\",\"%s\",", e->isint ? "iload" : "load", e->name);
        jindex(f, e);
        fputs("]", f);
        break;
    case EX_SYM:
        switch (e->sym) {
        case SYM_T: fputs("[\"t\"]", f); break;
        case SYM_K: fputs("[\"k\"]", f); break;
        case SYM_IDX: fprintf(f, "[\"idx\",\"%s\"]", e->name); break;
        case SYM_LOCAL: fprintf(f, "[\"local\",\"%s\"]", e->name); break;
        case SYM_STRESS: fputs("[\"stress\"]", f); break;
        }
        break;
    case EX_RAND:
        fprintf(f, "[\"rand\",%d,\"%s\",%d,%d]", e->rtag, e->ixvar, e->rnormal, e->rtick);
        break;
    case EX_UN:
        fprintf(f, "[\"%s\",", e->op == OP_NEG ? "neg" : "not");
        jexpr(f, e->a);
        fputs("]", f);
        break;
    case EX_BIN:
        fprintf(f, "[\"%s\",", ex_op_text(e->op));
        jexpr(f, e->a);
        fputs(",", f);
        jexpr(f, e->b);
        fputs("]", f);
        break;
    case EX_CALL:
        if (e->reduce)
            die_at(e->loc, "internal: reduction reached the IR writer");
        fprintf(f, "[\"call\",\"%s\"", ex_fn_canon(e->name));
        for (int i = 0; i < e->nargs; i++) {
            fputs(",", f);
            jexpr(f, e->args[i]);
        }
        fputs("]", f);
        break;
    default:
        die_at(e->loc, "internal: unresolved expression reached the IR writer");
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

static void jstmt(FILE *f, const IRStmt *s)
{
    if (s->k == ST_LOCAL) {
        fprintf(f, "{\"local\":\"%s\",\"e\":", s->local);
        jexpr(f, s->rhs);
        fputs("}", f);
        return;
    }
    fprintf(f, "{\"store\":[\"%s\",", s->dst->name);
    jindex(f, s->dst);
    fprintf(f, "],\"type\":\"%s\",\"e\":", type_name(s->ty));
    jexpr(f, s->rhs);
    if (s->cop >= 0)
        fprintf(f, ",\"op\":\"%s\"", ex_op_text((Op)s->cop));
    if (s->guard) {
        fputs(",\"guard\":", f);
        jexpr(f, s->guard);
    }
    fputs("}", f);
}

static void jblock(FILE *f, const IRBlock *b, const char *ind)
{
    fprintf(f, "%s{\"kind\":\"%s\",\"var\":\"%s\",\"n\":%d", ind, b->k == BK_MAP ? "map" : b->k == BK_EVENTS ? "events" : "fold", b->var, b->n);
    if (b->note) {
        fputs(",\"note\":", f);
        jstr(f, b->note);
    }
    if (b->k == BK_MAP) {
        if (b->xvar[0]) {
            fputs(",\"aux\":[", f);
            for (int x = 0; x < 2 && b->xvar[x]; x++)
                fprintf(f, "%s[\"%s\",\"%s\"]", x ? "," : "", b->xvar[x], b->xtab[x]);
            fputs("]", f);
        }
        if (b->filter) {
            fputs(",\"filter\":", f);
            jexpr(f, b->filter);
        }
    } else if (b->k == BK_EVENTS) {
        fputs(",\"cond\":", f);
        jexpr(f, b->econd);
        fprintf(f, ",\"start\":\"%s\",\"list\":%s,\"other\":[\"%s\",\"%s\"]", b->start, b->list ? xfmt("\"%s\"", b->list) : "null", b->ovar,
                b->otab);
    } else {
        fprintf(f, ",\"acc\":\"%s\",\"op\":\"%s\",\"e\":", b->acc, b->fold == 1 ? "sum" : b->fold == 2 ? "mean" : b->fold == 3 ? "max" : "min");
        jexpr(f, b->fexpr);
    }
    if (b->k != BK_FOLD) {
        fputs(",\"body\":[", f);
        for (int i = 0; i < b->nst; i++) {
            fprintf(f, "%s\n%s  ", i ? "," : "", ind);
            jstmt(f, &b->st[i]);
        }
        fputs("]", f);
    }
    fputs("}", f);
}

static void jblocks(FILE *f, const IRBlock *b, int n, const char *ind)
{
    fputs("[", f);
    for (int i = 0; i < n; i++) {
        fprintf(f, "%s\n", i ? "," : "");
        jblock(f, &b[i], ind);
    }
    fputs("]", f);
}

void emit_json(FILE *f, Model *m)
{
    const IR *ir = m->ir;
    if (!m->has_loop)
        die("%s: nothing to write: the model has no loop block", m->file);
    fprintf(f, "{\n\"fzir\": %d,\n\"generator\": \"fusec %s\",\n\"model\": \"%s\",\n\"dt\": ", FZIR_VERSION, FUSEC_VERSION, m->name);
    jnum(f, m->dt);
    fprintf(f, ",\n\"nsample\": %d,\n\"nport\": %d,\n\"uses_tick_rand\": %s,\n", m->nsamples, m->nports, ir->uses_tick_rand ? "true" : "false");

    fputs("\"buffers\": [", f);
    for (int i = 0; i < ir->nbufs; i++) {
        const IRBuf *b = &ir->bufs[i];
        fprintf(f, "%s\n  {\"name\":\"%s\",\"type\":\"%s\",\"len\":%d,\"role\":\"%s\"", i ? "," : "", b->name, type_name(b->ty), b->len,
                b->role == BR_STATE ? "state" : b->role == BR_TABLE ? "table" : "scratch");
        if (b->qname) {
            fputs(",\"source\":", f);
            jstr(f, b->qname);
        }
        if (b->idata) {
            fputs(",\"data\":[", f);
            for (int k = 0; k < b->len; k++)
                fprintf(f, "%s%d", k ? "," : "", b->idata[k]);
            fputs("]", f);
        }
        fputs("}", f);
    }
    fputs("\n],\n", f);

    fputs("\"circuits\": [", f);
    for (int i = 0; i < m->ncircs; i++) {
        const Circuit *c = m->circs[i];
        fprintf(f, "%s\n  {\"name\":\"%s\",\"nq\":%d,\"nc\":%d,\"dynamic\":%s,\"max_shots\":%d", i ? "," : "", c->name, c->nq, c->nc,
                c->dynamic ? "true" : "false", c->max_shots);
        if (c->site)
            fprintf(f, ",\"site\":\"%s\"", c->site);
        fputs(",\n   \"inputs\":[", f);
        for (int k = 0; k < c->ninputs; k++)
            fprintf(f, "%s{\"name\":\"%s\",\"len\":%d,\"base\":%d,\"array\":%s}", k ? "," : "", c->inputs[k].name, c->inputs[k].len,
                    c->inputs[k].base, c->inputs[k].is_array ? "true" : "false");
        fputs("],\n   \"slots\":[", f);
        for (int k = 0; k < c->nslots; k++) {
            const Affine *a = &c->slots[k];
            fprintf(f, "%s{\"c\":", k ? "," : "");
            jnum(f, a->c);
            fputs(",\"terms\":[", f);
            for (int t = 0; t < a->nt; t++) {
                fprintf(f, "%s[%d,", t ? "," : "", a->elem[t]);
                jnum(f, a->a[t]);
                fputs("]", f);
            }
            fputs("]}", f);
        }
        fputs("],\n   \"ops\":[", f);
        for (int k = 0; k < c->nops; k++) {
            const QOp *o = &c->ops[k];
            fprintf(f, "%s{\"g\":\"%s\",\"q\":[%d", k ? "," : "", qg_name(o->kind), o->q0);
            if (o->kind == QG_CX)
                fprintf(f, ",%d", o->q1);
            fputs("]", f);
            if (qg_is_rot(o->kind)) {
                if (o->slot >= 0)
                    fprintf(f, ",\"slot\":%d", o->slot);
                else {
                    fputs(",\"angle\":", f);
                    jnum(f, o->ang.c);
                }
            }
            if (o->kind == QG_MEASURE)
                fprintf(f, ",\"c\":%d", o->mbit);
            if (o->cbit >= 0)
                fprintf(f, ",\"if\":[%d,%d]", o->cbit, o->cval);
            fputs("}", f);
        }
        fputs("],\n   \"meas\":[", f);
        for (int k = 0; k < c->nc; k++)
            fprintf(f, "%s%d", k ? "," : "", c->dynamic ? -1 : c->meas[k]);
        fputs("]}", f);
    }
    fputs("\n],\n", f);

    fputs("\"init\": ", f);
    jblocks(f, ir->init.b, ir->init.nb, "  ");
    fputs(",\n\"steps\": [", f);
    for (int s = 0; s < ir->nsteps; s++) {
        fprintf(f, "%s\n ", s ? "," : "");
        jblocks(f, ir->steps[s].b, ir->steps[s].nb, "  ");
    }
    fputs("\n],\n\"tick\": [", f);
    for (int i = 0; i < ir->ntasks; i++) {
        const IRTask *t = &ir->tasks[i];
        static const char *const kn[] = {"blocks", "step", "submit", "collect", "recv", "send"};
        fprintf(f, "%s\n  {\"task\":\"%s\",\"label\":", i ? "," : "", kn[t->k]);
        jstr(f, t->label);
        fputs(",\"start\":", f);
        jnum(f, t->start);
        fputs(",\"end\":", f);
        jnum(f, t->end);
        switch (t->k) {
        case TA_BLOCKS:
            fputs(",\"blocks\":", f);
            jblocks(f, t->b, t->nb, "    ");
            break;
        case TA_STEP:
            fprintf(f, ",\"id\":%d", t->step_id);
            break;
        case TA_SUBMIT:
            fprintf(f, ",\"circuit\":%d,\"sample\":%d,\"shots\":%d,\"slots\":\"%s\",\"nslots\":%d,\"blocks\":", t->circ, t->sample_id, t->shots,
                    t->slots, t->nslots);
            jblocks(f, t->b, t->nb, "    ");
            break;
        case TA_COLLECT:
            fprintf(f, ",\"circuit\":%d,\"sample\":%d,\"shots\":%d,\"words\":\"%s\",\"W\":%d,\"nc\":%d,\"readouts\":[", t->circ, t->sample_id,
                    t->shots, t->words, t->W, t->nc);
            for (int r = 0; r < t->nro; r++) {
                fprintf(f, "%s\n    {\"dst\":\"%s\",\"len\":%d,\"e\":", r ? "," : "", t->ro[r].dst, t->ro[r].len);
                jexpr(f, t->ro[r].e);
                fputs("}", f);
            }
            fputs("]", f);
            break;
        case TA_RECV:
        case TA_SEND:
            fprintf(f, ",\"port\":%d,\"buf\":\"%s\",\"len\":%d,\"bits\":%s", t->port, t->pbuf, t->plen, t->is_bit ? "true" : "false");
            if (t->pwords)
                fprintf(f, ",\"words\":\"%s\"", t->pwords);
            break;
        }
        fputs("}", f);
    }
    fputs("\n],\n\"checksum\": [", f);
    for (int i = 0; i < ir->ncks; i++)
        fprintf(f, "%s\"%s\"", i ? "," : "", ir->cks[i]);
    fputs("],\n\"record\": [", f);
    for (int i = 0; i < ir->nrec; i++) {
        fprintf(f, "%s{\"buf\":\"%s\",\"source\":", i ? "," : "", ir->rec_name[i]);
        jstr(f, ir->rec_qname[i]);
        fprintf(f, ",\"len\":%d}", ir->rec_len[i]);
    }
    fputs("],\n\"schedule\": {\"latency\":", f);
    jnum(f, m->sched.makespan);
    fputs(",\"budget\":", f);
    jnum(f, m->lat.has_budget ? m->lat.budget : 0.0);
    fputs(",\"margin\":", f);
    jnum(f, m->lat.margin);
    fputs("}\n}\n", f);
}
