/* fusec - C code generation from the fusion IR.
 *
 * The output is one translation unit: static storage for every buffer,
 * straight-line update code, the frozen circuit tables, and a harness
 * (fz_main.inc for a stand-alone program, fz_host.inc for a library driven
 * by a host). Properties the generated tick function has by construction:
 *   - no allocation, no system call, no lock, no function pointer;
 *   - every loop has a compile-time trip count;
 *   - every index was range-checked by the compiler and is a constant, a
 *     loop variable, or an entry of a constant table;
 *   - the only calls that leave the translation unit are the backend/port
 *     functions of fz_abi.h and, unless built with portable math, libm.
 */
#include "model.h"

static const char *cop_text(int op)
{
    switch (op) {
    case OP_ADD: return "+";
    case OP_SUB: return "-";
    case OP_MUL: return "*";
    case OP_DIV: return "/";
    default: return "?";
    }
}

static const char *ctype(BufType t)
{
    switch (t) {
    case BT_F64: return "double";
    case BT_I64: return "int64_t";
    case BT_U8: return "uint8_t";
    case BT_U64: return "uint64_t";
    case BT_I32: return "int32_t";
    }
    return "?";
}

/* ------------------------------------------------------------- storage */

static void emit_storage(FILE *f, const IR *ir)
{
    fputs("\n/* ---- storage: everything is static and sized at compile time ---- */\n", f);
    for (int i = 0; i < ir->nbufs; i++) {
        const IRBuf *b = &ir->bufs[i];
        if (b->idata) {
            fprintf(f, "FZ_UNUSED static const int32_t %s[%d] = {", b->name, b->len);
            for (int k = 0; k < b->len; k++)
                fprintf(f, "%s%d%s", k % 16 == 0 ? "\n    " : "", b->idata[k], k + 1 < b->len ? ", " : "");
            fputs("\n};\n", f);
        } else
            fprintf(f, "FZ_UNUSED static FZ_ALIGNED %s %s[%d];%s\n", ctype(b->ty), b->name, b->len, b->note ? xfmt(" /* %s */", b->note) : "");
    }
}

/* ------------------------------------------------------------ circuits */

static void emit_circuits(FILE *f, Model *m)
{
    fputs("\n/* ---- frozen circuits: structure is constant, only slot values change ---- */\n", f);
    for (int i = 0; i < m->ncircs; i++) {
        Circuit *c = m->circs[i];
        fprintf(f, "static const fz_qop_t fz_c%d_ops[%d] = {\n", i, c->nops > 0 ? c->nops : 1);
        for (int k = 0; k < c->nops; k++) {
            const QOp *o = &c->ops[k];
            fprintf(f, "    {%d, %d, %d, %d, %d, %d, %d, ", o->kind, o->cbit >= 0 ? o->cval : 0, o->q0, o->kind == QG_CX ? o->q1 : 0, o->slot,
                    o->cbit, o->kind == QG_MEASURE ? o->mbit : -1);
            emit_double(f, o->slot >= 0 ? 0.0 : o->ang.c);
            fprintf(f, "}, /* %s%s */\n", qg_name(o->kind), o->cbit >= 0 ? xfmt(" if c%d == %d", o->cbit, o->cval) : "");
        }
        if (c->nops == 0)
            fputs("    {0, 0, 0, 0, -1, -1, -1, 0.0},\n", f);
        fputs("};\n", f);
        fprintf(f, "FZ_UNUSED static const int32_t fz_c%d_meas[%d] = {", i, c->nc > 0 ? c->nc : 1);
        for (int k = 0; k < c->nc; k++)
            fprintf(f, "%s%d%s", k % 16 == 0 ? "\n    " : "", c->dynamic ? -1 : c->meas[k], k + 1 < c->nc ? ", " : "");
        if (c->nc == 0)
            fputs("0", f);
        fputs("\n};\n", f);
    }
    fprintf(f, "static const fz_circuit_t fz_circuits[%d] = {\n", m->ncircs > 0 ? m->ncircs : 1);
    for (int i = 0; i < m->ncircs; i++) {
        Circuit *c = m->circs[i];
        fprintf(f, "    {\"%s\", %d, %d, %d, %d, fz_c%d_ops, fz_c%d_meas, %d, %s},\n", c->name, c->nq, c->nc, c->nslots, c->nops, i, i,
                c->max_shots > 0 ? c->max_shots : 1, c->dynamic ? "FZ_CIRC_DYNAMIC" : "0");
    }
    if (m->ncircs == 0)
        fputs("    {\"\", 0, 0, 0, 0, 0, 0, 0, 0},\n", f);
    fputs("};\n", f);
}

/* -------------------------------------------------------------- blocks */

static void emit_stmt(FILE *f, const IRStmt *s, const char *ind)
{
    if (s->k == ST_LOCAL) {
        fprintf(f, "%sconst double %s = ", ind, s->local);
        ex_emit(f, s->rhs);
        fprintf(f, ";%s\n%s(void)%s;\n", s->note ? xfmt(" /* %s */", s->note) : "", ind, s->local);
        return;
    }
    fputs(ind, f);
    if (s->guard) {
        fputs("if (", f);
        ex_emit(f, s->guard);
        fputs(" != 0.0) ", f);
    }
    ex_emit_lvalue(f, s->dst);
    fputs(" = ", f);
    if (s->ty == BT_U8)
        fputs("(uint8_t)(", f);
    else if (s->ty == BT_I64)
        fputs("(int64_t)(", f);
    if (s->cop >= 0) {
        ex_emit_lvalue(f, s->dst);
        fprintf(f, " %s ", cop_text(s->cop));
    }
    ex_emit(f, s->rhs);
    if (s->ty == BT_U8)
        fputs(" != 0.0)", f);
    else if (s->ty == BT_I64)
        fputs(")", f);
    fputs(";\n", f);
}

static void emit_block(FILE *f, const IRBlock *b, const char *ind)
{
    char *in1 = xfmt("%s    ", ind), *in2 = xfmt("%s        ", ind);
    if (b->note)
        fprintf(f, "%s/* %s */\n", ind, b->note);
    switch (b->k) {
    case BK_MAP:
        fprintf(f, "%sfor (int %s = 0; %s < %d; %s++) {\n", ind, b->var, b->var, b->n, b->var);
        for (int x = 0; x < 2; x++)
            if (b->xvar[x])
                fprintf(f, "%sconst int %s = %s[%s];\n%s(void)%s;\n", in1, b->xvar[x], b->xtab[x], b->var, in1, b->xvar[x]);
        if (b->filter) {
            fprintf(f, "%sif (!(", in1);
            ex_emit(f, b->filter);
            fprintf(f, " != 0.0))\n%s    continue;\n", in1);
        }
        for (int i = 0; i < b->nst; i++)
            emit_stmt(f, &b->st[i], in1);
        fprintf(f, "%s}\n", ind);
        break;
    case BK_EVENTS:
        fprintf(f, "%sfor (int %s = 0; %s < %d; %s++) {\n%sif (!(", ind, b->var, b->var, b->n, b->var, in1);
        ex_emit(f, b->econd);
        fprintf(f, " != 0.0))\n%s    continue;\n", in1);
        if (b->list)
            fprintf(f,
                    "%sfor (int fz_q = %s[%s]; fz_q < %s[%s + 1]; fz_q++) {\n%sconst int s = %s[fz_q], %s = %s[s];\n%s(void)%s;\n", in1,
                    b->start, b->var, b->start, b->var, in2, b->list, b->ovar, b->otab, in2, b->ovar);
        else
            fprintf(f, "%sfor (int s = %s[%s]; s < %s[%s + 1]; s++) {\n%sconst int %s = %s[s];\n%s(void)%s;\n", in1, b->start, b->var,
                    b->start, b->var, in2, b->ovar, b->otab, in2, b->ovar);
        for (int i = 0; i < b->nst; i++)
            emit_stmt(f, &b->st[i], in2);
        fprintf(f, "%s}\n%s}\n", in1, ind);
        break;
    case BK_FOLD:
        fprintf(f, "%sdouble %s = %s;\n", ind, b->acc, b->fold == 3 ? "-FZ_INF" : b->fold == 4 ? "FZ_INF" : "0.0");
        fprintf(f, "%sfor (int %s = 0; %s < %d; %s++) {\n%sconst double fz_x = ", ind, b->var, b->var, b->n, b->var, in1);
        ex_emit(f, b->fexpr);
        fputs(";\n", f);
        if (b->fold <= 2)
            fprintf(f, "%s%s += fz_x;\n", in1, b->acc);
        else
            fprintf(f, "%sif (fz_x %s %s)\n%s    %s = fz_x;\n", in1, b->fold == 3 ? ">" : "<", b->acc, in1, b->acc);
        fprintf(f, "%s}\n", ind);
        if (b->fold == 2)
            fprintf(f, "%s%s /= %d.0;\n", ind, b->acc, b->n);
        break;
    }
}

static void emit_func(FILE *f, const IRFunc *fn, const char *ind)
{
    for (int i = 0; i < fn->nb; i++)
        emit_block(f, &fn->b[i], ind);
}

/* ---------------------------------------------------------------- tick */

static void emit_readouts(FILE *f, const IRTask *t, const char *ind)
{
    for (int r = 0; r < t->nro; r++)
        fprintf(f, "%sfor (int i = 0; i < %d; i++)\n%s    %s[i] = 0.0;\n", ind, t->ro[r].len, ind, t->ro[r].dst);
    fprintf(f, "%sfor (int fz_s = 0; fz_s < %d; fz_s++) {\n%s    uint8_t fz_b[%d];\n", ind, t->shots, ind, t->nc);
    fprintf(f, "%s    for (int c = 0; c < %d; c++)\n%s        fz_b[c] = (uint8_t)((%s[fz_s * %d + (c >> 6)] >> (c & 63)) & 1u);\n", ind, t->nc,
            ind, t->words, t->W);
    for (int r = 0; r < t->nro; r++) {
        fprintf(f, "%s    for (int i = 0; i < %d; i++)\n%s        %s[i] += ", ind, t->ro[r].len, ind, t->ro[r].dst);
        ex_emit(f, t->ro[r].e);
        fputs(";\n", f);
    }
    fprintf(f, "%s}\n", ind);
    for (int r = 0; r < t->nro; r++)
        fprintf(f, "%sfor (int i = 0; i < %d; i++)\n%s    %s[i] /= %d.0;\n", ind, t->ro[r].len, ind, t->ro[r].dst, t->shots);
}

static void emit_task(FILE *f, const IRTask *t, int index, int mode)
{
    fprintf(f, "    /* [%d] %s  (%s:%d) */\n", index, t->label, t->loc.file, t->loc.line);
    switch (t->k) {
    case TA_STEP:
        fprintf(f, "    fz_step%d(k, t);\n", t->step_id);
        break;
    case TA_BLOCKS:
        fputs("    {\n", f);
        for (int i = 0; i < t->nb; i++)
            emit_block(f, &t->b[i], "        ");
        fputs("    }\n", f);
        break;
    case TA_SUBMIT:
        fputs("    {\n", f);
        for (int i = 0; i < t->nb; i++)
            emit_block(f, &t->b[i], "        ");
        if (mode == EMIT_HOST)
            fprintf(f, "        fz_h_pending[%d] = 1;\n    }\n", t->sample_id);
        else
            fprintf(f, "        fz_backend_submit(%d, %s, %d);\n        FZ_EMU_MARK(%d);\n    }\n", t->circ, t->slots, t->shots, t->sample_id);
        break;
    case TA_COLLECT:
        if (mode == EMIT_HOST)
            fprintf(f,
                    "    if (!fz_h_ready[%d]) { /* the host has not supplied the shots yet: suspend here */\n        fz_h_pc = %d;\n"
                    "        return %d;\n    }\n    fz_h_ready[%d] = 0;\n    fz_h_pending[%d] = 0;\n    {\n",
                    t->sample_id, index, t->sample_id, t->sample_id, t->sample_id);
        else
            fprintf(f, "    {\n        FZ_EMU_WAIT(%d);\n        fz_backend_collect(%d, %s);\n", t->sample_id, t->circ, t->words);
        emit_readouts(f, t, "        ");
        fputs("    }\n", f);
        break;
    case TA_RECV:
        fprintf(f, "    fz_port_recv(%d, %s, %d);\n", t->port, t->pbuf, t->plen);
        break;
    case TA_SEND:
        if (t->is_bit) {
            int nw = (t->plen + 63) / 64;
            fprintf(f, "    {\n        for (int j = 0; j < %d; j++)\n            %s[j] = 0;\n", nw, t->pwords);
            fprintf(f, "        for (int i = 0; i < %d; i++)\n            %s[i >> 6] |= (uint64_t)(%s[i] != 0.0) << (i & 63);\n", t->plen,
                    t->pwords, t->pbuf);
            fprintf(f, "        fz_port_send_bits(%d, %s, %d);\n    }\n", t->port, t->pwords, t->plen);
        } else
            fprintf(f, "    fz_port_send_f64(%d, %s, %d);\n", t->port, t->pbuf, t->plen);
        break;
    }
}

static void emit_tick(FILE *f, const IR *ir, int mode)
{
    if (mode == EMIT_HOST) {
        fprintf(f,
                "\n/* ---- one tick, in scheduled order, resumable: returns the id of the sample whose shots it needs,\n"
                " * or -1 when the tick is complete. Call again with the same k after supplying them. ---- */\n"
                "static int fz_h_pc;\nstatic uint8_t fz_h_ready[FZ_NSAMPLE + 1], fz_h_pending[FZ_NSAMPLE + 1];\n"
                "static int fz_tick_host(const int64_t k)\n{\n    const double t = (double)k * FZ_DT;\n    (void)t;\n    switch (fz_h_pc) {\n");
        for (int o = 0; o < ir->ntasks; o++) {
            if (o)
                fputs("    FZ_FALLTHROUGH;\n", f);
            fprintf(f, "    case %d:\n", o);
            emit_task(f, &ir->tasks[o], o, mode);
        }
        if (ir->ntasks == 0)
            fputs("    case 0:\n        break;\n", f);
        fputs("    }\n    fz_h_pc = 0;\n    return -1;\n}\n", f);
        return;
    }
    fputs("\n/* ---- one tick, in scheduled order ---- */\nFZ_HOT static inline void fz_tick(const int64_t k)\n{\n", f);
    fputs("    const double t = (double)k * FZ_DT;\n    (void)t;\n", f);
    for (int o = 0; o < ir->ntasks; o++)
        emit_task(f, &ir->tasks[o], o, mode);
    fputs("}\n", f);
}

/* --------------------------------------- record, checksum, directories */

static void emit_tables(FILE *f, Model *m, int mode)
{
    /* the port table of fz_abi.h */
    fprintf(f, "\nconst fz_port_info_t fz_port_table[%d] = {\n", m->nports ? m->nports : 1);
    for (int i = 0; i < m->nports; i++)
        fprintf(f, "    {\"%s\", %d, %d, %d},\n", m->ports[i]->name, m->ports[i]->dir, m->ports[i]->is_bit, m->ports[i]->len);
    if (!m->nports)
        fputs("    {\"\", 0, 0, 0},\n", f);
    fprintf(f, "};\nconst int fz_port_count = %d;\n", m->nports);

    const IR *ir = m->ir;
    int total = 0;
    for (int i = 0; i < ir->nrec; i++)
        total += ir->rec_len[i];
    fprintf(f, "\n/* ---- trace ---- */\n#define FZ_RECORD_LEN %d\n#define FZ_NRECORD %d\n", total, ir->nrec);
    fprintf(f, "FZ_UNUSED static const char *const fz_rec_name[%d] = {", ir->nrec + 1);
    for (int i = 0; i < ir->nrec; i++)
        fprintf(f, "\"%s\", ", ir->rec_qname[i]);
    fputs("0};\n", f);
    fprintf(f, "FZ_UNUSED static const int fz_rec_len[%d] = {", ir->nrec + 1);
    for (int i = 0; i < ir->nrec; i++)
        fprintf(f, "%d, ", ir->rec_len[i]);
    fputs("0};\n", f);
    fputs("FZ_UNUSED static inline void fz_record(double *dst)\n{\n    (void)dst;\n", f);
    int off = 0;
    for (int i = 0; i < ir->nrec; i++) {
        fprintf(f, "    for (int i = 0; i < %d; i++)\n        dst[%d + i] = (double)%s[i];\n", ir->rec_len[i], off, ir->rec_name[i]);
        off += ir->rec_len[i];
    }
    fputs("}\n", f);

    fputs("\n/* ---- state checksum (FNV-1a), for reproducibility checks ---- */\nstatic uint64_t fz_checksum(void)\n{\n"
          "    uint64_t h = 1469598103934665603ull;\n",
          f);
    for (int i = 0; i < ir->ncks; i++)
        fprintf(f, "    h = fz_fnv(h, %s, sizeof %s);\n", ir->cks[i], ir->cks[i]);
    fputs("    return h;\n}\n", f);

    /* one row per sample statement: where its slots and its shots live */
    fprintf(f, "\n/* ---- sample statements ---- */\ntypedef struct {\n    int circ, shots, nslots, nwords;\n    double *slots;\n"
               "    uint64_t *words;\n} fz_sample_t;\nFZ_UNUSED static const fz_sample_t fz_samples[%d] = {\n",
            m->nsamples + 1);
    for (int id = 0; id < m->nsamples; id++)
        for (int i = 0; i < ir->ntasks; i++)
            if (ir->tasks[i].k == TA_COLLECT && ir->tasks[i].sample_id == id) {
                const IRTask *t = &ir->tasks[i];
                fprintf(f, "    {%d, %d, %d, %d, fz_sl%d, %s},\n", t->circ, t->shots, m->circs[t->circ]->nslots, t->shots * t->W, id, t->words);
            }
    fputs("    {0, 0, 0, 0, 0, 0},\n};\n", f);
    fprintf(f, "/* sample ids in the order their results are collected within a tick */\nFZ_UNUSED static const int fz_collect_order[%d] = {",
            m->nsamples + 1);
    for (int i = 0; i < ir->ntasks; i++)
        if (ir->tasks[i].k == TA_COLLECT)
            fprintf(f, "%d, ", ir->tasks[i].sample_id);
    fputs("-1};\n", f);

    if (mode == EMIT_HOST) {
        fprintf(f, "\n/* ---- buffer directory, for the host ---- */\ntypedef struct {\n    const char *name, *source_name;\n    int type, len;\n"
                   "    void *ptr;\n} fz_bufinfo_t;\nstatic const fz_bufinfo_t fz_buffers[%d] = {\n",
                ir->nbufs + 1);
        for (int i = 0; i < ir->nbufs; i++) {
            const IRBuf *b = &ir->bufs[i];
            fprintf(f, "    {\"%s\", %s, %d, %d, (void *)%s},\n", b->name, b->qname ? xfmt("\"%s\"", b->qname) : "0", (int)b->ty, b->len,
                    b->name);
        }
        fputs("    {0, 0, 0, 0, 0},\n};\n", f);
        fprintf(f, "#define FZ_NBUFFER %d\n", ir->nbufs);
    }
}

/* ---------------------------------------------------------------- main */

void emit_c(FILE *f, Model *m, int mode)
{
    const Latency *L = &m->lat;
    const Schedule *S = &m->sched;
    const IR *ir = m->ir;
    if (!m->has_loop)
        die("%s: nothing to generate: the model has no loop block", m->file);
    fprintf(f, "/* Generated by fusec %s from %s. Do not edit.\n", FUSEC_VERSION, m->file);
    fputs(" * Layer-1 output: hardware independent. The only external symbols are\n"
          " * the fz_backend_* and fz_port_* functions declared in fz_abi.h. */\n",
          f);
    fputs("#ifndef _GNU_SOURCE\n#define _GNU_SOURCE\n#endif\n", f);
    fprintf(f, "#define FZ_MODEL_NAME \"%s\"\n", m->name);
    fputs("#define FZ_DT ", f);
    emit_double(f, m->dt);
    fprintf(f, "\n#define FZ_NCIRC %d\n#define FZ_NSAMPLE %d\n#define FZ_NPORT %d\n", m->ncircs, m->nsamples, m->nports);
    fputs("#define FZ_BUDGET_SEC ", f);
    emit_double(f, L->has_budget ? L->budget : 0.0);
    fputs("\n#define FZ_MODEL_LATENCY_SEC ", f);
    emit_double(f, S->makespan);
    {
        long ops = 0;
        for (int i = 0; i < m->nloop; i++)
            ops += m->loop[i]->ops + m->loop[i]->ops2;
        fprintf(f, "\n#define FZ_STATIC_OPS %ld\n#define FZ_OP_COST_SEC ", ops);
        emit_double(f, L->op_cost);
    }
    fprintf(f, "\n#define FZ_USES_TICK_RAND %d\n", ir->uses_tick_rand);
    if (mode == EMIT_HOST)
        fputs("#define FZ_NO_CLOCK 1\n", f);
    fputs("#include \"fz_rt.h\"\n", f);
    fputs("#if defined(__GNUC__) && __GNUC__ >= 7\n#define FZ_FALLTHROUGH __attribute__((fallthrough))\n#else\n#define FZ_FALLTHROUGH (void)0\n#endif\n", f);

    /* modelled round trip per sample statement, used by --emulate */
    fprintf(f, "\nFZ_UNUSED static const double fz_emu_sec[%d] = {", m->nsamples + 1);
    for (int id = 0; id < m->nsamples; id++)
        for (int i = 0; i < S->ntasks; i++)
            if (S->tasks[i].k == TK_SUBMIT && S->tasks[i].st->sample_id == id) {
                const Task *t = &S->tasks[i];
                emit_double(f, t->link_out + (t->remote_end - t->remote_start) + t->link_back);
                fputs(", ", f);
            }
    fputs("0.0};\n", f);

    emit_storage(f, ir);
    emit_circuits(f, m);

    fputs("\n/* ---- initial state ---- */\nstatic void fz_init(const uint64_t seed)\n{\n", f);
    fputs("    const double t = 0.0;\n    const int64_t k = 0;\n    (void)t;\n    (void)k;\n    fz_g_seed = seed;\n", f);
    emit_func(f, &ir->init, "    ");
    fputs("}\n", f);

    for (int i = 0; i < ir->nsteps; i++) {
        fprintf(f, "\n/* ---- step %d: state update, thresholds, event pathways (pre, then post), resets ---- */\n", i);
        fprintf(f, "static inline void fz_%s(const int64_t k, const double t)\n{\n    (void)k;\n    (void)t;\n", ir->steps[i].name);
        emit_func(f, &ir->steps[i], "    ");
        fputs("}\n", f);
    }
    emit_tick(f, ir, mode);
    emit_tables(f, m, mode);
    fprintf(f, "\n#include \"%s\"\n", mode == EMIT_HOST ? "fz_host.inc" : "fz_main.inc");
}
