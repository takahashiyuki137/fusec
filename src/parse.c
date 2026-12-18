/* fusec - parser for the .fz model file.
 *
 * Three embedded notations share one lexer:
 *   - neuron/synapse equations in Brian2's equation syntax,
 *   - circuits in an OpenQASM 3 subset (what Qiskit's qasm3 exporter emits),
 *   - the per-tick hybrid loop (the role a CUDA-Q kernel plus sample() plays).
 */
#include "model.h"

static void skip_sep(PS *p)
{
    for (;;) {
        Tok *t = &p->v[p->pos];
        if (t->k == T_NL || (t->k == T_P && !strcmp(t->s, ";")))
            p->pos++;
        else
            break;
    }
}

/* ------------------------------------------------------------ statements */

static int assign_op(PS *p)
{
    Tok *t = ps_peek(p);
    static const struct {
        const char *s;
        int op;
    } ops[] = {{"=", -1}, {"+=", OP_ADD}, {"-=", OP_SUB}, {"*=", OP_MUL}, {"/=", OP_DIV}, {NULL, 0}};
    if (t->k == T_P)
        for (int i = 0; ops[i].s; i++)
            if (!strcmp(t->s, ops[i].s)) {
                p->pos++;
                return ops[i].op;
            }
    die_at(t->loc, "expected an assignment operator but found %s", tok_desc(t));
}

static Assigns parse_assigns(PS *p)
{
    Assigns as = {0};
    ps_need_p(p, "{");
    int save = p->nl_sig;
    p->nl_sig = 1;
    for (;;) {
        skip_sep(p);
        if (ps_eat_p(p, "}"))
            break;
        Assign a = {0};
        a.loc = ps_peek(p)->loc;
        a.lhs = parse_postfix(p);
        a.cop = assign_op(p);
        a.rhs = parse_expr(p);
        Tok *t = ps_peek(p);
        if (!(t->k == T_NL || (t->k == T_P && (!strcmp(t->s, ";") || !strcmp(t->s, "}")))))
            die_at(t->loc, "expected ';' or end of line after statement, found %s", tok_desc(t));
        PUSH(as.v, as.n, a);
    }
    p->nl_sig = save;
    return as;
}

/* Brian2 equation block:
 *     dv/dt = (-v + I)/tau : 1 (unless refractory)
 *     I : 1
 *     g = w*2 : 1
 */
static void parse_equations(PS *p, Eq **eqs, int *neqs)
{
    ps_need_p(p, "{");
    int save = p->nl_sig;
    p->nl_sig = 1;
    for (;;) {
        skip_sep(p);
        if (ps_eat_p(p, "}"))
            break;
        Tok *t = ps_peek(p);
        if (t->k != T_ID)
            die_at(t->loc, "expected an equation but found %s", tok_desc(t));
        Eq eq = {0};
        eq.loc = t->loc;
        Tok *t1 = &p->v[p->pos + 1], *t2 = &p->v[p->pos + 2];
        if (t->s[0] == 'd' && t->s[1] && t1->k == T_P && !strcmp(t1->s, "/") && t2->k == T_ID && !strcmp(t2->s, "dt")) {
            eq.kind = EQ_DIFF;
            eq.name = xstrdup(t->s + 1);
            p->pos += 3;
            ps_need_p(p, "=");
            eq.rhs = parse_expr(p);
        } else {
            eq.name = t->s;
            p->pos++;
            if (ps_eat_p(p, "=")) {
                eq.kind = EQ_SUB;
                eq.rhs = parse_expr(p);
            } else
                eq.kind = EQ_PARAM;
        }
        ps_need_p(p, ":");
        /* unit annotation: accepted and ignored (no dimension checking) */
        int nunit = 0;
        for (;;) {
            Tok *u = &p->v[p->pos];
            if (u->k == T_NL || u->k == T_EOF || (u->k == T_P && (!strcmp(u->s, ";") || !strcmp(u->s, "}") || !strcmp(u->s, "("))))
                break;
            p->pos++;
            nunit++;
        }
        if (!nunit)
            die_at(eq.loc, "equation for '%s' needs a unit after ':' (use 1 for dimensionless)", eq.name);
        if (p->v[p->pos].k == T_P && !strcmp(p->v[p->pos].s, "(")) {
            p->pos++;
            char *flag = xstrdup("");
            for (;;) {
                Tok *u = &p->v[p->pos];
                if (u->k == T_EOF || u->k == T_NL)
                    die_at(u->loc, "unterminated flag list");
                p->pos++;
                int end = u->k == T_P && !strcmp(u->s, ")");
                if (end || (u->k == T_P && !strcmp(u->s, ","))) {
                    if (!strcmp(flag, "unless refractory"))
                        eq.unless_ref = 1;
                    else if (!strcmp(flag, "event-driven"))
                        eq.event_driven = 1;
                    else if (!strcmp(flag, "constant")) {
                    } else
                        die_at(u->loc, "equation flag '(%s)' is not supported", flag);
                    flag = xstrdup("");
                    if (end)
                        break;
                    continue;
                }
                int tight = (u->k == T_P && !strcmp(u->s, "-")) || (flag[0] && flag[strlen(flag) - 1] == '-');
                flag = xfmt("%s%s%s", flag, (flag[0] && !tight) ? " " : "", u->s);
            }
        }
        PUSH(*eqs, *neqs, eq);
    }
    p->nl_sig = save;
}

/* --------------------------------------------------------------- neurons */

static NGroup *parse_neurons(PS *p)
{
    NGroup *g = xalloc(sizeof *g);
    g->loc = ps_peek(p)->loc;
    g->name = ps_ident(p, "a neuron group name");
    ps_need_p(p, "[");
    g->n_expr = parse_expr(p);
    ps_need_p(p, "]");
    ps_need_p(p, "{");
    for (;;) {
        Tok *t = ps_peek(p);
        if (ps_eat_p(p, "}"))
            break;
        if (ps_eat_id(p, "equations"))
            parse_equations(p, &g->eqs, &g->neqs);
        else if (ps_eat_id(p, "threshold")) {
            ps_need_p(p, ":");
            g->threshold = parse_expr(p);
            ps_need_p(p, ";");
        } else if (ps_eat_id(p, "refractory")) {
            ps_need_p(p, ":");
            g->refractory = parse_expr(p);
            ps_need_p(p, ";");
        } else if (ps_eat_id(p, "method")) {
            ps_need_p(p, ":");
            g->method_loc = ps_peek(p)->loc;
            g->method = ps_ident(p, "an integration method");
            ps_need_p(p, ";");
        } else if (ps_eat_id(p, "reset"))
            g->reset = parse_assigns(p);
        else if (ps_eat_id(p, "init"))
            g->init = parse_assigns(p);
        else
            die_at(t->loc, "unexpected %s in neuron group '%s'", tok_desc(t), g->name);
    }
    return g;
}

static SGroup *parse_synapses(PS *p)
{
    SGroup *s = xalloc(sizeof *s);
    s->loc = ps_peek(p)->loc;
    s->name = ps_ident(p, "a synapse group name");
    ps_need_p(p, "(");
    s->pre_name = ps_ident(p, "the presynaptic group");
    ps_need_p(p, "->");
    s->post_name = ps_ident(p, "the postsynaptic group");
    ps_need_p(p, ")");
    ps_need_p(p, "{");
    for (;;) {
        Tok *t = ps_peek(p);
        if (ps_eat_p(p, "}"))
            break;
        if (ps_eat_id(p, "equations") || ps_eat_id(p, "model"))
            parse_equations(p, &s->eqs, &s->neqs);
        else if (ps_eat_id(p, "on_pre"))
            s->on_pre = parse_assigns(p);
        else if (ps_eat_id(p, "on_post"))
            s->on_post = parse_assigns(p);
        else if (ps_eat_id(p, "init"))
            s->init = parse_assigns(p);
        else if (ps_is_id(p, "delay") || ps_is_id(p, "delay_post")) {
            /* delay: pre pathway (as in Brian2's Synapses(..., delay=...)); delay_post: post pathway */
            int w = ps_is_id(p, "delay_post");
            p->pos++;
            ps_need_p(p, ":");
            if (s->delay_e[w])
                die_at(t->loc, "the delay of this pathway is already set");
            s->delay_e[w] = parse_expr(p);
            ps_need_p(p, ";");
        } else if (ps_eat_id(p, "connect")) {
            ps_need_p(p, ":");
            s->conn_loc = ps_peek(p)->loc;
            const char *k = ps_ident(p, "a connectivity rule");
            if (!strcmp(k, "one_to_one"))
                s->conn = CONN_ONE_TO_ONE;
            else if (!strcmp(k, "all_to_all"))
                s->conn = CONN_ALL;
            else if (!strcmp(k, "all_to_all_noself"))
                s->conn = CONN_ALL_NOSELF;
            else if (!strcmp(k, "random")) {
                s->conn = CONN_RANDOM;
                ps_need_p(p, "(");
                s->conn_p = parse_expr(p);
                ps_need_p(p, ",");
                s->conn_seed = parse_expr(p);
                ps_need_p(p, ")");
            } else if (!strcmp(k, "pairs")) {
                s->conn = CONN_PAIRS;
                ps_need_p(p, "{");
                while (!ps_eat_p(p, "}")) {
                    ps_need_p(p, "(");
                    Expr *a = parse_expr(p);
                    ps_need_p(p, ",");
                    Expr *b = parse_expr(p);
                    ps_need_p(p, ")");
                    s->pair_e = xrealloc(s->pair_e, sizeof *s->pair_e * (size_t)(2 * s->npairs + 2));
                    s->pair_e[2 * s->npairs] = a;
                    s->pair_e[2 * s->npairs + 1] = b;
                    s->npairs++;
                    ps_eat_p(p, ",");
                }
            } else
                die_at(s->conn_loc, "unknown connectivity rule '%s'", k);
            ps_need_p(p, ";");
        } else
            die_at(t->loc, "unexpected %s in synapse group '%s'", tok_desc(t), s->name);
    }
    return s;
}

/* -------------------------------------------------------------- circuits */

static QArg parse_qarg(PS *p)
{
    QArg a = {0};
    Tok *t = ps_peek(p);
    a.loc = t->loc;
    if (t->k == T_PHYS)
        die_at(t->loc, "physical qubits ($%s) are not accepted: layer 1 describes circuits on logical qubits only. "
                       "Declare a register (qubit[n] q;) and leave placement to the layer that runs the circuit",
               t->s);
    a.reg = ps_ident(p, "a register name");
    if (ps_eat_p(p, "[")) {
        p->depth++;
        a.idx = parse_expr(p);
        ps_need_p(p, "]");
        p->depth--;
    }
    return a;
}

static void skip_type_width(PS *p)
{
    if (ps_eat_p(p, "[")) {
        parse_expr(p);
        ps_need_p(p, "]");
    }
}

static int is_scalar_type(PS *p)
{
    return ps_is_id(p, "float") || ps_is_id(p, "angle") || ps_is_id(p, "int") || ps_is_id(p, "uint") || ps_is_id(p, "bool");
}

static CStmt **parse_cstmts(PS *p, int *n, int until_eof);

static CStmt *parse_cstmt(PS *p)
{
    Tok *t = ps_peek(p);
    CStmt *s = xalloc(sizeof *s);
    s->loc = t->loc;
    if (t->k == T_PHYS)
        die_at(t->loc, "physical qubits ($%s) are not accepted: layer 1 describes circuits on logical qubits only", t->s);
    if (t->k != T_ID)
        die_at(t->loc, "expected a circuit statement but found %s", tok_desc(t));

    if (ps_eat_id(p, "OPENQASM")) {
        while (!ps_eat_p(p, ";")) {
            if (ps_peek(p)->k == T_EOF)
                die_at(t->loc, "missing ';' after OPENQASM");
            p->pos++;
        }
        return NULL;
    }
    if (ps_eat_id(p, "include")) {
        Tok *f = ps_next(p);
        if (f->k != T_STR)
            die_at(f->loc, "expected a file name after include");
        ps_need_p(p, ";");
        return NULL;
    }
    if (ps_eat_id(p, "barrier")) {
        while (!ps_eat_p(p, ";")) {
            if (ps_peek(p)->k == T_EOF)
                die_at(t->loc, "missing ';' after barrier");
            p->pos++;
        }
        return NULL;
    }
    if (ps_is_id(p, "qubit") || ps_is_id(p, "bit")) {
        s->k = ps_is_id(p, "qubit") ? CS_QDECL : CS_CDECL;
        p->pos++;
        if (ps_eat_p(p, "[")) {
            s->e = parse_expr(p);
            ps_need_p(p, "]");
        }
        s->name = ps_ident(p, "a register name");
        ps_need_p(p, ";");
        return s;
    }
    if (ps_is_id(p, "qreg") || ps_is_id(p, "creg")) {
        s->k = ps_is_id(p, "qreg") ? CS_QDECL : CS_CDECL;
        p->pos++;
        s->name = ps_ident(p, "a register name");
        if (ps_eat_p(p, "[")) {
            s->e = parse_expr(p);
            ps_need_p(p, "]");
        }
        ps_need_p(p, ";");
        return s;
    }
    if (ps_eat_id(p, "input")) {
        s->k = CS_INPUT;
        if (ps_eat_id(p, "array")) {
            ps_need_p(p, "[");
            if (!is_scalar_type(p))
                die_at(ps_peek(p)->loc, "expected an element type in array[...]");
            p->pos++;
            skip_type_width(p);
            ps_need_p(p, ",");
            s->e = parse_expr(p);
            ps_need_p(p, "]");
            s->is_array = 1;
            s->name = ps_ident(p, "an input name");
        } else {
            if (!is_scalar_type(p))
                die_at(ps_peek(p)->loc, "expected a type after 'input'");
            p->pos++;
            skip_type_width(p);
            s->name = ps_ident(p, "an input name");
            if (ps_eat_p(p, "[")) { /* shorthand: input float theta[N]; */
                s->e = parse_expr(p);
                ps_need_p(p, "]");
                s->is_array = 1;
            }
        }
        ps_need_p(p, ";");
        return s;
    }
    if (ps_eat_id(p, "const")) {
        s->k = CS_CONST;
        if (is_scalar_type(p) && p->v[p->pos + 1].k != T_P) {
            p->pos++;
        } else if (is_scalar_type(p) && !strcmp(p->v[p->pos + 1].s, "[")) {
            p->pos++;
            skip_type_width(p);
        }
        s->name = ps_ident(p, "a constant name");
        ps_need_p(p, "=");
        s->e = parse_expr(p);
        ps_need_p(p, ";");
        return s;
    }
    if (ps_eat_id(p, "for")) {
        s->k = CS_FOR;
        if (is_scalar_type(p) && (p->v[p->pos + 1].k == T_ID || !strcmp(p->v[p->pos + 1].s, "["))) {
            p->pos++;
            skip_type_width(p);
        }
        s->name = ps_ident(p, "a loop variable");
        ps_need_id(p, "in");
        ps_need_p(p, "[");
        Expr *e1 = parse_expr(p);
        ps_need_p(p, ":");
        Expr *e2 = parse_expr(p);
        if (ps_eat_p(p, ":")) {
            s->lo = e1;
            s->step = e2;
            s->hi = parse_expr(p);
        } else {
            s->lo = e1;
            s->hi = e2;
        }
        ps_need_p(p, "]");
        ps_need_p(p, "{");
        s->body = parse_cstmts(p, &s->nbody, 0);
        ps_need_p(p, "}");
        return s;
    }
    if (ps_eat_id(p, "measure")) {
        s->k = CS_MEASURE;
        s->mq = parse_qarg(p);
        ps_need_p(p, "->");
        s->mc = parse_qarg(p);
        ps_need_p(p, ";");
        return s;
    }
    if (ps_eat_id(p, "gate")) { /* gate name(params) q0, q1 { calls } */
        s->k = CS_GATEDEF;
        s->name = ps_ident(p, "a gate name");
        if (ps_eat_p(p, "(")) {
            if (!ps_is_p(p, ")")) {
                do {
                    const char *n = ps_ident(p, "a parameter name");
                    PUSH(s->pnames, s->npnames, n);
                } while (ps_eat_p(p, ","));
            }
            ps_need_p(p, ")");
        }
        do {
            const char *n = ps_ident(p, "a qubit name");
            PUSH(s->qnames, s->nqnames, n);
        } while (ps_eat_p(p, ","));
        ps_need_p(p, "{");
        s->body = parse_cstmts(p, &s->nbody, 0);
        ps_need_p(p, "}");
        return s;
    }
    if (ps_eat_id(p, "reset")) {
        s->k = CS_RESET;
        s->mq = parse_qarg(p);
        ps_need_p(p, ";");
        return s;
    }
    if (ps_eat_id(p, "if")) {
        /* if (c[k]) / if (!c[k]) / if (c[k] == v) / if (c[k] != v), v in {0, 1, true, false} */
        s->k = CS_IF;
        ps_need_p(p, "(");
        int neg = ps_eat_p(p, "!");
        s->mc = parse_qarg(p);
        s->cval = 1;
        Tok *o = ps_peek(p);
        if (o->k == T_P && (!strcmp(o->s, "==") || !strcmp(o->s, "!="))) {
            p->pos++;
            Tok *v = ps_next(p);
            int val;
            if (v->k == T_NUM && (v->num == 0 || v->num == 1))
                val = (int)v->num;
            else if (v->k == T_ID && (!strcmp(v->s, "true") || !strcmp(v->s, "false")))
                val = !strcmp(v->s, "true");
            else
                die_at(v->loc, "a condition compares one classical bit with 0 or 1");
            s->cval = !strcmp(o->s, "==") ? val : !val;
        }
        if (neg)
            s->cval = !s->cval;
        ps_need_p(p, ")");
        if (ps_eat_p(p, "{")) {
            s->body = parse_cstmts(p, &s->nbody, 0);
            ps_need_p(p, "}");
        } else {
            CStmt *one = parse_cstmt(p);
            if (one)
                PUSH(s->body, s->nbody, one);
        }
        if (ps_eat_id(p, "else")) {
            if (ps_eat_p(p, "{")) {
                s->ebody = parse_cstmts(p, &s->nebody, 0);
                ps_need_p(p, "}");
            } else {
                CStmt *one = parse_cstmt(p);
                if (one)
                    PUSH(s->ebody, s->nebody, one);
            }
        }
        return s;
    }
    static const char *const unsupported[] = {"while", "def", "defcal", "delay", "box", "let", "ctrl", "inv",
                                              "negctrl", "output", "extern", "cal", "switch", "return", "pow", NULL};
    for (int i = 0; unsupported[i]; i++)
        if (!strcmp(t->s, unsupported[i]))
            die_at(t->loc, "OpenQASM '%s' is outside the supported subset", t->s);

    /* "c = measure q;" / "c[i] = measure q[i];" versus a gate call */
    int save = p->pos;
    Tok *t1 = &p->v[p->pos + 1];
    if (t1->k == T_P && (!strcmp(t1->s, "=") || !strcmp(t1->s, "["))) {
        QArg c = parse_qarg(p);
        if (ps_eat_p(p, "=")) {
            ps_need_id(p, "measure");
            s->k = CS_MEASURE;
            s->mc = c;
            s->mq = parse_qarg(p);
            ps_need_p(p, ";");
            return s;
        }
        p->pos = save;
    }
    s->k = CS_GATE;
    s->name = ps_ident(p, "a gate name");
    if (ps_eat_p(p, "(")) {
        p->depth++;
        if (!ps_is_p(p, ")")) {
            do {
                Expr *a = parse_expr(p);
                PUSH(s->angles, s->nangles, a);
            } while (ps_eat_p(p, ","));
        }
        ps_need_p(p, ")");
        p->depth--;
    }
    do {
        QArg a = parse_qarg(p);
        PUSH(s->qargs, s->nqargs, a);
    } while (ps_eat_p(p, ","));
    ps_need_p(p, ";");
    return s;
}

static CStmt **parse_cstmts(PS *p, int *n, int until_eof)
{
    CStmt **v = NULL;
    for (;;) {
        Tok *t = ps_peek(p);
        if (t->k == T_EOF) {
            if (until_eof)
                break;
            die_at(t->loc, "unterminated block (missing '}')");
        }
        if (!until_eof && ps_is_p(p, "}"))
            break;
        if (ps_eat_p(p, ";"))
            continue;
        CStmt *s = parse_cstmt(p);
        if (s)
            PUSH(v, *n, s);
    }
    return v;
}

static char *dir_of(const char *path)
{
    const char *slash = strrchr(path, '/');
#ifdef _WIN32
    /* On Windows both separators count, and the directory of "C:x.fz" is "C:." (drive-relative). */
    const char *bs = strrchr(path, '\\');
    if (bs && (!slash || bs > slash))
        slash = bs;
    if (!slash && path[0] && path[1] == ':')
        return xfmt("%.2s.", path);
#endif
    if (!slash)
        return xstrdup(".");
    return xstrndup(path, (size_t)(slash - path));
}

/* Resolve a file named in a model (include, circuit ... from) against dir.
   On Linux only a leading '/' makes a name absolute (a backslash is an
   ordinary filename character).  On Windows a leading '/' or '\\' (UNC
   paths included) or a drive letter ("C:\\x.fz", "C:/x.fz") also does. */
static char *path_rel(const char *dir, const char *name)
{
#ifdef _WIN32
    if (name[0] == '/' || name[0] == '\\' ||
        (((name[0] >= 'A' && name[0] <= 'Z') || (name[0] >= 'a' && name[0] <= 'z')) && name[1] == ':'))
        return xstrdup(name);
#else
    if (name[0] == '/')
        return xstrdup(name);
#endif
    return xfmt("%s/%s", dir, name);
}

static Circuit *parse_circuit(PS *p, Model *m)
{
    Circuit *c = xalloc(sizeof *c);
    c->loc = ps_peek(p)->loc;
    c->name = ps_ident(p, "a circuit name");
    if (ps_eat_id(p, "on"))
        c->site = ps_ident(p, "a target/site name");
    if (ps_eat_id(p, "from")) {
        Tok *f = ps_next(p);
        if (f->k != T_STR)
            die_at(f->loc, "expected a file name after 'from'");
        ps_need_p(p, ";");
        char *path = path_rel(dir_of(c->loc.file), f->s);
        char *src = read_file(path);
        Toks ts = lex_source(path, src);
        PS q = {ts.v, ts.n, 0, 0, 0};
        c->body = parse_cstmts(&q, &c->nbody, 1);
        return c;
    }
    ps_need_p(p, "{");
    c->body = parse_cstmts(p, &c->nbody, 0);
    ps_need_p(p, "}");
    return c;
}

/* ------------------------------------------------------------------ loop */

static LStmt *parse_lstmt(PS *p)
{
    LStmt *s = xalloc(sizeof *s);
    Tok *t = ps_peek(p);
    s->loc = t->loc;
    if (ps_eat_id(p, "step")) {
        s->k = LS_STEP;
        if (!ps_is_p(p, ";")) {
            do {
                const char *n = ps_ident(p, "a group name");
                PUSH(s->step_names, s->nstep_names, n);
            } while (ps_eat_p(p, ","));
        }
        ps_need_p(p, ";");
        return s;
    }
    if (ps_is_id(p, "recv") || ps_is_id(p, "send")) {
        s->k = ps_is_id(p, "recv") ? LS_RECV : LS_SEND;
        p->pos++;
        s->port_name = ps_ident(p, "a port name");
        ps_need_p(p, ";");
        return s;
    }
    if (ps_eat_id(p, "let")) {
        s->k = LS_LET;
        s->name = ps_ident(p, "a name");
        ps_need_p(p, "=");
        s->rhs = parse_expr(p);
        ps_need_p(p, ";");
        return s;
    }
    Tok *t1 = &p->v[p->pos + 1], *t2 = &p->v[p->pos + 2];
    int single = t->k == T_ID && t1->k == T_P && !strcmp(t1->s, "=") && t2->k == T_ID && !strcmp(t2->s, "sample");
    int block = t->k == T_ID && !strcmp(t->s, "sample") && t1->k == T_ID;
    if (single || block) {
        /*   m = sample qc(th) shots S [readout [len] expr];
         *   sample qc(th) shots S { m = b[i]; zz[n] = expr; }      (one set of shots, several readouts) */
        const char *name = NULL;
        Expr *ro = NULL, *ro_len = NULL;
        s->k = LS_SAMPLE;
        if (single) {
            name = t->s;
            p->pos += 3;
        } else
            p->pos += 1;
        s->circ_name = ps_ident(p, "a circuit name");
        ps_need_p(p, "(");
        if (!ps_is_p(p, ")")) {
            do {
                Expr *a = parse_postfix(p);
                PUSH(s->args, s->nargs, a);
            } while (ps_eat_p(p, ","));
        }
        ps_need_p(p, ")");
        ps_need_id(p, "shots");
        s->shots_e = parse_expr(p);
        if (single) {
            if (ps_eat_id(p, "readout")) {
                if (ps_eat_p(p, "[")) {
                    ro_len = parse_expr(p);
                    ps_need_p(p, "]");
                }
                ro = parse_expr(p);
            }
            ps_need_p(p, ";");
            s->name = name;
            int n0 = 0, n1 = 0, n2 = 0;
            PUSH(s->ro_name, n0, name);
            PUSH(s->ro_e, n1, ro);
            PUSH(s->ro_len_e, n2, ro_len);
            s->nro = 1;
            return s;
        }
        ps_need_p(p, "{");
        while (!ps_eat_p(p, "}")) {
            if (ps_eat_p(p, ";"))
                continue;
            name = ps_ident(p, "a readout name");
            ro_len = NULL;
            if (ps_eat_p(p, "[")) {
                ro_len = parse_expr(p);
                ps_need_p(p, "]");
            }
            ps_need_p(p, "=");
            ro = parse_expr(p);
            ps_need_p(p, ";");
            int n0 = s->nro, n1 = s->nro, n2 = s->nro;
            PUSH(s->ro_name, n0, name);
            PUSH(s->ro_e, n1, ro);
            PUSH(s->ro_len_e, n2, ro_len);
            s->nro++;
        }
        if (!s->nro)
            die_at(s->loc, "a sample block needs at least one readout");
        s->name = s->ro_name[0];
        return s;
    }
    s->k = LS_ASSIGN;
    s->as.loc = t->loc;
    s->as.lhs = parse_postfix(p);
    s->as.cop = assign_op(p);
    s->as.rhs = parse_expr(p);
    ps_need_p(p, ";");
    return s;
}

static void parse_latency(PS *p, Model *m)
{
    Latency *L = &m->lat;
    L->present = 1;
    ps_need_p(p, "{");
    while (!ps_eat_p(p, "}")) {
        Tok *t = ps_peek(p);
        if (ps_eat_id(p, "site")) {
            do {
                const char *s = ps_ident(p, "a site name");
                PUSH(L->sites, L->nsites, s);
            } while (ps_eat_p(p, ","));
        } else if (ps_eat_id(p, "home")) {
            L->home = ps_ident(p, "a site name");
        } else if (ps_eat_id(p, "link")) {
            Link k = {0};
            k.loc = t->loc;
            k.from = ps_ident(p, "a site name");
            ps_need_p(p, "->");
            k.to = ps_ident(p, "a site name");
            ps_need_p(p, "=");
            k.v = const_eval(m, parse_expr(p), "link latency");
            PUSH(L->links, L->nlinks, k);
        } else if (ps_eat_id(p, "cost")) {
            if (ps_eat_id(p, "sample")) {
                SampleCost c = {0};
                c.loc = t->loc;
                c.circ = ps_ident(p, "a circuit name");
                ps_need_p(p, "=");
                c.e = parse_expr(p);
                PUSH(L->scost, L->nscost, c);
            } else if (ps_eat_id(p, "op")) {
                ps_need_p(p, "=");
                L->op_cost = const_eval(m, parse_expr(p), "op cost");
                L->op_cost_set = 1;
            } else
                die_at(ps_peek(p)->loc, "expected 'sample <circuit>' or 'op' after 'cost'");
        } else if (ps_eat_id(p, "margin")) {
            ps_need_p(p, "=");
            L->margin = const_eval(m, parse_expr(p), "margin");
        } else
            die_at(t->loc, "unexpected %s in latency block", tok_desc(t));
        ps_need_p(p, ";");
    }
}

/* -------------------------------------------------------------- generate
 *
 *   for L in [1:4] { neurons G@L[N] { ... } }
 *   for L in [1:3] { synapses S@L (G@L -> G@(L+1)) { ... } }
 *
 * expands its body once per value, at token level: the loop variable becomes
 * a number and name@value (or name@(expression)) becomes one identifier.
 * Available at the top level and inside the loop block.
 */

typedef struct {
    Tok *body;
    int n;
    const char *var;
    long lo, hi, step;
    Loc loc;
} Gen;

static Gen parse_gen_head(Model *m, PS *p, Loc loc)
{
    Gen g = {0};
    g.loc = loc;
    g.var = ps_ident(p, "a loop variable");
    check_name(g.var, loc, "loop variable");
    ps_need_id(p, "in");
    ps_need_p(p, "[");
    Expr *e1 = parse_expr(p);
    ps_need_p(p, ":");
    Expr *e2 = parse_expr(p);
    g.step = 1;
    if (ps_eat_p(p, ":")) {
        g.lo = const_int(m, e1, "loop bound");
        g.step = const_int(m, e2, "loop step");
        g.hi = const_int(m, parse_expr(p), "loop bound");
    } else {
        g.lo = const_int(m, e1, "loop bound");
        g.hi = const_int(m, e2, "loop bound");
    }
    ps_need_p(p, "]");
    if (g.step == 0)
        die_at(loc, "loop step must not be zero");
    if ((g.hi - g.lo) / g.step > 100000)
        die_at(loc, "for loop has too many iterations");
    ps_need_p(p, "{");
    int depth = 1, start = p->pos;
    while (depth > 0) {
        Tok *t = &p->v[p->pos];
        if (t->k == T_EOF)
            die_at(loc, "unterminated for block (missing '}')");
        if (t->k == T_P && !strcmp(t->s, "{"))
            depth++;
        else if (t->k == T_P && !strcmp(t->s, "}"))
            depth--;
        p->pos++;
    }
    g.body = &p->v[start];
    g.n = p->pos - 1 - start;
    return g;
}

/* One expansion of the body for loop value v, terminated like a token file. */
static PS gen_instance(Model *m, const Gen *g, long v)
{
    Tok *out = NULL;
    int n = 0;
    for (int i = 0; i < g->n; i++) {
        Tok t = g->body[i];
        if (t.k == T_ID && !strcmp(t.s, g->var)) {
            /* a nested loop that reuses the name hides the outer variable */
            if (i > 0 && g->body[i - 1].k == T_ID && !strcmp(g->body[i - 1].s, "for"))
                die_at(t.loc, "the loop variable '%s' is already in use by an enclosing for", g->var);
            t.k = T_NUM;
            t.num = (double)v;
            t.is_int = 1;
            t.s = xfmt("%ld", v);
        }
        PUSH(out, n, t);
    }
    Tok eof = {T_EOF, "end of for body", 0, 0, g->loc};
    for (int i = 0; i < 4; i++)
        PUSH(out, n, eof);
    n -= 4;
    /* name@number and name@(constant expression) */
    Tok *res = NULL;
    int rn = 0;
    for (int i = 0; i < n; i++) {
        Tok t = out[i];
        while (t.k == T_ID && out[i + 1].k == T_P && !strcmp(out[i + 1].s, "@")) {
            long val;
            if (out[i + 2].k == T_NUM && out[i + 2].is_int) {
                val = (long)out[i + 2].num;
                i += 2;
            } else if (out[i + 2].k == T_P && !strcmp(out[i + 2].s, "(")) {
                /* exactly the parenthesised expression: what follows the ')' belongs to the declaration */
                int cl = i + 3, depth = 1;
                for (; cl < n && depth > 0; cl++) {
                    if (out[cl].k == T_P && !strcmp(out[cl].s, "("))
                        depth++;
                    else if (out[cl].k == T_P && !strcmp(out[cl].s, ")"))
                        depth--;
                }
                if (depth != 0)
                    die_at(out[i + 2].loc, "unterminated '(' after '@'");
                Tok *sub = NULL;
                int sn = 0;
                for (int j = i + 3; j < cl - 1; j++)
                    PUSH(sub, sn, out[j]);
                for (int j = 0; j < 4; j++)
                    PUSH(sub, sn, eof);
                PS q = {sub, sn, 0, 0, 0};
                Expr *e = parse_expr(&q);
                if (ps_peek(&q)->k != T_EOF)
                    die_at(ps_peek(&q)->loc, "unexpected %s in the expression after '@'", tok_desc(ps_peek(&q)));
                val = const_int(m, e, "the value after '@'");
                i = cl - 1;
            } else
                die_at(out[i + 1].loc, "'@' must be followed by an integer or a parenthesised constant expression");
            if (val < 0)
                die_at(out[i].loc, "the value after '@' must not be negative (got %ld)", val);
            t.s = xfmt("%s%ld", t.s, val);
        }
        PUSH(res, rn, t);
    }
    for (int i = 0; i < 4; i++)
        PUSH(res, rn, eof);
    PS q = {res, rn, 0, 0, 0};
    return q;
}

static void parse_loop_body(Model *m, PS *p, int until_eof, Loc open);

static void parse_loop_body(Model *m, PS *p, int until_eof, Loc open)
{
    for (;;) {
        Tok *t = ps_peek(p);
        if (t->k == T_EOF) {
            if (until_eof)
                return;
            die_at(open, "unterminated loop block");
        }
        if (!until_eof && ps_eat_p(p, "}"))
            return;
        if (ps_eat_p(p, ";"))
            continue;
        if (t->k == T_ID && !strcmp(t->s, "for")) {
            p->pos++;
            Gen g = parse_gen_head(m, p, t->loc);
            for (long v = g.lo; g.step > 0 ? v <= g.hi : v >= g.hi; v += g.step) {
                PS q = gen_instance(m, &g, v);
                parse_loop_body(m, &q, 1, t->loc);
            }
            continue;
        }
        LStmt *s = parse_lstmt(p);
        s->idx = m->nloop;
        PUSH(m->loop, m->nloop, s);
    }
}

/* ------------------------------------------------------------- top level */

static void parse_file(Model *m, const char *path, int depth);

static void parse_decls(Model *m, PS *p, const char *path, int depth)
{
    for (;;) {
        Tok *t = ps_peek(p);
        if (t->k == T_EOF)
            break;
        if (ps_eat_p(p, ";"))
            continue;
        if (t->k != T_ID)
            die_at(t->loc, "expected a declaration but found %s", tok_desc(t));
        if (ps_eat_id(p, "include")) { /* include "file.fz"; relative to the including file */
            Tok *f = ps_next(p);
            if (f->k != T_STR)
                die_at(f->loc, "expected a file name after 'include'");
            ps_need_p(p, ";");
            parse_file(m, path_rel(dir_of(path), f->s), depth + 1);
        } else if (ps_eat_id(p, "for")) {
            Gen g = parse_gen_head(m, p, t->loc);
            for (long v = g.lo; g.step > 0 ? v <= g.hi : v >= g.hi; v += g.step) {
                PS q = gen_instance(m, &g, v);
                parse_decls(m, &q, path, depth);
            }
        } else if (ps_eat_id(p, "model")) {
            m->name = ps_ident(p, "a model name");
            ps_need_p(p, ";");
        } else if (ps_eat_id(p, "const")) {
            ConstDef c = {0};
            c.loc = ps_peek(p)->loc;
            c.name = ps_ident(p, "a constant name");
            check_name(c.name, c.loc, "constant");
            ps_need_p(p, "=");
            double v;
            if (model_const(m, c.name, &v))
                die_at(c.loc, "constant '%s' is already defined", c.name);
            c.val = const_eval(m, parse_expr(p), "constant");
            ps_need_p(p, ";");
            PUSH(m->consts, m->nconsts, c);
        } else if (ps_is_id(p, "dt") && p->v[p->pos + 1].k == T_P && !strcmp(p->v[p->pos + 1].s, "=")) {
            p->pos += 2;
            if (m->has_dt)
                die_at(t->loc, "dt is already defined");
            m->dt = const_eval(m, parse_expr(p), "dt");
            if (!(m->dt > 0) || isinf(m->dt))
                die_at(t->loc, "dt must be positive and finite");
            m->has_dt = 1;
            ps_need_p(p, ";");
        } else if (ps_eat_id(p, "neurons")) {
            NGroup *g = parse_neurons(p);
            PUSH(m->groups, m->ngroups, g);
        } else if (ps_eat_id(p, "synapses")) {
            SGroup *s = parse_synapses(p);
            PUSH(m->syns, m->nsyns, s);
        } else if (ps_eat_id(p, "target")) {
            die_at(t->loc, "'target' blocks were removed in fusec 0.2: a gate basis and a coupling map describe a device, and "
                           "device-shaped settings are outside layer 1. Circuits stay logical; 'circuit NAME on SITE' still "
                           "places a circuit on a site of the latency model");
        } else if (ps_eat_id(p, "circuit")) {
            Circuit *c = parse_circuit(p, m);
            c->id = m->ncircs;
            PUSH(m->circs, m->ncircs, c);
        } else if (ps_eat_id(p, "state")) {
            Vec *v = xalloc(sizeof *v);
            v->loc = ps_peek(p)->loc;
            v->qname = ps_ident(p, "a state name");
            v->kind = VK_STATE;
            v->len = 1;
            Expr *len_e = NULL;
            if (ps_eat_p(p, "[")) {
                len_e = parse_expr(p);
                ps_need_p(p, "]");
            }
            if (len_e) {
                long n = const_int(m, len_e, "state length");
                if (n < 1 || n > 1000000)
                    die_at(v->loc, "state '%s': length must be between 1 and 1000000", v->qname);
                v->len = (int)n;
            }
            ps_need_p(p, "=");
            v->init = parse_expr(p);
            ps_need_p(p, ";");
            PUSH(m->vecs, m->nvecs, v);
        } else if (ps_eat_id(p, "port")) {
            Port *o = xalloc(sizeof *o);
            o->loc = t->loc;
            if (ps_eat_id(p, "in"))
                o->dir = 0;
            else if (ps_eat_id(p, "out"))
                o->dir = 1;
            else
                die_at(ps_peek(p)->loc, "expected 'in' or 'out' after 'port'");
            o->name = ps_ident(p, "a port name");
            ps_need_p(p, "[");
            o->len_e = parse_expr(p);
            ps_need_p(p, "]");
            if (ps_eat_p(p, ":")) {
                const char *ty = ps_ident(p, "an element type");
                if (!strcmp(ty, "bit"))
                    o->is_bit = 1;
                else if (strcmp(ty, "f64"))
                    die_at(o->loc, "port element type must be f64 or bit");
            }
            if (o->dir == 0)
                ps_need_id(p, "from");
            else
                ps_need_id(p, "to");
            o->site = ps_ident(p, "a site name");
            ps_need_p(p, ";");
            o->id = m->nports;
            PUSH(m->ports, m->nports, o);
        } else if (ps_eat_id(p, "loop")) {
            if (m->has_loop)
                die_at(t->loc, "only one loop block is allowed");
            m->has_loop = 1;
            m->loop_loc = t->loc;
            ps_need_p(p, "{");
            parse_loop_body(m, p, 0, t->loc);
        } else if (ps_eat_id(p, "latency")) {
            parse_latency(p, m);
        } else if (ps_eat_id(p, "budget")) {
            ps_need_id(p, "tick");
            ps_need_p(p, "<=");
            m->lat.budget = const_eval(m, parse_expr(p), "budget");
            m->lat.has_budget = 1;
            m->lat.budget_loc = t->loc;
            ps_need_p(p, ";");
        } else if (ps_eat_id(p, "deadline")) {
            Deadline d = {0};
            d.loc = t->loc;
            d.port = ps_ident(p, "a port name");
            ps_need_p(p, "<=");
            d.v = const_eval(m, parse_expr(p), "deadline");
            ps_need_p(p, ";");
            PUSH(m->lat.deadlines, m->lat.ndeadlines, d);
        } else if (ps_eat_id(p, "record")) {
            do {
                Expr *e = parse_postfix(p);
                PUSH(m->record_e, m->nrecords, e);
            } while (ps_eat_p(p, ","));
            ps_need_p(p, ";");
        } else
            die_at(t->loc, "unknown declaration '%s'", t->s);
    }
}

static void parse_file(Model *m, const char *path, int depth)
{
    if (depth > 16)
        die("include files are nested too deeply at '%s' (does a file include itself?)", path);
    char *src = read_file(path);
    Toks ts = lex_source(path, src);
    PS ps = {ts.v, ts.n, 0, 0, 0};
    parse_decls(m, &ps, path, depth);
}

Model *parse_model(const char *path)
{
    Model *m = xalloc(sizeof *m);
    m->file = path;
    m->name = "model";
    parse_file(m, path, 0);
    return m;
}
