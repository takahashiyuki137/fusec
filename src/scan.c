/* scan.c - "fusec scan": a single-purpose static detector for existing Python
 * hybrid code (Qiskit, CUDA-Q, Brian2, CuPy, PyTorch).
 *
 * It looks for one family of problems only: cost and measurement errors at
 * the boundary between the Python host and whatever executes the heavy part
 * (a quantum backend, a simulator, a GPU):
 *
 *   R  host round trips repeated by a loop
 *   T  data moved between host and device inside a loop
 *   M  timed regions that do not contain what the number will be read as
 *
 * The files are read as text. Nothing is imported, executed or sent
 * anywhere; no library needs to be installed. The analysis is local to one
 * file and deliberately approximate: a tokenizer, the block structure given
 * by indentation, call chains, and a few flow-insensitive facts about names.
 * What that can and cannot see is described in docs/SCAN.md.
 */
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <limits.h>
#include <dirent.h>
#include <sys/stat.h>

#include "model.h"

/* ------------------------------------------------------------------ */
/* tokens                                                              */
/* ------------------------------------------------------------------ */
enum { K_NAME, K_NUM, K_STR, K_OP, K_NL, K_EOF };

typedef struct {
    const char *s;
    int len, line, col;
    int match;  /* matching bracket, or -1 */
    int up;     /* innermost enclosing opening bracket, or -1 */
    int id;     /* interned id for K_NAME, else -1 */
    int indent; /* indentation when this is the first token of a logical line, else -1 */
    unsigned char k;
    unsigned char comp; /* on an opening bracket: it directly contains a 'for' (comprehension) */
    int av;     /* on the name 'self' followed by '.name': the id of the text "self.name", else -1 */
} Tk;

enum { S_SIMPLE, S_FOR, S_WHILE, S_DEF, S_CLASS, S_WITH, S_IF, S_ELIF, S_ELSE, S_TRY, S_EXCEPT, S_FINALLY, S_BLOCK, S_DECOR, S_IMPORT };

typedef struct {
    int a, b;   /* tokens; for a compound statement the header without its final ':' */
    int kw;     /* leading keyword token (after 'async'); == a for simple statements */
    int line, indent;
    int parent; /* enclosing compound statement, -1 at module level */
    int end;    /* one past the last statement of the subtree (statements are in source order) */
    int func;   /* enclosing def, -1 */
    int cls;    /* enclosing class, -1 */
    int loop;   /* innermost for/while of the same function that repeats this statement, -1 */
    int c0, c1; /* calls made by this statement */
    int eq;     /* last top-level '=' or augmented assignment operator, -1 if none */
    unsigned char kind, aug;
} St;

/* what a value is, as far as the names tell (bit set) */
enum {
    V_BACKEND = 1 << 0,  /* something circuits are run on */
    V_PRIM = 1 << 1,     /* sampler / estimator primitive */
    V_JOB = 1 << 2,      /* handle of a submitted, possibly unfinished execution */
    V_RESULT = 1 << 3,   /* result of an execution */
    V_CUPY = 1 << 4,     /* array on a GPU (CuPy) */
    V_TGPU = 1 << 5,     /* tensor on a GPU (PyTorch) */
    V_TIMER = 1 << 6,    /* a clock reading */
    V_CIRC = 1 << 7,     /* circuit object */
    V_PM = 1 << 8,       /* pass manager */
    V_EXECUTOR = 1 << 9, /* thread / process pool */
    V_SESSION = 1 << 10,
    V_STATE = 1 << 11,   /* full quantum state */
    V_BRIAN = 1 << 12,   /* Brian2 object (group, synapses, network, monitor) */
    V_CTIMER = 1 << 13,  /* a CPU-time clock reading (process_time) */
    V_WTIMER = 1 << 14,  /* a wall-clock reading that is not monotonic (time.time, datetime.now) */
    V_DEVICE = 1 << 15,  /* torch.device / a "cuda" device name */
    V_HOST = 1 << 16,    /* array or tensor known to be in host memory (made by NumPy, or by PyTorch without a device) */
    V_DERIVED = 1 << 17  /* an object built from a primitive or a backend (a gradient, a fidelity, ...): its run() executes through it */
};

/* what a call does */
enum {
    C_EXEC = 1 << 0,      /* runs circuits: one host round trip */
    C_ASYNC = 1 << 1,     /* returns before the work is done */
    C_WAIT = 1 << 2,      /* blocks until an asynchronous execution is done (.result(), .get()) */
    C_PREP = 1 << 3,      /* preparation that does not depend on the data of one iteration */
    C_BUILD = 1 << 4,     /* builds a circuit object */
    C_DOWN = 1 << 5,      /* device -> host transfer (and synchronisation) */
    C_UP = 1 << 6,        /* host -> device transfer */
    C_STATE = 1 << 7,     /* brings a full state to the host */
    C_CLOCK = 1 << 8,     /* reads a clock */
    C_SYNC = 1 << 9,      /* explicit device synchronisation */
    C_GPUOP = 1 << 10,    /* queues work on a GPU */
    C_PURE = 1 << 11,     /* known not to read or change program state that matters here */
    C_BIND = 1 << 12,     /* binds parameter values into a circuit */
    C_POST = 1 << 13,     /* converts a result on the host (get_counts, get_memory, ...) */
    C_HEUR = 1 << 14,     /* recognised by the receiver's name only */
    C_DRIVER = 1 << 15,   /* calls a function argument repeatedly (optimiser, scheduler) */
    C_STEP = 1 << 16,     /* Brian2 run(): advances every object of the network */
    C_REPORTED = 1 << 17, /* reads a time reported by the executing side */
    C_TORCH = 1 << 18     /* about a PyTorch tensor: whether it is on a GPU is decided when the program runs */
};

typedef struct {
    int st, root, open, close, name_tok;
    int prev; /* previous call of the same chain, -1 */
    int nseg;
    int comp; /* bracket of the comprehension that repeats this call, -1 */
    int fn;   /* def in this file the call resolves to, -1 */
    char *path, *recv;
    const char *canon;
    unsigned ret, flags;
} Call;

typedef struct {
    int st;         /* the def statement */
    int name;       /* id */
    int cls;
    int *par, npar; /* parameter ids */
    unsigned char netop, callback, has_exec, kernel, has_wait;
    int rep_line;   /* line that makes the function a repeated callee (decorator or driver call) */
    const char *rep_why;
    int rep_from;   /* a call in repeated code that calls this function, -1 */
    int reps[4], nrep; /* up to four such calls */
} Fn;

typedef struct {
    unsigned long long *key;
    unsigned *val;
    int cap, n, changed;
} KMap;

typedef struct {
    const char *path;
    char *src;
    Tk *t;
    int nt;
    char **idn;
    int nid, *htab, hcap;
    St *st;
    int nst;
    Call *c;
    int nc;
    Fn *fn;
    int nfn;
    const char **alias; /* per id: canonical dotted prefix from the imports */
    int nalias;
    char **stars;       /* modules imported with * */
    int nstars;
    unsigned char has_brian, has_qiskit, has_cudaq, has_cupy, has_torch;
    int nlines, truncated;
    KMap loc;           /* (function, name) -> variable number + 1, for names that are local to a function */
    KMap cv;            /* (bracket of a comprehension, name) -> variable number + 1, for the names the comprehension binds */
    int nvar;           /* variables: the names at module level, then the locals of every function */
    unsigned char *obj; /* per variable: it may hold an object (assigned from a call or a container, or a parameter) */
    unsigned char *isattr; /* per variable: it is an attribute of the object a method works on ("self.name") */
    int *vfunc;            /* per variable: the def it is local to, -1 for the others */
    unsigned char *attr_set; /* per variable: "self.name" is assigned somewhere in the file (so it is data, not an inherited method) */
    int self_id;
} SF;

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */
static int is_op(const Tk *t, const char *w)
{
    const size_t n = strlen(w);
    return t->k == K_OP && (size_t)t->len == n && !memcmp(t->s, w, n);
}

static int kw_is(const Tk *t, const char *w)
{
    const size_t n = strlen(w);
    return t->k == K_NAME && (size_t)t->len == n && !memcmp(t->s, w, n);
}

static int starts(const char *s, const char *p) { return !strncmp(s, p, strlen(p)); }

static const char *last_seg(const char *s)
{
    const char *d = strrchr(s, '.');
    return d ? d + 1 : s;
}

static int seg_is(const char *canon, const char *name) { return !strcmp(last_seg(canon), name); }

static int one_of_names(const char *s, const char *const *list)
{
    for (; *list; list++)
        if (!strcmp(s, *list))
            return 1;
    return 0;
}

static int is_pykw(const Tk *t)
{
    static const char *const kws[] = {"False",  "None",   "True",  "and",    "as",       "assert", "async", "await",  "break",
                                      "class",  "continue", "def", "del",    "elif",     "else",   "except", "finally", "for",
                                      "from",   "global", "if",    "import", "in",       "is",     "lambda", "nonlocal", "not",
                                      "or",     "pass",   "raise", "return", "try",      "while",  "with",   "yield",   NULL};
    if (t->k != K_NAME || t->len > 8)
        return 0;
    for (const char *const *k = kws; *k; k++)
        if (kw_is(t, *k))
            return 1;
    return 0;
}

static unsigned hash_bytes(const char *s, int n)
{
    unsigned h = 2166136261u;
    for (int i = 0; i < n; i++)
        h = (h ^ (unsigned char)s[i]) * 16777619u;
    return h;
}

static int intern(SF *f, const char *s, int n)
{
    if (f->nid * 2 >= f->hcap) {
        const int cap = f->hcap ? f->hcap * 2 : 1024;
        int *tab = xalloc(sizeof *tab * (size_t)cap);
        for (int i = 0; i < cap; i++)
            tab[i] = -1;
        for (int i = 0; i < f->nid; i++) {
            unsigned h = hash_bytes(f->idn[i], (int)strlen(f->idn[i])) & (unsigned)(cap - 1);
            while (tab[h] >= 0)
                h = (h + 1) & (unsigned)(cap - 1);
            tab[h] = i;
        }
        free(f->htab);
        f->htab = tab;
        f->hcap = cap;
    }
    unsigned h = hash_bytes(s, n) & (unsigned)(f->hcap - 1);
    while (f->htab[h] >= 0) {
        const char *o = f->idn[f->htab[h]];
        if (!strncmp(o, s, (size_t)n) && !o[n])
            return f->htab[h];
        h = (h + 1) & (unsigned)(f->hcap - 1);
    }
    f->htab[h] = f->nid;
    PUSH(f->idn, f->nid, xstrndup(s, (size_t)n));
    return f->nid - 1;
}

/* ------------------------------------------------------------------ */
/* tokenizer                                                           */
/* ------------------------------------------------------------------ */
static const char *skip_string(const char *q, int isf, int *nl)
{
    const char qc = *q;
    const int triple = q[1] == qc && q[2] == qc;
    q += triple ? 3 : 1;
    while (*q) {
        if (*q == '\\' && q[1]) {
            if (q[1] == '\n')
                (*nl)++;
            q += 2;
        } else if (*q == '\n') {
            if (!triple)
                return q; /* unterminated: the string ends with its line */
            (*nl)++;
            q++;
        } else if (*q == qc) {
            if (!triple)
                return q + 1;
            if (q[1] == qc && q[2] == qc)
                return q + 3;
            q++;
        } else if (isf && *q == '{') {
            if (q[1] == '{') {
                q += 2;
                continue;
            }
            int d = 1;
            q++;
            while (*q && d > 0) {
                if (*q == '\n') {
                    if (!triple)
                        return q;
                    (*nl)++;
                    q++;
                } else if (*q == '"' || *q == '\'') {
                    const char *e = skip_string(q, 0, nl);
                    q = e > q ? e : q + 1;
                } else {
                    d += *q == '{';
                    d -= *q == '}';
                    q++;
                }
            }
        } else
            q++;
    }
    return q;
}

#define SCAN_MAX_TOKENS 3000000

static void lex(SF *f)
{
    const char *p = f->src, *ls = p;
    int line = 1, cont = 0, has_tok = 0, pending = -1, at_bol = 1;
    int *stk = NULL, ns = 0;
    if ((unsigned char)p[0] == 0xEF && (unsigned char)p[1] == 0xBB && (unsigned char)p[2] == 0xBF)
        p += 3;
#define ADD(kind, start, length)                                                                            \
    do {                                                                                                    \
        Tk tk_ = {(start), (int)(length), line, (int)((start)-ls), -1, ns ? stk[ns - 1] : -1, -1, pending, (kind), 0, -1}; \
        pending = -1;                                                                                       \
        has_tok = 1;                                                                                        \
        PUSH(f->t, f->nt, tk_);                                                                             \
    } while (0)
    for (;;) {
        if (f->nt > SCAN_MAX_TOKENS) {
            f->truncated = 1;
            break;
        }
        if (at_bol) {
            at_bol = 0;
            ls = p;
            if (ns == 0 && !cont) {
                int ind = 0;
                const char *q = p;
                for (; *q == ' ' || *q == '\t' || *q == '\f'; q++)
                    ind = *q == '\t' ? (ind / 8 + 1) * 8 : ind + (*q == ' ');
                if (*q && *q != '\n' && *q != '\r' && *q != '#')
                    pending = ind;
            }
            cont = 0;
        }
        const unsigned char ch = (unsigned char)*p;
        if (!ch)
            break;
        if (ch == '\n') {
            if (ns == 0 && has_tok) {
                ADD(K_NL, p, 1);
                has_tok = 0;
            }
            p++, line++, at_bol = 1;
            continue;
        }
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\f') {
            p++;
            continue;
        }
        if (ch == '#') {
            while (*p && *p != '\n')
                p++;
            continue;
        }
        if (ch == '\\' && (p[1] == '\n' || (p[1] == '\r' && p[2] == '\n'))) {
            p += p[1] == '\r' ? 3 : 2;
            line++, cont = 1, at_bol = 1;
            continue;
        }
        { /* string literal with an optional prefix */
            const char *q = p;
            int isf = 0, npre = 0;
            while (npre < 2 && strchr("rRbBuUfFtT", *q) && *q) {
                isf |= *q == 'f' || *q == 'F' || *q == 't' || *q == 'T'; /* t-strings (PEP 750) nest like f-strings */
                q++, npre++;
            }
            if (*q == '"' || *q == '\'') {
                int nl = 0;
                const char *e = skip_string(q, isf, &nl);
                ADD(K_STR, p, e - p);
                line += nl;
                if (nl)
                    ls = e; /* columns after a multi-line string are not meaningful; keep them small */
                p = e;
                continue;
            }
        }
        if (isdigit(ch) || (ch == '.' && isdigit((unsigned char)p[1]))) {
            const char *q = p;
            const int hex = p[0] == '0' && (p[1] == 'x' || p[1] == 'X');
            while (isalnum((unsigned char)*q) || *q == '_' || *q == '.') {
                if (!hex && (*q == 'e' || *q == 'E') && (q[1] == '+' || q[1] == '-') && isdigit((unsigned char)q[2]))
                    q++;
                q++;
            }
            ADD(K_NUM, p, q - p);
            p = q;
            continue;
        }
        if (isalpha(ch) || ch == '_' || ch >= 0x80) {
            const char *q = p;
            while (isalnum((unsigned char)*q) || *q == '_' || (unsigned char)*q >= 0x80)
                q++;
            ADD(K_NAME, p, q - p);
            f->t[f->nt - 1].id = intern(f, p, (int)(q - p));
            p = q;
            continue;
        }
        if (ch == '(' || ch == '[' || ch == '{') {
            ADD(K_OP, p, 1);
            PUSH(stk, ns, f->nt - 1);
            p++;
            continue;
        }
        if (ch == ')' || ch == ']' || ch == '}') {
            int o = -1;
            if (ns > 0)
                o = stk[--ns];
            ADD(K_OP, p, 1);
            if (o >= 0) {
                f->t[o].match = f->nt - 1;
                f->t[f->nt - 1].match = o;
            }
            p++;
            continue;
        }
        {
            static const char *const ops3[] = {"**=", "//=", ">>=", "<<=", "...", NULL};
            static const char *const ops2[] = {"==", "!=", "<=", ">=", ":=", "->", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "@=", "**", "//", ">>", "<<", NULL};
            int n = 1;
            for (const char *const *o = ops3; *o && n == 1; o++)
                if (!strncmp(p, *o, 3))
                    n = 3;
            for (const char *const *o = ops2; *o && n == 1; o++)
                if (!strncmp(p, *o, 2))
                    n = 2;
            ADD(K_OP, p, n);
            p += n;
        }
    }
    if (has_tok)
        ADD(K_NL, p, 0);
    ADD(K_EOF, p, 0);
    f->t[f->nt - 1].up = -1;
    f->nlines = line;
    free(stk);
#undef ADD
    /* comprehension brackets: an opening bracket that directly contains a 'for' */
    for (int i = 0; i < f->nt; i++)
        if (kw_is(&f->t[i], "for") && f->t[i].up >= 0)
            f->t[f->t[i].up].comp = 1;
}

/* ------------------------------------------------------------------ */
/* statements                                                          */
/* ------------------------------------------------------------------ */
static int add_stmt(SF *f, int a, int b, int kind, int indent, int parent, int kw)
{
    St s = {a, b, kw, f->t[a].line, indent, parent, f->nst + 1, -1, -1, -1, 0, 0, -1, (unsigned char)kind, 0};
    if (parent >= 0) {
        const St *p = &f->st[parent];
        s.func = p->kind == S_DEF ? parent : p->func;
        s.cls = p->kind == S_CLASS ? parent : p->cls;
        s.loop = p->kind == S_FOR || p->kind == S_WHILE ? parent : p->kind == S_DEF || p->kind == S_CLASS ? -1 : p->loop;
    }
    if (kind == S_WHILE)
        s.loop = f->nst; /* the condition of a while is evaluated every time round */
    PUSH(f->st, f->nst, s);
    return f->nst - 1;
}

static int simple_kind(const SF *f, int a)
{
    const Tk *t = &f->t[a];
    if (is_op(t, "@"))
        return S_DECOR;
    if (kw_is(t, "import") || kw_is(t, "from"))
        return S_IMPORT;
    return S_SIMPLE;
}

static void add_simple(SF *f, int a, int e, int indent, int parent)
{
    int s = a;
    for (int j = a; j <= e; j++)
        if (j == e || (f->t[j].up < 0 && is_op(&f->t[j], ";"))) {
            if (j > s)
                add_stmt(f, s, j, simple_kind(f, s), indent, parent, s);
            s = j + 1;
        }
}

static void build(SF *f)
{
    int *stk = NULL, ns = 0, i = 0;
    while (f->t[i].k != K_EOF) {
        const int a = i;
        int e = i;
        while (f->t[e].k != K_NL && f->t[e].k != K_EOF)
            e++;
        if (e == a) {
            i = e + 1;
            continue;
        }
        const int ind = f->t[a].indent < 0 ? 0 : f->t[a].indent;
        while (ns > 0 && f->st[stk[ns - 1]].indent >= ind)
            f->st[stk[--ns]].end = f->nst;
        const int parent = ns ? stk[ns - 1] : -1;
        int kw = a;
        if (kw_is(&f->t[kw], "async") && kw + 1 < e)
            kw++;
        static const char *const heads[] = {"for", "while", "def", "class", "with", "if", "elif", "else", "try", "except", "finally", NULL};
        int kind = S_SIMPLE;
        for (int h = 0; heads[h]; h++)
            if (kw_is(&f->t[kw], heads[h]))
                kind = S_FOR + h;
        int hc = -1;
        if (kind != S_SIMPLE) {
            int lam = 0;
            for (int j = kw; j < e && hc < 0; j++) {
                if (f->t[j].up >= 0)
                    continue;
                if (kw_is(&f->t[j], "lambda"))
                    lam++;
                else if (is_op(&f->t[j], ":")) {
                    if (lam)
                        lam--;
                    else
                        hc = j;
                }
            }
            if (hc < 0)
                kind = S_SIMPLE;
        } else if (e - a >= 2 && f->t[e - 1].up < 0 && is_op(&f->t[e - 1], ":") && simple_kind(f, a) == S_SIMPLE) {
            kind = S_BLOCK; /* match / case and anything else that opens a block */
            hc = e - 1;
        }
        if (kind == S_SIMPLE)
            add_simple(f, a, e, ind, parent);
        else {
            const int s = add_stmt(f, a, hc, kind, ind, parent, kw);
            if (hc + 1 < e) {
                add_simple(f, hc + 1, e, ind + 1, s);
                f->st[s].end = f->nst;
            } else
                PUSH(stk, ns, s);
        }
        i = e + (f->t[e].k == K_NL);
    }
    while (ns > 0)
        f->st[stk[--ns]].end = f->nst;
    free(stk);
    /* assignment operator of each simple statement */
    for (int s = 0; s < f->nst; s++) {
        St *st = &f->st[s];
        if (st->kind != S_SIMPLE)
            continue;
        for (int j = st->a; j < st->b; j++) {
            const Tk *t = &f->t[j];
            if (t->up >= 0 || t->k != K_OP)
                continue;
            if (is_op(t, "="))
                st->eq = j, st->aug = 0;
            else if (t->len >= 2 && t->s[t->len - 1] == '=' && !is_op(t, "==") && !is_op(t, "!=") && !is_op(t, "<=") && !is_op(t, ">=") &&
                     !is_op(t, ":=") && st->eq < 0)
                st->eq = j, st->aug = 1;
        }
    }
}

/* ------------------------------------------------------------------ */
/* imports                                                             */
/* ------------------------------------------------------------------ */
static char *dotted(const SF *f, int *pi, int e)
{
    char buf[256];
    int n = 0, i = *pi;
    while (i < e && (is_op(&f->t[i], ".") || is_op(&f->t[i], "...")) && n < 8) /* relative import */
        buf[n++] = '.', i++;
    while (i < e && f->t[i].k == K_NAME && !kw_is(&f->t[i], "import") && !kw_is(&f->t[i], "as")) {
        n += snprintf(buf + n, sizeof buf - (size_t)n, "%.*s", f->t[i].len > 80 ? 80 : f->t[i].len, f->t[i].s);
        i++;
        if (i + 1 < e && is_op(&f->t[i], ".") && f->t[i + 1].k == K_NAME && n < 200) {
            buf[n++] = '.';
            i++;
        } else
            break;
        if (n > 200)
            break;
    }
    buf[n < (int)sizeof buf ? n : (int)sizeof buf - 1] = 0;
    *pi = i;
    return xstrdup(buf);
}

static void note_module(SF *f, const char *mod)
{
    f->has_brian |= starts(mod, "brian2");
    f->has_qiskit |= starts(mod, "qiskit");
    f->has_cudaq |= starts(mod, "cudaq");
    f->has_cupy |= starts(mod, "cupy");
    f->has_torch |= starts(mod, "torch");
}

static void set_alias(SF *f, int id, char *val)
{
    free((char *)f->alias[id]);
    f->alias[id] = val;
}

static void imports(SF *f)
{
    f->alias = xalloc(sizeof *f->alias * (size_t)(f->nid + 1));
    f->nalias = f->nid;
    for (int i = 0; i < f->nid; i++)
        f->alias[i] = NULL;
    for (int s = 0; s < f->nst; s++) {
        const St *st = &f->st[s];
        if (st->kind != S_IMPORT)
            continue;
        int i = st->a + 1;
        if (kw_is(&f->t[st->a], "import")) {
            while (i < st->b) {
                const int first = i;
                char *mod = dotted(f, &i, st->b);
                note_module(f, mod);
                if (i + 1 < st->b && kw_is(&f->t[i], "as") && f->t[i + 1].k == K_NAME) {
                    set_alias(f, f->t[i + 1].id, mod);
                    i += 2;
                } else if (*mod && f->t[first].k == K_NAME) {
                    char *dot = strchr(mod, '.');
                    if (dot)
                        *dot = 0; /* 'import a.b.c' binds the name a */
                    set_alias(f, f->t[first].id, mod);
                } else
                    free(mod);
                while (i < st->b && !is_op(&f->t[i], ","))
                    i++;
                i++;
            }
        } else {
            char *mod = dotted(f, &i, st->b);
            note_module(f, mod);
            if (i >= st->b || !kw_is(&f->t[i], "import")) {
                free(mod);
                continue;
            }
            i++;
            if (i < st->b && is_op(&f->t[i], "*")) {
                PUSH(f->stars, f->nstars, mod);
                continue;
            }
            for (; i < st->b; i++) {
                if (f->t[i].k != K_NAME || kw_is(&f->t[i], "as"))
                    continue;
                const Tk *name = &f->t[i];
                int local = name->id;
                if (i + 2 < st->b && kw_is(&f->t[i + 1], "as") && f->t[i + 2].k == K_NAME) {
                    local = f->t[i + 2].id;
                    i += 2;
                }
                set_alias(f, local, xfmt("%s.%.*s", mod, name->len > 80 ? 80 : name->len, name->s));
            }
            free(mod);
        }
    }
}

/* ------------------------------------------------------------------ */
/* call chains                                                         */
/* ------------------------------------------------------------------ */
static void padd(char *buf, int *n, const char *s, int len)
{
    for (int i = 0; i < len && *n < 250; i++)
        buf[(*n)++] = s[i];
    buf[*n] = 0;
}

/* Is the token evaluated once per element of a comprehension? Returns the bracket, or -1. */
static int comp_of(const SF *f, int i)
{
    for (int o = f->t[i].up; o >= 0; o = f->t[o].up) {
        if (!f->t[o].comp || f->t[o].match < 0)
            continue;
        int first = -1, next = f->t[o].match;
        for (int j = o + 1; j < f->t[o].match; j++) {
            if (f->t[j].up != o)
                continue;
            if (first < 0 && kw_is(&f->t[j], "for"))
                first = j;
            else if (first >= 0 && (kw_is(&f->t[j], "for") || kw_is(&f->t[j], "if"))) {
                next = j;
                break;
            }
        }
        if (first < 0)
            continue;
        if (i < first || i > next)
            return o; /* the element expression, a condition or an inner iterable */
        /* between the first 'for' and the end of its iterable: evaluated once */
    }
    return -1;
}

static void find_calls(SF *f)
{
    for (int si = 0; si < f->nst; si++) {
        St *s = &f->st[si];
        s->c0 = f->nc;
        const int skip = s->kind == S_DECOR || s->kind == S_IMPORT || s->kind == S_DEF || s->kind == S_CLASS;
        for (int i = s->kw; i < s->b && !skip; i++) {
            const Tk *t = &f->t[i];
            if (t->k != K_NAME || is_pykw(t))
                continue;
            if ((i > s->a && is_op(&f->t[i - 1], ".")) || t->len > 100)
                continue;
            char path[256];
            int pl = 0, j = i + 1, prev = -1, nseg = 0, name_tok = i;
            padd(path, &pl, t->s, t->len);
            while (j < s->b) {
                const Tk *u = &f->t[j];
                if (is_op(u, ".") && j + 1 < s->b && f->t[j + 1].k == K_NAME) {
                    padd(path, &pl, ".", 1);
                    padd(path, &pl, f->t[j + 1].s, f->t[j + 1].len);
                    name_tok = j + 1;
                    nseg++;
                    j += 2;
                } else if (is_op(u, "(") && u->match > j && u->match < s->b) {
                    Call c = {si, i, j, u->match, name_tok, prev, nseg, comp_of(f, i), -1, xstrdup(path), NULL, NULL, 0, 0};
                    char *dot = strrchr(path, '.');
                    c.recv = dot ? xstrndup(path, (size_t)(dot - path)) : xstrdup("");
                    const char *al = t->id < f->nalias ? f->alias[t->id] : NULL;
                    c.canon = al ? xfmt("%s%s", al, path + t->len) : c.path;
                    PUSH(f->c, f->nc, c);
                    prev = f->nc - 1;
                    padd(path, &pl, "()", 2);
                    j = u->match + 1;
                } else if (is_op(u, "[") && u->match > j && u->match < s->b) {
                    padd(path, &pl, "[]", 2);
                    j = u->match + 1;
                } else
                    break;
            }
        }
        s->c1 = f->nc;
    }
}

/* ------------------------------------------------------------------ */
/* what names are                                                      */
/* ------------------------------------------------------------------ */
static unsigned *kslot(KMap *m, int scope, int id, int create)
{
    const unsigned long long key = (1ull << 63) | ((unsigned long long)(unsigned)(scope + 1) << 32) | (unsigned)id;
    if (create && m->n * 2 >= m->cap) {
        const int cap = m->cap ? m->cap * 2 : 1024;
        unsigned long long *nk = xalloc(sizeof *nk * (size_t)cap);
        unsigned *nv = xalloc(sizeof *nv * (size_t)cap);
        memset(nk, 0, sizeof *nk * (size_t)cap);
        for (int i = 0; i < m->cap; i++)
            if (m->key[i]) {
                unsigned h = (unsigned)((m->key[i] * 0x9E3779B97F4A7C15ull) >> 40) & (unsigned)(cap - 1);
                while (nk[h])
                    h = (h + 1) & (unsigned)(cap - 1);
                nk[h] = m->key[i], nv[h] = m->val[i];
            }
        free(m->key), free(m->val);
        m->key = nk, m->val = nv, m->cap = cap;
    }
    if (!m->cap)
        return NULL;
    unsigned h = (unsigned)((key * 0x9E3779B97F4A7C15ull) >> 40) & (unsigned)(m->cap - 1);
    while (m->key[h]) {
        if (m->key[h] == key)
            return &m->val[h];
        h = (h + 1) & (unsigned)(m->cap - 1);
    }
    if (!create)
        return NULL;
    m->key[h] = key, m->val[h] = 0, m->n++;
    return &m->val[h];
}

static void kadd(KMap *m, int scope, int id, unsigned bits)
{
    if (!bits || id < 0)
        return;
    unsigned *v = kslot(m, scope, id, 1);
    if ((*v | bits) != *v)
        *v |= bits, m->changed = 1;
}

static unsigned kget(const SF *f, KMap *m, int func, int id)
{
    unsigned v = 0;
    if (id < 0)
        return 0;
    for (int sc = func, guard = 0; guard < 16; guard++) {
        const unsigned *p = kslot(m, sc, id, 0);
        if (p)
            v |= *p;
        if (sc < 0)
            break;
        sc = f->st[sc].func;
    }
    return v;
}

static int find_id(const SF *f, const char *s)
{
    if (!f->hcap)
        return -1;
    const int n = (int)strlen(s);
    unsigned h = hash_bytes(s, n) & (unsigned)(f->hcap - 1);
    while (f->htab[h] >= 0) {
        if (!strcmp(f->idn[f->htab[h]], s))
            return f->htab[h];
        h = (h + 1) & (unsigned)(f->hcap - 1);
    }
    return -1;
}

/* A variable read: a name that is not an attribute, a keyword or the name of a keyword argument. */
static int name_read(const SF *f, int i, int a)
{
    const Tk *t = &f->t[i];
    if (t->k != K_NAME || is_pykw(t))
        return 0;
    if (i > a && is_op(&f->t[i - 1], "."))
        return 0;
    if (t->up >= 0 && i > 0 && is_op(&f->t[t->up], "(") && is_op(&f->t[i + 1], "=") && (is_op(&f->t[i - 1], "(") || is_op(&f->t[i - 1], ",")))
        return 0;
    return 1;
}

static unsigned name_heur(const char *recv)
{
    char low[64];
    const char *seg = last_seg(recv);
    size_t n = 0;
    for (; seg[n] && n < sizeof low - 1; n++)
        low[n] = (char)tolower((unsigned char)seg[n]);
    low[n] = 0;
    if (n >= 2 && (!strcmp(low + n - 2, "[]") || !strcmp(low + n - 2, "()")))
        low[n - 2] = 0;
    if (strstr(low, "backend") || strstr(low, "simulator") || !strcmp(low, "sim") || !strcmp(low, "qpu"))
        return V_BACKEND;
    if (strstr(low, "sampler") || strstr(low, "estimator"))
        return V_PRIM;
    if (strstr(low, "job") || !strcmp(low, "future") || !strcmp(low, "fut"))
        return V_JOB;
    if (!strcmp(low, "pm") || strstr(low, "pass_manager") || strstr(low, "passmanager"))
        return V_PM;
    return 0;
}

static unsigned recv_kind(SF *f, KMap *km, const Call *c)
{
    char buf[256];
    snprintf(buf, sizeof buf, "%s", c->recv);
    size_t n = strlen(buf);
    if (!n)
        return 0;
    if (n >= 2 && !strcmp(buf + n - 2, "()"))
        return c->prev >= 0 ? f->c[c->prev].ret : 0;
    if (n >= 2 && !strcmp(buf + n - 2, "[]"))
        buf[n - 2] = 0; /* an element of a container: the container carries the kind of its elements */
    if (strstr(buf, "()") || strstr(buf, "[]"))
        return 0;
    if (strchr(buf, '.'))
        return kget(f, km, -1, find_id(f, buf));
    return kget(f, km, f->st[c->st].func, f->t[c->root].id);
}

static int has_args(const Call *c) { return c->close > c->open + 1; }

static int arg_has_str(const SF *f, const Call *c, const char *sub)
{
    const size_t n = strlen(sub);
    for (int i = c->open + 1; i < c->close; i++)
        if (f->t[i].k == K_STR && (size_t)f->t[i].len >= n)
            for (int j = 0; j + (int)n <= f->t[i].len; j++)
                if (!memcmp(f->t[i].s + j, sub, n))
                    return 1;
    return 0;
}

static unsigned args_kinds(SF *f, KMap *km, const Call *c)
{
    unsigned v = 0;
    for (int i = c->open + 1; i < c->close; i++)
        if (name_read(f, i, c->open))
            v |= kget(f, km, f->st[c->st].func, f->t[i].id);
    return v;
}

static int has_kwarg(const SF *f, const Call *c, const char *name)
{
    for (int i = c->open + 1; i + 1 < c->close; i++)
        if (f->t[i].up == c->open && kw_is(&f->t[i], name) && is_op(&f->t[i + 1], "="))
            return 1;
    return 0;
}

static int star_from(const SF *f, const char *mod)
{
    for (int i = 0; i < f->nstars; i++)
        if (starts(f->stars[i], mod))
            return 1;
    return 0;
}

static void classify(SF *f, KMap *km, int ci)
{
    Call *c = &f->c[ci];
    const char *cn = c->canon, *m = last_seg(c->path);
    const unsigned rk = recv_kind(f, km, c);
    const int method = c->nseg > 0, bare = !method;
    const int rid = f->t[c->root].id;
    const int al = rid < f->nalias && f->alias[rid] != NULL;
    const char *nm = bare ? last_seg(cn) : m; /* for an imported name: the name it has in its module */
    /* the Qiskit family: an imported name, a name that came in with "from qiskit import *", or module.function */
    const int qstar = bare && !al && c->fn < 0 && star_from(f, "qiskit") && !kget(f, km, f->st[c->st].func, rid);
    const int qfam = (starts(cn, "qiskit") && al) || qstar;
    const int qfn = qfam && (bare || (al && !rk && c->prev < 0)); /* a function or class of the family, not a method of an object */
    unsigned fl = 0, ret = 0;

    static const char *const mono[] = {"time.perf_counter", "time.perf_counter_ns", "time.monotonic", "time.monotonic_ns", "timeit.default_timer", NULL};
    static const char *const wall[] = {"time.time", "time.time_ns", "datetime.datetime.now", "datetime.datetime.utcnow", "datetime.now", "datetime.utcnow", NULL};
    static const char *const cput[] = {"time.process_time", "time.process_time_ns", "time.thread_time", "time.thread_time_ns", "time.clock", NULL};
    if (one_of_names(cn, mono))
        fl |= C_CLOCK | C_PURE, ret |= V_TIMER;
    else if (one_of_names(cn, wall))
        fl |= C_CLOCK | C_PURE, ret |= V_TIMER | V_WTIMER;
    else if (one_of_names(cn, cput))
        fl |= C_CLOCK | C_PURE, ret |= V_TIMER | V_CTIMER;

    if (qfn) {
        if (strstr(nm, "Sampler") || strstr(nm, "Estimator"))
            ret |= V_PRIM, fl |= C_PREP;
        else if (!strcmp(nm, "Session") || !strcmp(nm, "Batch"))
            ret |= V_SESSION, fl |= C_PREP;
        else if (isupper((unsigned char)nm[0]) && strlen(nm) > 7 && !strcmp(nm + strlen(nm) - 7, "Service"))
            fl |= C_PREP; /* a client object for a service: opening it is preparation */
        else if (strstr(nm, "Simulator") || (strstr(nm, "Backend") && isupper((unsigned char)nm[0])) || starts(nm, "Fake"))
            ret |= V_BACKEND, fl |= C_PREP;
        else if (!strcmp(nm, "transpile"))
            fl |= C_PREP, ret |= V_CIRC;
        else if (!strcmp(nm, "generate_preset_pass_manager") || strstr(nm, "PassManager"))
            fl |= C_PREP, ret |= V_PM;
        else if (!strcmp(nm, "execute"))
            fl |= C_EXEC | C_ASYNC, ret |= V_JOB;
        else if (!strcmp(nm, "QuantumCircuit"))
            fl |= C_BUILD | C_PURE, ret |= V_CIRC;
        else if (!strcmp(nm, "Statevector") || !strcmp(nm, "DensityMatrix"))
            fl |= C_PURE | (args_kinds(f, km, c) & V_CIRC ? C_STATE : 0), ret |= V_STATE; /* from a circuit: the state is computed here */
        else if (!strcmp(nm, "job_monitor"))
            fl |= C_WAIT;
        else if (isupper((unsigned char)nm[0]))
            fl |= C_PURE; /* Parameter, ParameterVector, registers, operators: plain objects */
    }
    if (qfam && method) {
        if (!strcmp(m, "get_backend"))
            ret |= V_BACKEND, fl |= C_PREP;
        else if ((!strcmp(m, "from_instruction") || !strcmp(m, "from_circuit")) && (seg_is(c->recv, "Statevector") || seg_is(c->recv, "DensityMatrix")))
            fl |= C_STATE | C_PURE, ret |= V_STATE;
    }
    if (method && f->has_qiskit) {
        static const char *const post[] = {"get_counts", "get_memory", "get_bitstrings", "get_int_counts", "join_data", "get_statevector", "get_unitary", "get_density_matrix", NULL};
        if (!strcmp(m, "get_backend") || !strcmp(m, "least_busy") || (!strcmp(m, "backend") && has_args(c)))
            ret |= V_BACKEND, fl |= C_PREP;
        if (!strcmp(m, "run")) {
            const unsigned h = rk ? 0 : name_heur(c->recv);
            if (rk & V_PM)
                fl |= C_PREP, ret |= V_CIRC;
            else if (rk & (V_BACKEND | V_PRIM))
                fl |= C_EXEC | C_ASYNC, ret |= V_JOB;
            else if (rk & V_DERIVED)
                fl |= C_EXEC | C_ASYNC | C_HEUR, ret |= V_JOB;
            else if (h & (V_BACKEND | V_PRIM))
                fl |= C_EXEC | C_ASYNC | C_HEUR, ret |= V_JOB;
            else if (h & V_PM)
                fl |= C_PREP | C_HEUR, ret |= V_CIRC;
        }
        if (one_of_names(m, post)) {
            fl |= C_POST | C_PURE, ret |= V_RESULT;
            if (strstr(m, "statevector") || strstr(m, "unitary") || strstr(m, "density"))
                fl |= C_STATE, ret |= V_STATE;
        }
        if (!strcmp(m, "assign_parameters") || !strcmp(m, "bind_parameters"))
            fl |= C_BIND | C_PURE, ret |= V_CIRC;
        else if (rk & V_CIRC) {
            fl |= C_PURE;
            if (!strcmp(m, "copy") || !strcmp(m, "decompose") || !strcmp(m, "compose") || !strcmp(m, "inverse") || !strcmp(m, "remove_final_measurements"))
                ret |= V_CIRC;
        }
        if (!strcmp(m, "wait_for_final_state"))
            fl |= C_WAIT;
        if (!strcmp(m, "execute") && !rk && (has_kwarg(f, c, "backend") || (args_kinds(f, km, c) & V_BACKEND)))
            fl |= C_EXEC | C_HEUR, ret |= V_RESULT; /* an object that runs circuits on the backend it is given */
        if ((!strcmp(m, "usage") || !strcmp(m, "metrics")) && ((rk | (rk ? 0 : name_heur(c->recv))) & V_JOB))
            fl |= C_REPORTED;
    }
    if (method && !strcmp(m, "result") && !has_args(c)) {
        if (rk & V_JOB)
            fl |= C_WAIT, ret |= V_RESULT;
        else if (!rk && (name_heur(c->recv) & V_JOB))
            fl |= C_WAIT | C_HEUR, ret |= V_RESULT;
    }
    if (method && !strcmp(m, "get") && (rk & V_JOB) && !has_args(c))
        fl |= C_WAIT, ret |= V_RESULT;
    if (rk & V_RESULT)
        ret |= V_RESULT; /* whatever is taken out of a result is still result data */
    if (starts(cn, "numpy.") && al)
        ret |= V_HOST;
    if (method && (rk & V_HOST) && !(rk & (V_CUPY | V_TGPU)))
        ret |= V_HOST;

    if (starts(cn, "cudaq.") && al) {
        const char *q = cn + 6;
        if (!strcmp(q, "sample") || !strcmp(q, "observe") || !strcmp(q, "run"))
            fl |= C_EXEC, ret |= V_RESULT;
        else if (!strcmp(q, "get_state"))
            fl |= C_EXEC | C_STATE, ret |= V_RESULT | V_STATE;
        else if (!strcmp(q, "sample_async") || !strcmp(q, "observe_async") || !strcmp(q, "get_state_async") || !strcmp(q, "run_async"))
            fl |= C_EXEC | C_ASYNC, ret |= V_JOB;
        else if (!strcmp(q, "set_target") || !strcmp(q, "make_kernel"))
            fl |= C_PREP;
        else if (!strcmp(q, "vqe"))
            fl |= C_DRIVER;
    }

    if (starts(cn, "cupy.") && al) {
        const char *q = cn + 5;
        if (!strcmp(q, "asnumpy"))
            fl |= C_DOWN;
        else if (strstr(q, "ynchronize"))
            fl |= C_SYNC;
        else if (!strcmp(q, "asarray") || !strcmp(q, "array") || !strcmp(q, "ascontiguousarray")) {
            const Tk *a0 = &f->t[c->open + 1];
            if (args_kinds(f, km, c) & V_CUPY)
                fl |= C_GPUOP; /* already there */
            else /* a literal or a NumPy array is host data for certain; another name may already be a device array */
                fl |= C_UP | (is_op(a0, "[") || is_op(a0, "(") || a0->k == K_NUM || (args_kinds(f, km, c) & V_HOST) ? 0 : C_HEUR);
            ret |= V_CUPY;
        }
        else if (!starts(q, "cuda.") && !starts(q, "get_") && !starts(q, "show_") && !starts(q, "fuse") && !isupper((unsigned char)q[0]))
            fl |= C_GPUOP, ret |= V_CUPY;
    }
    if (method && (rk & V_CUPY)) {
        if ((!strcmp(m, "get") && !has_args(c)) || !strcmp(m, "item") || !strcmp(m, "tolist"))
            fl |= C_DOWN;
        else
            fl |= C_GPUOP, ret |= V_CUPY;
    }
    if (method && !strcmp(m, "synchronize"))
        fl |= C_SYNC;

    const unsigned fl_before_torch = fl;
    if (starts(cn, "torch.") && al) {
        const char *q = cn + 6;
        const unsigned ak = args_kinds(f, km, c);
        if (!strcmp(q, "cuda.synchronize"))
            fl |= C_SYNC;
        else if (!strcmp(q, "device"))
            ret |= arg_has_str(f, c, "cpu") ? 0 : V_DEVICE;
        else if (has_kwarg(f, c, "device") && !arg_has_str(f, c, "cpu")) {
            ret |= V_TGPU;
            fl |= !strcmp(q, "tensor") || !strcmp(q, "as_tensor") || !strcmp(q, "from_numpy") ? C_UP : C_GPUOP;
        } else if (ak & V_TGPU)
            fl |= C_GPUOP, ret |= V_TGPU;
        else if (!strcmp(q, "from_numpy") || !strcmp(q, "tensor") || !strcmp(q, "as_tensor"))
            ret |= V_HOST; /* made from host data, no device named */
    }
    if (method && f->has_torch) {
        static const char *const meta[] = {"size", "dim", "numel", "nelement", "ndimension", "type", "element_size", "get_device", "is_floating_point", "is_complex", "__len__", NULL};
        /* where the receiver lives is not known unless this file shows it: those findings are to be checked */
        const St *cs = &f->st[c->st];
        int there = (rk & V_TGPU) != 0; /* already on the device ... */
        for (int j = cs->a; cs->kind == S_SIMPLE && cs->eq >= 0 && j < cs->eq; j++)
            if (f->t[j].k == K_NAME && f->t[j].id == rid && f->t[j].up < 0)
                there = 0; /* ... unless that is only known from this very statement: x = x.to(device) */
        if (!strcmp(m, "cuda"))
            fl |= there ? 0 : C_UP | (rk & V_HOST ? 0 : C_HEUR), ret |= V_TGPU;
        else if (!strcmp(m, "to") && has_args(c) && !arg_has_str(f, c, "cpu") && (arg_has_str(f, c, "cuda") || (args_kinds(f, km, c) & V_DEVICE)))
            fl |= there ? 0 : C_UP | (rk & V_HOST ? 0 : C_HEUR), ret |= V_TGPU;
        else if (!strcmp(m, "cpu") && !has_args(c))
            fl |= C_DOWN | (rk & V_TGPU ? 0 : C_HEUR);
        else if (rk & V_TGPU) {
            if (!strcmp(m, "numpy") || !strcmp(m, "item") || !strcmp(m, "tolist"))
                fl |= C_DOWN;
            else if (one_of_names(m, meta))
                fl |= C_PURE; /* a description of the tensor, no work on the device */
            else
                fl |= C_GPUOP, ret |= V_TGPU;
        }
    }
    if ((fl & ~fl_before_torch) & (C_UP | C_DOWN | C_GPUOP))
        fl |= C_TORCH | C_HEUR; /* where a tensor lives is chosen at run time: these are always to be checked, never certain */
    if (f->has_torch && !fl && !ret && c->fn < 0 && (args_kinds(f, km, c) & V_TGPU) && !(bare && !al && islower((unsigned char)nm[0]) && find_id(f, nm) < 0))
        ret |= V_TGPU; /* model(x), criterion(out, target): what is made from device tensors is taken to be on the device */
    if (bare && !al && c->close == c->open + 2 && f->t[c->open + 1].k == K_NAME && (!strcmp(nm, "float") || !strcmp(nm, "int") || !strcmp(nm, "bool"))) {
        if (kget(f, km, f->st[c->st].func, f->t[c->open + 1].id) & (V_CUPY | V_TGPU))
            fl |= C_DOWN; /* converting a device scalar forces a synchronisation and a copy */
    }
    if ((!strcmp(cn, "numpy.array") || !strcmp(cn, "numpy.asarray")) && (args_kinds(f, km, c) & V_STATE))
        fl |= C_DOWN | C_STATE;

    if (bare && (!strcmp(nm, "ThreadPoolExecutor") || !strcmp(nm, "ProcessPoolExecutor")))
        ret |= V_EXECUTOR;
    if (f->has_qiskit && bare && c->fn < 0 && isupper((unsigned char)nm[0]) && !(ret & (V_PRIM | V_BACKEND | V_SESSION | V_PM | V_CIRC | V_STATE)) &&
        (args_kinds(f, km, c) & (V_PRIM | V_BACKEND)))
        ret |= V_DERIVED;
    if (method && !strcmp(m, "submit") && ((rk & V_EXECUTOR) || strstr(c->recv, "executor") || strstr(c->recv, "pool")))
        fl |= C_ASYNC, ret |= V_JOB;
    if (bare && (!strcmp(nm, "as_completed") || !strcmp(cn, "concurrent.futures.wait")))
        fl |= C_WAIT;
    {
        static const char *const drivers[] = {"minimize", "least_squares", "differential_evolution", "basinhopping", "dual_annealing", "shgo", "brute", "fmin", "fmin_l_bfgs_b", "curve_fit", "optimize", "minimize_scalar", "root", NULL};
        if (one_of_names(nm, drivers) && has_args(c))
            fl |= C_DRIVER;
    }
    if (f->has_brian) {
        static const char *const objs[] = {"NeuronGroup", "Synapses", "Network", "PoissonGroup", "SpikeGeneratorGroup", "SpikeMonitor", "StateMonitor", "PopulationRateMonitor", "PoissonInput", "TimedArray", "NetworkOperation", NULL};
        const int from_brian = starts(cn, "brian2") || (!al && star_from(f, "brian2"));
        if (bare && from_brian && one_of_names(nm, objs))
            ret |= V_BRIAN;
        if ((bare && from_brian && !strcmp(nm, "run")) || (method && !strcmp(m, "run") && (rk & V_BRIAN)))
            fl |= C_STEP;
    }
    {
        static const char *const pure_fns[] = {"float", "int", "bool", "str", "len", "range", "abs", "min", "max", "sum", "round", "list", "tuple", "dict", "set", "zip", "enumerate", "sorted", "reversed", "isinstance", "print", "repr", "format", "divmod", "pow", "any", "all", "map", "filter", "type", "complex", "slice", "iter", "next", "getattr", "hasattr", NULL};
        static const char *const pure_methods[] = {"append", "extend", "items", "keys", "values", "format", "join", "split", "strip", "copy", "update", "pop", "insert", "index", "count", "lower", "upper", "startswith", "endswith", "replace", "astype", "reshape", "flatten", "ravel", "mean", "sum", "std", "tolist", "item", "info", "debug", "warning", "write", "setdefault", "sort", NULL};
        if ((bare && !al && one_of_names(nm, pure_fns)) || starts(cn, "numpy.") || starts(cn, "math.") || starts(cn, "random.") || starts(cn, "cmath.") ||
            starts(cn, "itertools.") || starts(cn, "copy.") || starts(cn, "logging.") || (method && !rk && one_of_names(m, pure_methods)))
            fl |= C_PURE;
    }
    c->flags = fl;
    c->ret = ret;
}

/* The call whose chain starts at token a and ends at token b - 1, or -1. */
static int whole_call(const SF *f, const St *s, int a, int b)
{
    for (int ci = s->c0; ci < s->c1; ci++)
        if (f->c[ci].root == a && f->c[ci].close == b - 1)
            return ci;
    return -1;
}

static unsigned range_kind(SF *f, KMap *km, const St *s, int a, int b)
{
    if (a >= b)
        return 0;
    unsigned v = 0, g = 0;
    const int ci = whole_call(f, s, a, b);
    int arith = 0, down = 0;
    if (ci >= 0)
        v |= f->c[ci].ret;
    else if (b == a + 1 && f->t[a].k == K_NAME)
        v |= kget(f, km, s->func, f->t[a].id);
    else if (f->t[a].k == K_NAME && is_op(&f->t[a + 1], "[") && f->t[a + 1].match == b - 1)
        v |= kget(f, km, s->func, f->t[a].id) & (V_CUPY | V_TGPU | V_JOB | V_RESULT | V_HOST); /* an element or a slice */
    for (int k = s->c0; k < s->c1; k++)
        if (f->c[k].root >= a && f->c[k].root < b) {
            down |= (f->c[k].flags & C_DOWN) != 0;
            if (is_op(&f->t[a], "[") && (f->c[k].ret & V_JOB))
                v |= V_JOB; /* a list of handles */
        }
    for (int i = a; i < b; i++) {
        const Tk *t = &f->t[i];
        if (t->k == K_OP && t->len <= 2 && strchr("+-*/@%", t->s[0]))
            arith = 1;
        if (!name_read(f, i, a))
            continue;
        if (i + 2 < b && is_op(&f->t[i + 1], ".") &&
            (kw_is(&f->t[i + 2], "shape") || kw_is(&f->t[i + 2], "size") || kw_is(&f->t[i + 2], "ndim") || kw_is(&f->t[i + 2], "dtype") ||
             kw_is(&f->t[i + 2], "device") || kw_is(&f->t[i + 2], "nbytes")))
            continue; /* a description of the array, not the array */
        int host_fn = 0;
        for (int k = s->c0; k < s->c1 && !host_fn; k++)
            host_fn = f->c[k].open == t->up && f->c[k].nseg == 0 && (f->c[k].flags & C_PURE);
        if (!host_fn)
            g |= kget(f, km, s->func, t->id) & (V_CUPY | V_TGPU);
    }
    if (arith && !down)
        v |= g; /* arithmetic on device arrays stays on the device */
    return v;
}

static void set_target(SF *f, KMap *km, const St *s, int a, int b, unsigned v)
{
    for (int j = a; j < b; j++)
        if (f->t[j].up < 0 && is_op(&f->t[j], ":"))
            b = j; /* annotation */
    if (b <= a || f->t[a].k != K_NAME)
        return;
    if (b == a + 1) {
        kadd(km, s->func, f->t[a].id, v);
        return;
    }
    char buf[200];
    int n = 0;
    for (int j = a; j < b; j++) {
        const Tk *t = &f->t[j];
        const int want_name = ((j - a) & 1) == 0;
        if ((want_name && t->k != K_NAME) || (!want_name && !is_op(t, ".")) || n + t->len >= (int)sizeof buf - 1)
            return; /* not a plain dotted path */
        memcpy(buf + n, t->s, (size_t)t->len);
        n += t->len;
    }
    buf[n] = 0;
    kadd(km, -1, intern(f, buf, n), v); /* attributes are kept per file, whatever object they belong to */
}

/* Split the arguments of a call; calls fn(arg index or -1 for keyword, keyword id, a, b). */
typedef void (*ArgFn)(SF *f, void *ctx, const Call *c, int pos, int kwid, int a, int b);
static void each_arg(SF *f, const Call *c, ArgFn fn, void *ctx)
{
    int a = c->open + 1, pos = 0;
    for (int j = a; j <= c->close; j++)
        if (j == c->close || (f->t[j].up == c->open && is_op(&f->t[j], ","))) {
            if (j > a) {
                if (f->t[a].k == K_NAME && j > a + 1 && is_op(&f->t[a + 1], "="))
                    fn(f, ctx, c, -1, f->t[a].id, a + 2, j);
                else if (!is_op(&f->t[a], "*") && !is_op(&f->t[a], "**"))
                    fn(f, ctx, c, pos++, -1, a, j);
            }
            a = j + 1;
        }
}

static int param_of(const SF *f, const Call *c, int pos, int kwid)
{
    const Fn *g = &f->fn[c->fn];
    if (kwid >= 0) {
        for (int i = 0; i < g->npar; i++)
            if (g->par[i] == kwid)
                return kwid;
        return -1;
    }
    const int shift = g->cls >= 0 && c->nseg > 0; /* obj.method(...): the first parameter is the object */
    return pos + shift < g->npar ? g->par[pos + shift] : -1;
}

static void bind_kind(SF *f, void *ctx, const Call *c, int pos, int kwid, int a, int b)
{
    KMap *km = ctx;
    const int pid = param_of(f, c, pos, kwid);
    if (pid >= 0)
        kadd(km, f->fn[c->fn].st, pid, range_kind(f, km, &f->st[c->st], a, b));
}

static void assign_kinds(SF *f, KMap *km)
{
    for (int si = 0; si < f->nst; si++) {
        const St *s = &f->st[si];
        if (s->kind == S_SIMPLE && s->eq >= 0) {
            const unsigned v = range_kind(f, km, s, s->eq + 1, s->b);
            int tuple = 0;
            for (int j = s->a; j < s->eq; j++)
                tuple |= f->t[j].up < 0 && is_op(&f->t[j], ",");
            if (v && !tuple) {
                int seg = s->a;
                for (int j = s->a; j <= s->eq; j++)
                    if (j == s->eq || (f->t[j].up < 0 && is_op(&f->t[j], "="))) {
                        set_target(f, km, s, seg, j, v);
                        seg = j + 1;
                    }
            }
        } else if (s->kind == S_FOR) {
            int in = -1;
            for (int j = s->kw + 1; j < s->b && in < 0; j++)
                if (f->t[j].up < 0 && kw_is(&f->t[j], "in"))
                    in = j;
            if (in == s->kw + 2 && f->t[in - 1].k == K_NAME && in + 1 < s->b && f->t[in + 1].k == K_NAME && (in + 2 == s->b))
                kadd(km, s->func, f->t[in - 1].id, kget(f, km, s->func, f->t[in + 1].id) & (V_JOB | V_RESULT | V_CUPY | V_TGPU | V_CIRC | V_BACKEND | V_PRIM));
        } else if (s->kind == S_WITH) {
            int a = s->kw + 1;
            for (int j = a; j < s->b; j++) {
                if (f->t[j].up >= 0)
                    continue;
                if (is_op(&f->t[j], ","))
                    a = j + 1;
                else if (kw_is(&f->t[j], "as") && j + 1 < s->b && f->t[j + 1].k == K_NAME)
                    kadd(km, s->func, f->t[j + 1].id, range_kind(f, km, s, a, j));
            }
        }
        for (int j = s->a; j + 3 < s->b; j++) /* [x.get() for x in handles] */
            if (f->t[j].up >= 0 && f->t[f->t[j].up].comp && kw_is(&f->t[j], "for") && f->t[j + 1].k == K_NAME && kw_is(&f->t[j + 2], "in") &&
                f->t[j + 3].k == K_NAME && !is_op(&f->t[j + 4], ".") && !is_op(&f->t[j + 4], "(") && !is_op(&f->t[j + 4], "["))
                kadd(km, s->func, f->t[j + 1].id, kget(f, km, s->func, f->t[j + 3].id) & (V_JOB | V_RESULT | V_CUPY | V_TGPU | V_CIRC | V_BACKEND | V_PRIM));
        for (int ci = s->c0; ci < s->c1; ci++) {
            const Call *c = &f->c[ci];
            if (c->nseg == 1 && !strcmp(last_seg(c->path), "append") && has_args(c) && (range_kind(f, km, s, c->open + 1, c->close) & V_JOB))
                kadd(km, s->func, f->t[c->root].id, V_JOB);
            if (c->fn >= 0)
                each_arg(f, c, bind_kind, km);
        }
    }
}

/* ------------------------------------------------------------------ */
/* functions of the file                                               */
/* ------------------------------------------------------------------ */
static void functions(SF *f, int **fn_of_st)
{
    int *map = xalloc(sizeof *map * (size_t)(f->nst + 1));
    for (int i = 0; i < f->nst; i++)
        map[i] = -1;
    for (int si = 0; si < f->nst; si++) {
        const St *s = &f->st[si];
        if (s->kind != S_DEF || s->kw + 1 >= s->b || f->t[s->kw + 1].k != K_NAME)
            continue;
        Fn g = {si, f->t[s->kw + 1].id, s->cls, NULL, 0, 0, 0, 0, 0, 0, 0, NULL, -1, {-1, -1, -1, -1}, 0};
        const int open = s->kw + 2;
        if (open < s->b && is_op(&f->t[open], "(") && f->t[open].match > open) {
            int expect = 1;
            for (int j = open + 1; j < f->t[open].match; j++) {
                const Tk *t = &f->t[j];
                if (t->up != open)
                    continue;
                if (is_op(t, ","))
                    expect = 1;
                else if (expect && t->k == K_NAME) {
                    PUSH(g.par, g.npar, t->id);
                    expect = 0;
                } else if (!is_op(t, "*") && !is_op(t, "**") && !is_op(t, "/"))
                    expect = 0;
            }
        }
        for (int d = si - 1; d >= 0 && f->st[d].kind == S_DECOR && f->st[d].parent == s->parent; d--) {
            char path[256];
            int pl = 0, j0 = f->st[d].a + 1;
            while (j0 < f->st[d].b && is_op(&f->t[j0], "(")) /* PEP 614: @(cudaq.kernel) */
                j0++;
            for (int j = j0; j < f->st[d].b && (f->t[j].k == K_NAME || is_op(&f->t[j], ".")); j++)
                padd(path, &pl, f->t[j].s, f->t[j].len);
            path[pl] = 0;
            const int rid = j0 < f->st[d].b && f->t[j0].k == K_NAME ? f->t[j0].id : -1;
            const char *al = rid >= 0 && rid < f->nalias ? f->alias[rid] : NULL;
            if (seg_is(path, "network_operation") || seg_is(path, "NetworkOperation"))
                g.netop = 1, g.rep_line = f->st[d].line, g.rep_why = "network_operation";
            if (seg_is(path, "kernel") && ((al && starts(al, "cudaq")) || starts(path, "cudaq")))
                g.kernel = 1;
        }
        map[si] = f->nfn;
        PUSH(f->fn, f->nfn, g);
    }
    *fn_of_st = map;
    /* resolve calls to functions of this file */
    for (int ci = 0; ci < f->nc; ci++) {
        Call *c = &f->c[ci];
        const St *s = &f->st[c->st];
        const int name = f->t[c->name_tok].id;
        int best = -1, score = 0;
        const int self_call = c->nseg == 1 && (!strcmp(c->recv, "self") || !strcmp(c->recv, "cls"));
        if (c->nseg > 1 || (c->nseg == 1 && !self_call))
            continue;
        const int caller_cls = s->func >= 0 ? f->st[s->func].cls : -1;
        for (int k = 0; k < f->nfn; k++) {
            const Fn *g = &f->fn[k];
            if (g->name != name)
                continue;
            int sc = 0;
            if (self_call)
                sc = g->cls >= 0 && g->cls == caller_cls ? 3 : 0;
            else if (g->cls < 0)
                sc = f->st[g->st].func == s->func ? 3 : f->st[g->st].func < 0 ? 2 : 1;
            if (sc > score)
                score = sc, best = k;
        }
        c->fn = best;
    }
}

/* ------------------------------------------------------------------ */
/* findings                                                            */
/* ------------------------------------------------------------------ */
enum { L_NOTE, L_CHECK, L_DEFINITE };
enum { R1, R1F, R1C, R1U, R2, R3, R4, T1, T2, T3, M1, M1B, M2, M3, M4, M5, M6, NRULES };

typedef struct {
    const char *id;
    const char *title[2], *why[2], *act[2]; /* [0] English, [1] Japanese */
} Rule;

static const Rule RULES[NRULES] = {
    {"R1",
     {"one execution per iteration, and the iterations do not depend on each other's results", "反復ごとに1回ずつ実行を投入しているが、反復どうしは結果に依存していない"},
     {"every iteration pays the fixed cost of a submission (binding, serialisation, queueing, result conversion); with N iterations that cost is paid N times for work that could travel together",
      "投入1回ごとの固定費（束縛、直列化、待ち行列、結果の変換）を反復の数だけ払っている。まとめて送れる仕事である"},
     {"submit the whole sweep as one job (a list of circuits or parameter sets), then post-process", "全体を1回の投入（回路またはパラメータ組のリスト）にまとめ、結果をあとで処理する"}},
    {"R1F",
     {"one execution per iteration, and it depends on results of earlier iterations (closed loop)", "反復ごとに1回の実行があり、それが前の反復までの結果に依存している（閉ループ）"},
     {"this round trip cannot be batched away; its fixed cost per step, not the circuit, sets the step time. A conclusion about the step time has to include it",
      "この往復はまとめて消すことができない。1ステップの時間を決めるのは回路ではなく往復の固定費であり、ステップ時間についての結論はそれを含めなければならない"},
     {"measure one full iteration (see the M rules); reduce what each trip carries or move the classical step next to the execution", "反復1回の全体を測る（M の規則を参照）。往復ごとの固定費を減らすか、古典側を実行側の近くへ移す"}},
    {"R1C",
     {"an execution that needs the result of another execution of the same iteration (a chain)", "同じ反復の中の、先の実行の結果を必要とする実行（連鎖）"},
     {"the two cannot travel together, so every iteration has at least two round trips one after the other. If the iterations do not depend on each other, the first executions of all of them can still be submitted together, and then the second ones",
      "この2つは一緒には送れないので、反復ごとに少なくとも2回の往復が直列に並ぶ。反復どうしが独立なら、全反復の1回目をまとめて投入し、そのあと2回目をまとめて投入する形にはできる"},
     {"check whether the loop can be split into stages that are each submitted once", "ループを、それぞれ1回で投入できる段に分けられないかを確認する"}},
    {"R1U",
     {"one execution per iteration; whether the iterations depend on each other could not be decided", "反復ごとに1回の実行がある。反復どうしが依存しているかどうかは判定できなかった"},
     {"if they are independent this is N avoidable round trips; if not, it is a closed loop whose per-step cost must be measured as a whole",
      "独立なら避けられる往復が反復の数だけある。依存しているなら閉ループで、1ステップの費用を全体として測る必要がある"},
     {"check where the arguments of the execution come from", "実行の引数がどこから来ているかを確認する"}},
    {"R2",
     {"preparation repeated in every iteration", "準備の処理を反復のたびにやり直している"},
     {"the work does not belong to the iteration, but its time is charged to every step and is easily mistaken for execution time", "その反復に固有の仕事ではないのに、時間は毎ステップに乗り、実行時間と取り違えやすい"},
     {"do it once before the loop and reuse the object; change only parameter values inside the loop", "ループの前で1回だけ行って使い回す。ループの中で変えるのはパラメータの値だけにする"}},
    {"R3",
     {"several executions in one iteration that do not use each other's results", "同じ反復の中に、互いの結果を使っていない実行が複数ある"},
     {"each of them is a separate round trip; they could travel as one submission", "それぞれが別の往復になっている。1回の投入にまとめられる"},
     {"submit them together (one job with several circuits or parameter sets)", "まとめて投入する（1つのジョブに複数の回路またはパラメータ組）"}},
    {"R4",
     {"a circuit object is built again in every iteration", "回路オブジェクトを反復のたびに組み立て直している"},
     {"building (and whatever follows from a new object: conversion, caching misses) is host work per step that a parametric circuit avoids", "組み立て（と、新しいオブジェクトに伴う変換やキャッシュの外れ）は毎ステップのホスト側の仕事で、パラメータ付き回路なら要らない"},
     {"build one parametric circuit before the loop and bind values inside it", "ループの前でパラメータ付き回路を1つ作り、ループの中では値を束縛するだけにする"}},
    {"T1",
     {"data copied from the device to the host in every iteration", "反復のたびに装置からホストへデータを複写している"},
     {"the copy also forces the device to finish everything queued so far, so it serialises the loop; its cost is charged to whatever is being timed around it",
      "複写は、それまでに積まれた装置側の処理をすべて終わらせることを強制するので、ループを直列化する。その費用は周囲で測っているものに乗る"},
     {"keep the data on the device across iterations and copy once after the loop, or copy only the reduced value that is needed", "反復をまたいで装置側に置いたままにし、ループの後で1回だけ複写する。または必要な縮約値だけを複写する"}},
    {"T2",
     {"data copied from the host to the device in every iteration", "反復のたびにホストから装置へデータを複写している"},
     {"an upload per step; for small arrays the fixed cost of the transfer exceeds the computation it feeds", "毎ステップの転送。小さな配列では、転送の固定費がそれを使う計算より大きい"},
     {"upload once before the loop, or keep the producer of the data on the device", "ループの前で1回だけ転送する。またはデータを作る側も装置上に置く"}},
    {"T3",
     {"a full quantum state is computed on, or brought to, the host in every iteration", "反復のたびに、量子状態の全体をホスト側で計算するか、ホスト側へ持ってきている"},
     {"the size doubles with every qubit; at a few dozen qubits this copy, not the simulation, dominates the step", "大きさは量子ビット1個ごとに倍になる。数十量子ビットでは、シミュレーションではなくこの複写が1ステップを支配する"},
     {"ask the executing side for the expectation values or samples that are actually used", "実際に使う期待値やサンプルだけを実行側に求める"}},
    {"M1",
     {"the timed region submits work but does not wait for it to finish", "計測区間の中で仕事を投入しているが、終わるのを待っていない"},
     {"the number is the time to hand the work over, not the time to do it; it will look much faster than it is", "得られる数値は仕事を渡すまでの時間であって、仕事にかかる時間ではない。実際よりずっと速く見える"},
     {"take the end timestamp after the result has been fetched", "結果を受け取ったあとで終了時刻を取る"}},
    {"M1B",
     {"the timed region waits for a result whose submission is outside it", "計測区間は結果を待つ部分だけで、投入が区間の外にある"},
     {"binding, serialisation and submission are not in the number; neither is any part of the execution that finished before the timer started", "束縛・直列化・投入の時間が数値に入っていない。計測を始める前に済んでいた実行の分も入っていない"},
     {"start the timer before the submission", "投入の前で計測を始める"}},
    {"M2",
     {"device work is timed without waiting for the device", "装置側の処理を、装置の完了を待たずに測っている"},
     {"GPU libraries return as soon as the work is queued; without a synchronisation the timer stops while the work is still running", "GPU のライブラリは処理を積んだ時点で戻る。同期しなければ、処理がまだ動いているうちに計測が止まる"},
     {"synchronise the device immediately before the end timestamp", "終了時刻を取る直前に装置を同期する"}},
    {"M3",
     {"work that every iteration does lies outside the timed region", "反復のたびに行う処理が、計測区間の外にある"},
     {"the number is not the time of one step: what is listed here happens every step as well, between the regions", "得られる数値は1ステップの時間ではない。ここに挙げた処理も毎ステップ、区間と区間のあいだで行われている"},
     {"time one whole iteration, or report explicitly which part the number covers", "反復1回の全体を測る。または数値がどの部分のものかを明示する"}},
    {"M4",
     {"a single timed execution, outside any loop", "ループの外で、1回だけの実行を測っている"},
     {"the first call pays for one-time work (compilation, caches, connection); one sample cannot separate it from the steady cost", "初回の呼び出しには1回限りの仕事（コンパイル、キャッシュ、接続）が乗る。1回の標本では定常の費用と分けられない"},
     {"repeat the measurement and report the first call separately", "繰り返して測り、初回を分けて報告する"}},
    {"M5",
     {"the clock used does not measure what a latency claim needs", "使っている時計が、遅延の主張に必要なものを測らない"},
     {"a CPU-time clock leaves out all the time spent waiting; a wall clock that can be adjusted is not monotonic and may be coarse", "CPU 時間の時計は待っている時間をすべて落とす。調整されうる壁時計は単調でなく、分解能が粗いことがある"},
     {"use a monotonic high-resolution clock (time.perf_counter_ns)", "単調で分解能の高い時計（time.perf_counter_ns）を使う"}},
    {"M6",
     {"a time reported by the executing side is read", "実行側が報告する時間を読んでいる"},
     {"it covers the execution as the other side sees it, not the round trip as the loop experiences it", "それは相手側から見た実行の時間であって、ループから見た往復の時間ではない"},
     {"compare it with a wall-clock measurement around the whole call", "呼び出し全体を囲んだ壁時計の計測と見比べる"}},
};

typedef struct {
    int rule, level, line, col;
    char *detail;
} Finding;

typedef struct {
    Finding *v;
    int n;
} Findings;

static int g_ja;

static void report(Findings *out, int rule, int level, const SF *f, int tok, char *detail)
{
    for (int i = 0; i < out->n; i++)
        if (out->v[i].rule == rule && out->v[i].line == f->t[tok].line && out->v[i].col == f->t[tok].col) {
            free(detail); /* already reported at this place */
            return;
        }
    Finding x = {rule, level, f->t[tok].line, f->t[tok].col, detail};
    PUSH(out->v, out->n, x);
}

/* ------------------------------------------------------------------ */
/* units of repetition and what flows around them                      */
/* ------------------------------------------------------------------ */
enum { U_LOOP, U_FUNC, U_COMP };
enum { D_INDEP, D_UNKNOWN, D_FEEDBACK };
#define D_OPAQUE 4 /* added to a class: a call this tool cannot see into was assumed not to pass results on */
#define D_SELF 8   /* added to D_UNKNOWN: the doubt comes from a method of the object that this file does not define */
#define D_ARG 16   /* added to D_UNKNOWN: the doubt comes from a function that was given results together with a value used here */
#define D_CLASS(x) ((x) & 3)
static int dmax(int a, int b) { return (D_CLASS(a) > D_CLASS(b) ? D_CLASS(a) : D_CLASS(b)) | ((a | b) & (D_OPAQUE | D_SELF | D_ARG)); }

typedef struct {
    int id, a, b, st;
    int g; /* for the binding of a parameter: the function called, else -1 */
} Def;

typedef struct {
    int kind, st, bracket, nv;
    unsigned char *inB;                        /* per statement: executed by one repetition */
    int *seq, *inner;                          /* per statement: its place in one repetition; the loop inside the repetition that repeats it */
    int *tt, *gt;                              /* per variable / per group of objects: from when in a repetition it holds result data */
    int *tc, *gc;                              /* ... from when it holds result data of an earlier repetition */
    unsigned char *local;                      /* per variable: it starts every repetition without the data of the one before */
    unsigned char *maybe;                      /* per variable: an unknown function was given it together with result data */
    unsigned char *mutated;                    /* per variable: a method that may change the object is called on it in the repetition */
    unsigned char *assigned, *looptgt;         /* per variable */
    signed char *memo;                         /* per id: dependence class, -1 = not computed */
    unsigned char *fn_taint;                   /* per function: it returns result data (1: of this repetition, 2: of an earlier one) */
    signed char *fn_pure;                      /* per function */
    unsigned char *comp_called;                /* per variable (representative of a group of objects): a method is called on it */
    Def *defs;
    int ndefs, control, has_exec, has_wait, driver_args;
    int self_all;      /* result data went into a method this file does not define: any attribute of the object may hold it */
    const char **ext;  /* modules / outside functions that were handed result data: what they return later is not known */
    int *extn, next;
} Unit;

typedef struct {
    SF *f;
    KMap *km;
    int *fn_of_st, *uf, nuf, brian_rep;
    Unit **units;
    int nunits;
    Findings *out;
    char ***tmp; /* strings to free when the file is done */
    int *ntmp;
} Ctx;

static char *keep(const Ctx *cx, char *s)
{
    PUSH(*cx->tmp, *cx->ntmp, s);
    return s;
}

static int top_kw(const SF *f, const St *s, const char *w);

static int uf_find(int *uf, int x)
{
    while (uf[x] != x)
        x = uf[x] = uf[uf[x]];
    return x;
}

/* The same name in two functions is two variables. Python's rule: a name that a function assigns
 * (or takes as a parameter) is local to it unless it is declared global or nonlocal. */
static void build_locals(SF *f)
{
    f->nvar = f->nid;
#define LOCAL(g, id)                                    \
    do {                                                \
        unsigned *p_ = kslot(&f->loc, (g), (id), 1);    \
        if (!*p_)                                       \
            *p_ = (unsigned)(++f->nvar);                \
    } while (0)
    for (int si = 0; si < f->nst; si++) {
        const St *s = &f->st[si];
        const int g = s->func;
        if (g < 0)
            continue;
        if (s->kind == S_SIMPLE && s->eq >= 0) {
            for (int j = s->a; j < s->eq; j++) {
                const Tk *t = &f->t[j];
                if (t->up < 0 && is_op(t, ":"))
                    break; /* annotation */
                if (t->up < 0 && name_read(f, j, s->a) && !is_op(&f->t[j + 1], ".") && !is_op(&f->t[j + 1], "[") && !is_op(&f->t[j + 1], "("))
                    LOCAL(g, t->id);
            }
        } else if (s->kind == S_FOR) {
            const int in = top_kw(f, s, "in");
            for (int j = s->kw + 1; j < in; j++)
                if (name_read(f, j, s->kw) && !is_op(&f->t[j + 1], ".") && !is_op(&f->t[j + 1], "["))
                    LOCAL(g, f->t[j].id);
        } else if (s->kind == S_WITH || s->kind == S_EXCEPT) {
            for (int j = s->kw + 1; j + 1 < s->b; j++)
                if (f->t[j].up < 0 && kw_is(&f->t[j], "as") && f->t[j + 1].k == K_NAME && (j + 2 >= s->b || !is_op(&f->t[j + 2], ".")))
                    LOCAL(g, f->t[j + 1].id);
        }
        for (int j = s->a; j + 1 < s->b; j++)
            if (f->t[j].k == K_NAME && is_op(&f->t[j + 1], ":="))
                LOCAL(g, f->t[j].id);
    }
    for (int k = 0; k < f->nfn; k++)
        for (int i = 0; i < f->fn[k].npar; i++)
            LOCAL(f->fn[k].st, f->fn[k].par[i]);
#undef LOCAL
    for (int si = 0; si < f->nst; si++) {
        const St *s = &f->st[si];
        if (s->func < 0 || s->kind != S_SIMPLE || !(kw_is(&f->t[s->a], "global") || kw_is(&f->t[s->a], "nonlocal")))
            continue;
        for (int j = s->a + 1; j < s->b; j++)
            if (f->t[j].k == K_NAME) {
                unsigned *p = kslot(&f->loc, s->func, f->t[j].id, 0);
                if (p)
                    *p = 0;
            }
    }
}

/* The variable a name denotes where statement st uses it. */
static int var_at(const SF *f, int st, int id)
{
    for (int sc = f->st[st].func, guard = 0; sc >= 0 && guard < 32; sc = f->st[sc].func, guard++) {
        const unsigned *p = kslot((KMap *)&f->loc, sc, id, 0);
        if (p && *p)
            return (int)*p - 1;
    }
    return id;
}

static int param_var(const SF *f, int g, int pid)
{
    const unsigned *p = kslot((KMap *)&f->loc, f->fn[g].st, pid, 0);
    return p && *p ? (int)*p - 1 : pid;
}

/* An attribute of the object a method works on is a variable of its own: "self.results" and
 * "self.sampler" are kept apart, for all objects of the file together. */
static void self_attrs(SF *f)
{
    f->self_id = find_id(f, "self");
    for (int i = 0; i < f->nt; i++)
        f->t[i].av = -1;
    if (f->self_id < 0)
        return;
    for (int i = 0; i + 2 < f->nt; i++) {
        const Tk *t = &f->t[i];
        if (t->k != K_NAME || t->id != f->self_id || !is_op(&f->t[i + 1], ".") || f->t[i + 2].k != K_NAME || (i > 0 && is_op(&f->t[i - 1], ".")))
            continue;
        char buf[160];
        const int n = snprintf(buf, sizeof buf, "self.%.*s", f->t[i + 2].len > 120 ? 120 : f->t[i + 2].len, f->t[i + 2].s);
        f->t[i].av = intern(f, buf, n);
    }
}

/* The names a comprehension binds exist only inside its brackets. */
static void comp_vars(SF *f)
{
    for (int b = 0; b < f->nt; b++) {
        if (!f->t[b].comp || f->t[b].match <= b)
            continue;
        int in_target = 0;
        for (int j = b + 1; j < f->t[b].match; j++) {
            if (f->t[j].up == b && kw_is(&f->t[j], "for"))
                in_target = 1;
            else if (f->t[j].up == b && kw_is(&f->t[j], "in"))
                in_target = 0;
            else if (in_target && name_read(f, j, b)) {
                unsigned *p = kslot(&f->cv, b, f->t[j].id, 1);
                if (!*p)
                    *p = (unsigned)(++f->nvar);
            }
        }
    }
}

/* The variable the name token i denotes. */
static int var_tok(const SF *f, int st, int i)
{
    const Tk *t = &f->t[i];
    if (t->av >= 0)
        return t->av;
    if (f->cv.n)
        for (int b = t->up, guard = 0; b >= 0 && guard < 64; b = f->t[b].up, guard++)
            if (f->t[b].comp) {
                const unsigned *p = kslot((KMap *)&f->cv, b, t->id, 0);
                if (p && *p)
                    return (int)*p - 1;
            }
    return var_at(f, st, t->id);
}

static int is_var(const SF *f, int v)
{
    if (v < 0 || v >= f->nvar || (v < f->nalias && f->alias[v]))
        return 0;
    return f->obj[v]; /* names that only ever hold literals are constants */
}

static void mark_objects(SF *f)
{
    f->vfunc = xalloc(sizeof *f->vfunc * (size_t)(f->nvar + 1));
    for (int v = 0; v <= f->nvar; v++)
        f->vfunc[v] = -1;
    for (int h = 0; h < f->loc.cap; h++)
        if (f->loc.key[h] && f->loc.val[h])
            f->vfunc[f->loc.val[h] - 1] = (int)((f->loc.key[h] >> 32) & 0x7fffffffu) - 1;
    f->obj = xalloc((size_t)f->nvar + 1);
    f->isattr = xalloc((size_t)f->nvar + 1);
    f->attr_set = xalloc((size_t)f->nvar + 1);
    memset(f->obj, 0, (size_t)f->nvar + 1);
    memset(f->isattr, 0, (size_t)f->nvar + 1);
    memset(f->attr_set, 0, (size_t)f->nvar + 1);
    for (int si = 0; si < f->nst; si++) {
        const St *s = &f->st[si];
        for (int j = s->a; s->kind == S_SIMPLE && s->eq >= 0 && j + 3 <= s->eq; j++)
            if (f->t[j].av >= 0 && !is_op(&f->t[j + 3], ".") && !is_op(&f->t[j + 3], "[") && !is_op(&f->t[j + 3], "("))
                f->attr_set[f->t[j].av] = 1;
    }
    for (int i = 0; i < f->nt; i++)
        if (f->t[i].av >= 0)
            f->obj[f->t[i].av] = 1, f->isattr[f->t[i].av] = 1;
    for (int si = 0; si < f->nst; si++) {
        const St *s = &f->st[si];
        if (s->kind == S_SIMPLE && s->eq >= 0) {
            int made = 0;
            for (int j = s->eq + 1; j < s->b && !made; j++)
                made = is_op(&f->t[j], "(") || is_op(&f->t[j], "[") || is_op(&f->t[j], "{");
            for (int j = s->a; j < s->eq && made; j++)
                if (f->t[j].up < 0 && name_read(f, j, s->a))
                    f->obj[var_tok(f, si, j)] = 1;
        } else if (s->kind == S_FOR || s->kind == S_WITH) {
            for (int j = s->kw + 1; j < s->b; j++)
                if (name_read(f, j, s->kw) && (s->kind == S_FOR ? j < top_kw(f, s, "in") : j > s->kw + 1 && kw_is(&f->t[j - 1], "as")))
                    f->obj[var_tok(f, si, j)] = 1;
        }
    }
    for (int k = 0; k < f->nfn; k++)
        for (int i = 0; i < f->fn[k].npar; i++)
            f->obj[param_var(f, k, f->fn[k].par[i])] = 1;
}

/* Objects that were built from each other may reference each other: a call on one can change the others. */
static void build_groups(Ctx *cx)
{
    SF *f = cx->f;
    cx->nuf = f->nvar;
    cx->uf = xalloc(sizeof *cx->uf * (size_t)(f->nvar + 1));
    for (int i = 0; i < f->nvar; i++)
        cx->uf[i] = i;
    for (int si = 0; si < f->nst; si++) {
        const St *s = &f->st[si];
        if (s->kind != S_SIMPLE || s->eq < 0 || s->aug || f->t[s->a].k != K_NAME)
            continue;
        const int ci = whole_call(f, s, s->eq + 1, s->b);
        const int tv = var_tok(f, si, s->a);
        if (ci < 0 || f->c[ci].prev >= 0 || !isupper((unsigned char)last_seg(f->c[ci].path)[0]) || !is_var(f, tv))
            continue;
        const Call *c = &f->c[ci];
        for (int i = c->open + 1; i < c->close; i++)
            if (name_read(f, i, c->open) && is_var(f, var_tok(f, si, i)))
                cx->uf[uf_find(cx->uf, var_tok(f, si, i))] = uf_find(cx->uf, tv);
    }
    cx->brian_rep = -1;
    for (int h = 0; h < cx->km->cap; h++)
        if (cx->km->key[h] && (cx->km->val[h] & V_BRIAN)) {
            const int id = (int)(cx->km->key[h] & 0xffffffffu), scope = (int)((cx->km->key[h] >> 32) & 0x7fffffffu) - 1;
            if (id >= f->nid)
                continue;
            const unsigned *p = scope >= 0 ? kslot(&f->loc, scope, id, 0) : NULL;
            const int v = p && *p ? (int)*p - 1 : id;
            if (cx->brian_rep < 0)
                cx->brian_rep = v;
            else
                cx->uf[uf_find(cx->uf, v)] = uf_find(cx->uf, cx->brian_rep);
        }
}

/* Result data is followed in the order in which one repetition runs. Every statement of the repetition has a
 * place (seq); a statement inside a loop of the repetition can also run after the later statements of that loop. */
#define T_NEVER INT_MAX
#define T_ALWAYS (INT_MIN / 2)

/* when a statement reads its names */
static int use_time(const Unit *u, int st)
{
    return u->seq[st] < 0 || u->inner[st] == -2 ? INT_MAX - 1 : 2 * u->seq[st] - 1;
}

/* from when what a statement writes can be read */
static int eff_time(const Unit *u, int st)
{
    if (u->seq[st] < 0 || u->inner[st] == -2)
        return T_ALWAYS;
    return u->inner[st] >= 0 ? 2 * u->seq[u->inner[st]] - 2 : 2 * u->seq[st];
}

/* from when the parameters of a function of this file are bound */
static int entry_time(const SF *f, const Unit *u, int g)
{
    const int d = f->fn[g].st;
    if (d + 1 >= f->st[d].end || u->seq[d + 1] < 0 || u->inner[d + 1] == -2)
        return T_ALWAYS;
    return u->inner[d + 1] >= 0 ? 2 * u->seq[u->inner[d + 1]] - 2 : 2 * u->seq[d + 1] - 2;
}

/* From when does variable v hold result data (carried = 0), or result data of an earlier repetition (carried = 1)? */
static int taint_time(const Ctx *cx, const Unit *u, int v, int carried)
{
    if (v < 0 || v >= u->nv)
        return T_NEVER;
    int t = carried ? u->tc[v] : u->tt[v];
    if (v < cx->nuf) {
        const int r = uf_find(cx->uf, v);
        const int g = carried ? u->gc[r] : u->gt[r];
        if (u->comp_called[r] && g < t)
            t = g;
    }
    return t;
}

/* origin: 1 = a result of this repetition, 2 = a result of an earlier one */
static int set_taint(Unit *u, int v, int t, int origin)
{
    if (v < 0 || v >= u->nv || !origin)
        return 0;
    int changed = 0;
    if (!u->local[v])
        t = T_ALWAYS, origin = 2; /* it keeps the data into the next repetition */
    if (t < u->tt[v])
        u->tt[v] = t, changed = 1;
    if (origin == 2 && t < u->tc[v])
        u->tc[v] = t, changed = 1;
    return changed;
}

/* Does the token range carry data that came out of an execution, when statement st runs?
 * 0: no. 1: of this repetition only. 2: of an earlier repetition. */
static int range_has(const Ctx *cx, const Unit *u, int st, int a, int b)
{
    const SF *f = cx->f;
    const St *s = &f->st[st];
    const int t = use_time(u, st);
    int r = 0;
    for (int ci = s->c0; ci < s->c1; ci++) {
        const Call *c = &f->c[ci];
        if (c->root < a || c->root >= b)
            continue;
        if (c->flags & (C_EXEC | C_WAIT))
            r = r > 1 ? r : 1;
        if (c->fn >= 0) {
            const int x = u->fn_taint[c->fn] ? u->fn_taint[c->fn] : f->fn[c->fn].has_exec ? 1 : 0;
            r = x > r ? x : r;
        }
    }
    for (int i = a; i < b && r < 2; i++)
        if (name_read(f, i, a)) {
            const int v = var_tok(f, st, i);
            if (taint_time(cx, u, v, 1) < t)
                r = 2;
            else if (taint_time(cx, u, v, 0) < t)
                r = 1;
        }
    return r;
}

/* Do the arguments (and the receiver) of execution c carry result data when it runs?
 * 2: of an earlier repetition. 1: only from earlier in the same repetition. */
static int exec_feedback(const Ctx *cx, const Unit *u, const Call *c)
{
    const SF *f = cx->f;
    const St *s = &f->st[c->st];
    const int t = use_time(u, c->st);
    int r = 0;
    for (int ci = s->c0; ci < s->c1; ci++) {
        const Call *o = &f->c[ci];
        if (o == c || o->root < c->root || o->root > c->close || o->open > c->close)
            continue;
        if (o->flags & (C_EXEC | C_WAIT))
            r = r > 1 ? r : 1;
        if (o->fn >= 0) {
            const int x = u->fn_taint[o->fn] ? u->fn_taint[o->fn] : f->fn[o->fn].has_exec ? 1 : 0;
            r = x > r ? x : r;
        }
    }
    for (int i = c->root; i <= c->close && r < 2; i++)
        if (name_read(f, i, c->root)) {
            const int v = var_tok(f, c->st, i);
            if (taint_time(cx, u, v, 1) < t)
                r = 2;
            else if (taint_time(cx, u, v, 0) < t)
                r = 1;
        }
    return r;
}

/* A function that is neither defined in this file, nor one this tool knows, nor a method of a local object:
 * whatever state it keeps is invisible here. */
static int is_outside(const Ctx *cx, const Call *c)
{
    static const char *const libs[] = {"numpy", "scipy", "cupy", "torch", "cudaq", "brian2", "matplotlib", "pandas", "math", "cmath", "random", "time", "os", "sys",
                                       "json", "pickle", "copy", "itertools", "functools", "collections", "logging", "warnings", "typing", "re", "statistics",
                                       "sklearn", "networkx", "sympy", "tqdm", "IPython", "seaborn", "datetime", "pathlib", "io", "csv", "pprint", "operator",
                                       "string", "unittest", "pytest", "builtins", "abc", "dataclasses", "enum", "contextlib", "subprocess", "shutil", "glob",
                                       "argparse", "textwrap", "struct", "gc", "threading", "multiprocessing", "concurrent", "asyncio", "pylab", NULL};
    if (c->fn >= 0 || c->flags)
        return 0;
    if (is_var(cx->f, var_tok(cx->f, c->st, c->root)))
        return 0;
    if (starts(c->canon, "qiskit"))
        return 0; /* libraries whose functions do not hand results back through hidden state */
    const size_t n = strcspn(c->canon, ".");
    for (int i = 0; libs[i]; i++)
        if (strlen(libs[i]) == n && !memcmp(libs[i], c->canon, n))
            return 0;
    return 1;
}

/* functions of one module may share state */
static int ext_keylen(const char *canon)
{
    const char *d = strrchr(canon, '.');
    return d ? (int)(d - canon) : (int)strlen(canon);
}

static int ext_has(const Unit *u, const Call *c)
{
    const int n = ext_keylen(c->canon);
    for (int i = 0; i < u->next; i++)
        if (u->extn[i] == n && !memcmp(u->ext[i], c->canon, (size_t)n))
            return 1;
    return 0;
}

static int ext_add(Unit *u, const Call *c)
{
    if (ext_has(u, c))
        return 0;
    const int n = ext_keylen(c->canon), cnt = u->next;
    PUSH(u->ext, u->next, c->canon);
    u->next = cnt;
    PUSH(u->extn, u->next, n);
    return 1;
}

static void add_def(Unit *u, int id, int a, int b, int st)
{
    if (id < 0 || id >= u->nv)
        return;
    Def d = {id, a, b, st, -1};
    PUSH(u->defs, u->ndefs, d);
    u->assigned[id] = 1;
}

static void bind_def(SF *f, void *ctx, const Call *c, int pos, int kwid, int a, int b)
{
    const int pid = param_of(f, c, pos, kwid);
    if (pid >= 0) {
        Unit *u = ctx;
        add_def(u, param_var(f, c->fn, pid), a, b, c->st);
        if (u->ndefs)
            u->defs[u->ndefs - 1].g = c->fn;
    }
}

static int top_kw(const SF *f, const St *s, const char *w)
{
    for (int j = s->kw + 1; j < s->b; j++)
        if (f->t[j].up < 0 && kw_is(&f->t[j], w))
            return j;
    return -1;
}

static void collect_defs(Ctx *cx, Unit *u)
{
    SF *f = cx->f;
    for (int i = 0; i < f->nst; i++) {
        if (!u->inB[i])
            continue;
        const St *s = &f->st[i];
        if (s->kind == S_SIMPLE && s->eq >= 0) {
            int stop = s->eq;
            for (int j = s->a; j < s->eq; j++)
                if (f->t[j].up < 0 && is_op(&f->t[j], ":")) {
                    stop = j;
                    break;
                }
            for (int j = s->a; j < stop; j++)
                if (f->t[j].up < 0 && name_read(f, j, s->a))
                    add_def(u, var_tok(f, i, j), s->eq + 1, s->b, i);
        } else if (s->kind == S_FOR) {
            const int in = top_kw(f, s, "in");
            for (int j = s->kw + 1; j < in; j++)
                if (name_read(f, j, s->kw))
                    add_def(u, var_tok(f, i, j), in + 1, s->b, i);
        } else if (s->kind == S_WITH) {
            for (int j = s->kw + 1; j + 1 < s->b; j++)
                if (f->t[j].up < 0 && kw_is(&f->t[j], "as") && f->t[j + 1].k == K_NAME)
                    add_def(u, var_tok(f, i, j + 1), s->kw + 1, j, i);
        }
        for (int j = s->a; j + 1 < s->b; j++)
            if (f->t[j].k == K_NAME && is_op(&f->t[j + 1], ":="))
                add_def(u, var_tok(f, i, j), j + 2, s->b, i);
        for (int ci = s->c0; ci < s->c1; ci++)
            if (f->c[ci].fn >= 0)
                each_arg(f, &f->c[ci], bind_def, u);
    }
}

static void mark_tree(const SF *f, unsigned char *inB, int st, int with_header)
{
    if (with_header)
        inB[st] = 1;
    for (int i = st + 1; i < f->st[st].end && i < f->nst; i++)
        inB[i] = 1;
}

/* Do the conditions that decide whether statement st runs carry result data? (as range_has: 0, 1 or 2) */
static int cond_has(const Ctx *cx, const Unit *u, int st)
{
    const SF *f = cx->f;
    int r = 0;
    for (int q = f->st[st].parent, guard = 0; q >= 0 && u->inB[q] && q != u->st && r < 2 && guard < 64; q = f->st[q].parent, guard++) {
        if (f->st[q].kind == S_DEF || f->st[q].kind == S_CLASS)
            break; /* the conditions around a function's definition are not conditions on its body */
        for (int b = q, g2 = 0; b >= 0 && r < 2 && g2 < 64; g2++) { /* this branch and the branches before it */
            const St *h = &f->st[b];
            int x = 0;
            if (h->kind == S_IF || h->kind == S_ELIF || h->kind == S_WHILE)
                x = range_has(cx, u, b, h->kw + 1, h->b);
            else if (h->kind == S_FOR && top_kw(f, h, "in") >= 0)
                x = range_has(cx, u, b, top_kw(f, h, "in") + 1, h->b);
            r = x > r ? x : r;
            if (h->kind != S_ELIF && h->kind != S_ELSE)
                break;
            int prev = -1;
            for (int k = (h->parent >= 0 ? h->parent + 1 : 0); k < b; k = f->st[k].end > k ? f->st[k].end : k + 1)
                if (f->st[k].parent == h->parent)
                    prev = k;
            b = prev;
        }
    }
    return r;
}

/* Give the statements [a, b) their places, in the order one repetition runs them. The body of a function of this
 * file is placed where it is first called. */
static void seq_walk(Ctx *cx, Unit *u, int a, int b, int inner, int depth, int *counter)
{
    const SF *f = cx->f;
    for (int i = a; i < b; i = f->st[i].end > i ? f->st[i].end : i + 1) {
        const St *s = &f->st[i];
        if (u->seq[i] >= 0 || !u->inB[i])
            continue;
        u->seq[i] = (*counter)++;
        u->inner[i] = inner;
        if (s->kind == S_DEF || s->kind == S_CLASS)
            continue; /* its body runs where it is called */
        const int is_loop = (s->kind == S_FOR || s->kind == S_WHILE) && !(u->kind == U_LOOP && i == u->st);
        for (int ci = s->c0; ci < s->c1 && depth < 8; ci++) {
            const int g = f->c[ci].fn;
            if (g >= 0 && f->fn[g].st + 1 < f->st[f->fn[g].st].end && u->seq[f->fn[g].st + 1] < 0)
                seq_walk(cx, u, f->fn[g].st + 1, f->st[f->fn[g].st].end, inner, depth + 1, counter);
        }
        if (s->end > i + 1)
            seq_walk(cx, u, i + 1, s->end, inner >= 0 ? inner : is_loop ? i : -1, depth, counter);
    }
}

/* Is the token a name that the statement only writes? */
static int pure_write(const SF *f, const St *s, int j)
{
    const Tk *t = &f->t[j];
    if (is_op(&f->t[j + 1], ":="))
        return 1;
    if (is_op(&f->t[j + 1], ".") || is_op(&f->t[j + 1], "[") || is_op(&f->t[j + 1], "("))
        return 0;
    if (s->kind == S_SIMPLE && s->eq >= 0 && !s->aug && j < s->eq && t->up < 0)
        return 1;
    if (s->kind == S_FOR && j < top_kw(f, s, "in"))
        return 1;
    if ((s->kind == S_WITH || s->kind == S_EXCEPT) && j > s->kw + 1 && kw_is(&f->t[j - 1], "as"))
        return 1;
    return 0;
}

/* Which variables start every repetition without the data of the one before? */
static void find_locals(Ctx *cx, Unit *u)
{
    const SF *f = cx->f;
    const size_t ni = (size_t)f->nvar + 1;
    int *first_read = xalloc(sizeof *first_read * ni), *kill = xalloc(sizeof *kill * ni);
    unsigned char *loose = xalloc(ni), *fortgt = xalloc(ni); /* read outside every inner loop that assigns it / assigned by an inner loop */
    memset(loose, 0, ni), memset(fortgt, 0, ni);
    for (size_t v = 0; v < ni; v++)
        first_read[v] = INT_MAX, kill[v] = INT_MAX;
    for (int i = 0; i < f->nst; i++) {
        if (!u->inB[i])
            continue;
        const St *s = &f->st[i];
        const int t = use_time(u, i);
        const int top = s->parent == u->st && u->kind != U_COMP && s->kind == S_SIMPLE && s->eq >= 0 && !s->aug && u->seq[i] >= 0 && u->inner[i] == -1;
        for (int j = s->a; j < s->b; j++) {
            if (!name_read(f, j, s->a))
                continue;
            const int v = var_tok(f, i, j);
            if (v < 0 || v >= u->nv)
                continue;
            if (!pure_write(f, s, j)) {
                if (t < first_read[v])
                    first_read[v] = t;
                int covered = 0; /* is the read inside a for loop of the repetition whose header assigns the name? */
                for (int q = s->parent, guard = 0; q >= 0 && q != u->st && u->inB[q] && !covered && guard < 64; q = f->st[q].parent, guard++) {
                    const St *h = &f->st[q];
                    if (h->kind != S_FOR)
                        continue;
                    const int in = top_kw(f, h, "in");
                    for (int k = h->kw + 1; k < in && !covered; k++)
                        covered = name_read(f, k, h->kw) && var_tok(f, q, k) == v;
                }
                if (!covered)
                    loose[v] = 1;
            } else if (s->kind == S_FOR && i != u->st)
                fortgt[v] = 1;
            else if (top && f->t[j].av < 0 && 2 * u->seq[i] < kill[v])
                kill[v] = 2 * u->seq[i];
        }
    }
    /* the functions that enclose the repetition: their variables live across repetitions */
    for (int v = 0; v < u->nv; v++) {
        int carried = 1;
        if (u->looptgt[v])
            carried = 0;
        else if (f->vfunc[v] >= 0) {
            carried = 0;
            for (int sc = f->st[u->st].func, guard = 0; sc >= 0 && guard < 32; sc = f->st[sc].func, guard++)
                carried |= sc == f->vfunc[v];
        }
        if (carried && kill[v] != INT_MAX && kill[v] < first_read[v])
            carried = 0; /* assigned anew at the top of every repetition, before anything reads it */
        if (carried && fortgt[v] && !loose[v])
            carried = 0; /* assigned by the header of an inner loop and read only inside that loop */
        u->local[v] = (unsigned char)!carried;
    }
    free(first_read), free(kill), free(loose), free(fortgt);
}

static int self_quiet(const SF *f, const Call *c)
{
    static const char *const pre[] = {"assert", "subTest", "skipTest", "fail", "log", "_log", "debug", "print", "_print", "report", NULL};
    const char *m = last_seg(c->path);
    for (int i = 0; pre[i]; i++)
        if (starts(m, pre[i]))
            return 1;
    return 0;
}

static Unit *get_unit(Ctx *cx, int kind, int st, int bracket)
{
    SF *f = cx->f;
    for (int i = 0; i < cx->nunits; i++)
        if (cx->units[i]->kind == kind && cx->units[i]->st == st && cx->units[i]->bracket == bracket)
            return cx->units[i];
    Unit *u = xalloc(sizeof *u);
    memset(u, 0, sizeof *u);
    u->kind = kind, u->st = st, u->bracket = bracket, u->nv = f->nvar;
    const size_t ni = (size_t)f->nvar + 1, ns = (size_t)f->nst + 1, nf = (size_t)f->nfn + 1;
    u->inB = xalloc(ns), u->local = xalloc(ni), u->assigned = xalloc(ni), u->looptgt = xalloc(ni), u->memo = xalloc(ni);
    u->maybe = xalloc(ni), memset(u->maybe, 0, ni);
    u->mutated = xalloc(ni), memset(u->mutated, 0, ni);
    u->comp_called = xalloc(ni), u->fn_taint = xalloc(nf), u->fn_pure = xalloc(nf);
    u->seq = xalloc(sizeof *u->seq * ns), u->inner = xalloc(sizeof *u->inner * ns);
    u->tt = xalloc(sizeof *u->tt * ni), u->gt = xalloc(sizeof *u->gt * ni);
    u->tc = xalloc(sizeof *u->tc * ni), u->gc = xalloc(sizeof *u->gc * ni);
    memset(u->inB, 0, ns), memset(u->local, 0, ni), memset(u->assigned, 0, ni), memset(u->looptgt, 0, ni);
    memset(u->memo, -1, ni), memset(u->comp_called, 0, ni), memset(u->fn_taint, 0, nf), memset(u->fn_pure, -1, nf);
    for (size_t i = 0; i < ns; i++)
        u->seq[i] = -1, u->inner[i] = -2;
    for (size_t i = 0; i < ni; i++)
        u->tt[i] = u->gt[i] = u->tc[i] = u->gc[i] = T_NEVER;
    PUSH(cx->units, cx->nunits, u);

    if (kind == U_COMP)
        u->inB[st] = 1;
    else
        mark_tree(f, u->inB, st, kind == U_LOOP && f->st[st].kind == S_WHILE);
    for (int pass = 0, changed = 1; changed && pass < 8; pass++) { /* bodies of the functions of this file that are called */
        changed = 0;
        for (int i = 0; i < f->nst; i++)
            for (int ci = f->st[i].c0; u->inB[i] && ci < f->st[i].c1; ci++) {
                const int g = f->c[ci].fn;
                if (g >= 0 && f->st[f->fn[g].st].end > f->fn[g].st + 1 && !u->inB[f->fn[g].st + 1]) {
                    mark_tree(f, u->inB, f->fn[g].st, 0);
                    changed = 1;
                }
            }
    }
    {
        int counter = 0;
        if (kind == U_COMP || (kind == U_LOOP && f->st[st].kind == S_WHILE))
            seq_walk(cx, u, st, st + 1, -1, 0, &counter); /* the statement itself; for a while loop, its condition */
        if (kind != U_COMP)
            seq_walk(cx, u, st + 1, f->st[st].end, -1, 0, &counter);
    }
    collect_defs(cx, u);
    /* the names the repetition itself assigns */
    if (kind == U_LOOP && f->st[st].kind == S_FOR) {
        const int in = top_kw(f, &f->st[st], "in");
        for (int j = f->st[st].kw + 1; j < in; j++)
            if (name_read(f, j, f->st[st].kw))
                u->looptgt[var_tok(f, st, j)] = 1;
    } else if (kind == U_COMP) {
        int in_target = 0;
        for (int j = bracket + 1; j < f->t[bracket].match; j++) {
            if (f->t[j].up == bracket && kw_is(&f->t[j], "for"))
                in_target = 1;
            else if (f->t[j].up == bracket && kw_is(&f->t[j], "in"))
                in_target = 0;
            else if (in_target && name_read(f, j, bracket))
                u->looptgt[var_tok(f, st, j)] = 1;
        }
    }
    find_locals(cx, u);
    if (kind == U_FUNC) {
        const int g = cx->fn_of_st[st];
        if (g >= 0 && f->fn[g].netop && cx->brian_rep >= 0)
            u->comp_called[uf_find(cx->uf, cx->brian_rep)] = 1; /* the network advances between two calls */
        if (g >= 0 && f->fn[g].callback) { /* the driver picks the next arguments from what earlier calls returned */
            u->driver_args = 1;
            for (int k = 0; k < f->fn[g].npar; k++) {
                const int v = param_var(f, g, f->fn[g].par[k]);
                if (v >= 0 && v < u->nv)
                    u->tt[v] = u->tc[v] = T_ALWAYS, u->assigned[v] = 1;
            }
        }
    }
    for (int i = 0; i < f->nst; i++)
        for (int ci = f->st[i].c0; u->inB[i] && ci < f->st[i].c1; ci++) {
            const Call *c = &f->c[ci];
            u->has_exec |= (c->flags & C_EXEC) != 0;
            u->has_wait |= (c->flags & C_WAIT) != 0;
            const int rid = var_tok(f, i, c->root);
            if (c->nseg >= 1 && rid < cx->nuf && is_var(f, rid))
                u->comp_called[uf_find(cx->uf, rid)] = 1;
            {
                static const char *const readers[] = {"items", "keys", "values", "get", "format", "join", "split", "strip", "copy", "index", "count", "lower", "upper", "startswith",
                                                      "endswith", "replace", "astype", "reshape", "flatten", "ravel", "mean", "sum", "std", "tolist", "item", "info", "debug",
                                                      "warning", "draw", "num_qubits", "depth", "size", "count_ops", "to_dict", "qasm", NULL};
                if (c->nseg >= 1 && rid >= 0 && rid < u->nv && is_var(f, rid) && !(c->flags & (C_EXEC | C_WAIT | C_POST | C_BIND | C_CLOCK | C_DOWN | C_SYNC | C_STEP | C_PREP)) &&
                    !one_of_names(last_seg(c->path), readers))
                    u->mutated[rid] = 1;
            }
            if ((c->flags & C_STEP) && cx->brian_rep >= 0)
                u->comp_called[uf_find(cx->uf, cx->brian_rep)] = 1;
        }
    for (int pass = 0, changed = 1; changed && pass < 40; pass++) {
        changed = 0;
        for (int d = 0; d < u->ndefs; d++) {
            const Def *D = &u->defs[d];
            int o = range_has(cx, u, D->st, D->a, D->b);
            if (o < 2 && D->g < 0) { /* assigned only if a result says so: that is a dependence too */
                const int x = cond_has(cx, u, D->st);
                o = x > o ? x : o;
            }
            if (o)
                changed |= set_taint(u, D->id, D->g >= 0 ? entry_time(f, u, D->g) : eff_time(u, D->st), o);
        }
        for (int i = 0; i < f->nst; i++) {
            if (!u->inB[i])
                continue;
            const St *s = &f->st[i];
            const int t = eff_time(u, i);
            for (int ci = s->c0; ci < s->c1; ci++) {
                const Call *c = &f->c[ci];
                if (!has_args(c) || (c->flags & (C_EXEC | C_WAIT | C_BIND | C_POST | C_CLOCK)))
                    continue; /* what those do with their arguments is known */
                const int o = range_has(cx, u, i, c->open + 1, c->close);
                if (!o)
                    continue;
                if (is_outside(cx, c))
                    changed |= ext_add(u, c); /* it may keep the data and hand it back from another call */
                if (c->nseg == 1 && f->t[c->root].av >= 0) { /* self.method(...) */
                    if (c->fn < 0 && !u->self_all && !self_quiet(f, c) && !f->attr_set[f->t[c->root].av])
                        u->self_all = 1, changed = 1; /* a method defined elsewhere may store it in any attribute */
                } else if (c->nseg >= 1) { /* a call on an object with result data may store it there */
                    const int rid = var_tok(f, i, c->root);
                    if (is_var(f, rid))
                        changed |= set_taint(u, rid, t, o);
                } else if (c->fn < 0 && !c->flags) /* an unknown function may store it in its other arguments: a doubt, not a fact */
                    for (int j = c->open + 1; j < c->close; j++) {
                        const int v = f->t[j].k == K_NAME ? var_tok(f, i, j) : -1;
                        if (f->t[j].up == c->open && name_read(f, j, c->open) && is_var(f, v) && v < u->nv && (is_op(&f->t[j + 1], ",") || j + 1 == c->close) &&
                            taint_time(cx, u, v, 0) == T_NEVER) {
                            u->maybe[v] = 1;
                            if (f->t[j].id == f->self_id && f->t[j].av < 0 && !u->self_all)
                                u->self_all = 1, changed = 1;
                        }
                    }
            }
            if (s->kind == S_SIMPLE && (kw_is(&f->t[s->a], "return") || kw_is(&f->t[s->a], "yield")) && s->func >= 0) {
                const int g = cx->fn_of_st[s->func];
                const int o = g >= 0 && u->fn_taint[g] < 2 ? range_has(cx, u, i, s->a + 1, s->b) : 0;
                if (o > u->fn_taint[g])
                    u->fn_taint[g] = (unsigned char)o, changed = 1;
            }
        }
        for (int v = 0; v < cx->nuf && v < u->nv; v++)
            if (u->tt[v] != T_NEVER) { /* objects built from each other share what one of them was given */
                const int r = uf_find(cx->uf, v);
                if (u->comp_called[r] && u->tt[v] < u->gt[r])
                    u->gt[r] = u->tt[v], changed = 1;
                if (u->comp_called[r] && u->tc[v] < u->gc[r])
                    u->gc[r] = u->tc[v], changed = 1;
            }
    }
    /* does continuing the repetition depend on results? */
    if (kind == U_LOOP) {
        const St *L = &f->st[st];
        if (L->kind == S_WHILE && range_has(cx, u, st, L->kw + 1, L->b))
            u->control = 1;
        for (int i = st + 1; i < L->end && !u->control; i++) {
            const St *s = &f->st[i];
            if (s->kind != S_SIMPLE || !(kw_is(&f->t[s->a], "break") || kw_is(&f->t[s->a], "return")))
                continue;
            if (s->loop != st)
                continue; /* it leaves an inner loop */
            for (int p = s->parent; p >= 0 && p != st && !u->control; p = f->st[p].parent) {
                int q = p;
                while (q >= 0 && !u->control) { /* the conditions of this branch and of the branches before it */
                    const St *b = &f->st[q];
                    if ((b->kind == S_IF || b->kind == S_ELIF || b->kind == S_WHILE) && range_has(cx, u, q, b->kw + 1, b->b))
                        u->control = 1;
                    if (b->kind != S_ELIF && b->kind != S_ELSE)
                        break;
                    int prev = -1;
                    for (int k = (b->parent >= 0 ? b->parent + 1 : 0); k < q; k = f->st[k].end)
                        if (f->st[k].parent == b->parent)
                            prev = k;
                    q = prev;
                }
            }
        }
    }
    return u;
}

static int range_dep(Ctx *cx, Unit *u, int st, int a, int b, int depth);

/* How does what function g returns depend on results? */
static int fn_dep(Ctx *cx, Unit *u, int g, int depth)
{
    const SF *f = cx->f;
    if (u->fn_pure[g] >= 0)
        return u->fn_pure[g];
    if (depth > 8)
        return D_UNKNOWN;
    u->fn_pure[g] = D_INDEP; /* assumed while its own body is examined (recursion) */
    int r = D_INDEP;
    const int d = f->fn[g].st;
    for (int i = d + 1; i < f->st[d].end; i++) {
        const St *s = &f->st[i];
        if (s->func != d || s->kind != S_SIMPLE || !(kw_is(&f->t[s->a], "return") || kw_is(&f->t[s->a], "yield")))
            continue;
        r = dmax(r, range_dep(cx, u, i, s->a + 1, s->b, depth + 1));
    }
    return u->fn_pure[g] = (signed char)r;
}

static int dep_class(Ctx *cx, Unit *u, int id, int depth)
{
    const SF *f = cx->f;
    if (id < 0 || id >= u->nv)
        return D_INDEP;
    const int base = u->self_all && f->isattr[id] ? D_UNKNOWN | D_SELF : u->maybe[id] && taint_time(cx, u, id, 0) == T_NEVER ? D_UNKNOWN | D_ARG : D_INDEP;
    if (u->looptgt[id] || !u->assigned[id])
        return base;
    if (u->memo[id] >= 0)
        return u->memo[id];
    if (depth > 8)
        return D_UNKNOWN;
    u->memo[id] = (signed char)base; /* a name that depends on itself adds nothing */
    int r = base;
    for (int d = 0; d < u->ndefs; d++)
        if (u->defs[d].id == id)
            r = dmax(r, range_dep(cx, u, u->defs[d].st, u->defs[d].a, u->defs[d].b, depth + 1));
    return u->memo[id] = (signed char)r;
}

/* How do the tokens [a, b) of statement st depend on results of executions?
 * D_FEEDBACK: through data this file shows. D_UNKNOWN: possibly, through state that is not visible here. */
static int range_dep(Ctx *cx, Unit *u, int st, int a, int b, int depth)
{
    const SF *f = cx->f;
    const St *s = &f->st[st];
    int r = D_INDEP;
    for (int ci = s->c0; ci < s->c1; ci++) {
        const Call *c = &f->c[ci];
        if (c->root < a || c->root >= b || c->open >= b)
            continue;
        int x = D_INDEP;
        if (c->fn >= 0)
            x = fn_dep(cx, u, c->fn, depth);
        else if (is_outside(cx, c) && ext_has(u, c))
            x = D_UNKNOWN;
        else if (!c->flags)
            x = D_OPAQUE;
        r = dmax(r, x);
    }
    for (int i = a; i < b; i++)
        if (name_read(f, i, a))
            r = dmax(r, dep_class(cx, u, var_tok(f, st, i), depth));
    return r;
}

/* ------------------------------------------------------------------ */
/* which code repeats                                                  */
/* ------------------------------------------------------------------ */
static int stmt_repeats(const Ctx *cx, int st)
{
    const SF *f = cx->f;
    if (f->st[st].loop >= 0)
        return 1;
    const int g = f->st[st].func >= 0 ? cx->fn_of_st[f->st[st].func] : -1;
    return g >= 0 && (f->fn[g].netop || f->fn[g].callback || f->fn[g].rep_from >= 0);
}

static void mark_repeated(Ctx *cx)
{
    SF *f = cx->f;
    for (int ci = 0; ci < f->nc; ci++) {
        const Call *c = &f->c[ci];
        const int netop_ctor = seg_is(c->path, "NetworkOperation");
        if (!(c->flags & C_DRIVER) && !netop_ctor)
            continue;
        for (int j = c->open + 1; j < c->close; j++) {
            if (!name_read(f, j, c->open))
                continue;
            for (int k = 0; k < f->nfn; k++)
                if (f->fn[k].name == f->t[j].id && !f->fn[k].netop && !f->fn[k].callback) {
                    if (netop_ctor)
                        f->fn[k].netop = 1, f->fn[k].rep_why = "NetworkOperation";
                    else
                        f->fn[k].callback = 1, f->fn[k].rep_why = c->path;
                    f->fn[k].rep_line = f->t[c->root].line;
                }
        }
    }
    for (int k = 0; k < f->nfn; k++) {
        const int d = f->fn[k].st;
        for (int i = d + 1; i < f->st[d].end; i++)
            for (int ci = f->st[i].c0; f->st[i].func == d && ci < f->st[i].c1; ci++) {
                f->fn[k].has_exec |= (f->c[ci].flags & C_EXEC) != 0;
                f->fn[k].has_wait |= (f->c[ci].flags & C_WAIT) != 0;
            }
    }
    for (int pass = 0, changed = 1; changed && pass < 12; pass++) {
        changed = 0;
        for (int ci = 0; ci < f->nc; ci++) {
            const Call *c = &f->c[ci];
            if (c->fn < 0)
                continue;
            Fn *g = &f->fn[c->fn];
            const int caller = f->st[c->st].func >= 0 ? cx->fn_of_st[f->st[c->st].func] : -1;
            if (caller >= 0 && !f->fn[caller].has_exec && g->has_exec)
                f->fn[caller].has_exec = 1, changed = 1;
            if (caller >= 0 && !f->fn[caller].has_wait && g->has_wait)
                f->fn[caller].has_wait = 1, changed = 1;
            if (!g->netop && !g->callback && g->nrep < 4 && (c->comp >= 0 || stmt_repeats(cx, c->st))) {
                int known = 0;
                for (int k = 0; k < g->nrep; k++)
                    known |= g->reps[k] == ci;
                if (!known) {
                    g->reps[g->nrep++] = ci, changed = 1;
                    if (g->rep_from < 0)
                        g->rep_from = ci;
                }
            }
        }
    }
}

/* Where a statement is repeated: the unit, and the call through which the unit reaches the statement's function. */
typedef struct {
    Unit *u;
    int via; /* call, -1 if the statement is in the unit's own text */
} Place;

static void place_add(Place *out, int *n, int max, Unit *u, int via)
{
    for (int i = 0; i < *n; i++)
        if (out[i].u == u)
            return;
    if (u && *n < max)
        out[*n].u = u, out[*n].via = via, ++*n;
}

static void places_of_stmt(Ctx *cx, int st, int via, int depth, Place *out, int *n, int max)
{
    const SF *f = cx->f;
    if (*n >= max || depth > 6)
        return;
    if (f->st[st].loop >= 0) {
        place_add(out, n, max, get_unit(cx, U_LOOP, f->st[st].loop, -1), via);
        return;
    }
    const int g = f->st[st].func >= 0 ? cx->fn_of_st[f->st[st].func] : -1;
    if (g < 0)
        return;
    if (f->fn[g].netop || f->fn[g].callback) {
        place_add(out, n, max, get_unit(cx, U_FUNC, f->fn[g].st, -1), via);
        return;
    }
    for (int k = 0; k < f->fn[g].nrep; k++) {
        const int ci = f->fn[g].reps[k];
        const Call *c = &f->c[ci];
        if (c->comp >= 0)
            place_add(out, n, max, get_unit(cx, U_COMP, c->st, c->comp), via >= 0 ? via : ci);
        else
            places_of_stmt(cx, c->st, via >= 0 ? via : ci, depth + 1, out, n, max);
    }
}

static int places_of_call(Ctx *cx, const Call *c, Place *out, int max)
{
    int n = 0;
    if (c->comp >= 0)
        place_add(out, &n, max, get_unit(cx, U_COMP, c->st, c->comp), -1);
    else
        places_of_stmt(cx, c->st, -1, 0, out, &n, max);
    return n;
}

/* "the for loop at line 12 (through step(), called at line 15)" */
static char *where(const Ctx *cx, const Unit *u, int st, int via)
{
    const SF *f = cx->f;
    const int line = f->st[u->st].line;
    char *base;
    if (u->kind == U_COMP)
        base = keep(cx, xfmt(g_ja ? "行 %d の内包表記" : "the comprehension at line %d", f->t[u->bracket].line));
    else if (u->kind == U_LOOP)
        base = keep(cx, g_ja ? xfmt("行 %d の %s ループ", line, f->st[u->st].kind == S_FOR ? "for" : "while")
                                : xfmt("the %s loop at line %d", f->st[u->st].kind == S_FOR ? "for" : "while", line));
    else {
        const Fn *g = &f->fn[cx->fn_of_st[u->st]];
        if (g->netop)
            base = keep(cx, xfmt(g_ja ? "関数 %s()（Brian2 が毎ステップ呼ぶ %s、行 %d）" : "function %s(), which Brian2 calls every time step (%s, line %d)",
                                 f->idn[g->name], g->rep_why, g->rep_line));
        else
            base = keep(cx, xfmt(g_ja ? "関数 %s()（%s が繰り返し呼ぶ、行 %d）" : "function %s(), which %s calls repeatedly (line %d)", f->idn[g->name],
                                 g->rep_why ? g->rep_why : "?", g->rep_line));
    }
    if (via >= 0 && f->st[st].func >= 0 && cx->fn_of_st[f->st[st].func] >= 0) {
        const Fn *g = &f->fn[cx->fn_of_st[f->st[st].func]];
        return keep(cx, xfmt(g_ja ? "%s（%s() 経由、行 %d で呼び出し）" : "%s (through %s(), called at line %d)", base, f->idn[g->name], f->t[f->c[via].root].line));
    }
    return base;
}

/* ------------------------------------------------------------------ */
/* rules R and T                                                       */
/* ------------------------------------------------------------------ */
static int varies(const Ctx *cx, const Unit *u, const Call *c)
{
    const SF *f = cx->f;
    for (int i = c->root; i < c->close; i++) {
        const int v = f->t[i].k == K_NAME ? var_tok(f, c->st, i) : -1;
        if (name_read(f, i, c->root) && v >= 0 && v < u->nv && (u->assigned[v] || u->looptgt[v] || u->mutated[v]))
            return 1;
    }
    return 0;
}

/* The 'lambda' whose body holds call c, or -1. */
static int lambda_of(const SF *f, const Call *c)
{
    const St *s = &f->st[c->st];
    int best = -1;
    for (int i = s->a; i < c->root; i++) {
        if (!kw_is(&f->t[i], "lambda"))
            continue;
        /* the lambda's body runs to the end of the bracket it is in, or of the statement */
        const int end = f->t[i].up >= 0 ? f->t[f->t[i].up].match : s->b;
        int colon = -1, stop = end;
        for (int j = i + 1; j < end && colon < 0; j++)
            if (f->t[j].up == f->t[i].up && is_op(&f->t[j], ":"))
                colon = j;
        for (int j = (colon < 0 ? i : colon) + 1; j < end; j++)
            if (f->t[j].up == f->t[i].up && is_op(&f->t[j], ",")) {
                stop = j; /* the next argument of the call the lambda is passed to */
                break;
            }
        if (colon >= 0 && c->root > colon && c->root < stop)
            best = i;
    }
    return best;
}

/* An execution written inside a lambda runs when the lambda is called, not where it is written. */
static int rule_lambda(Ctx *cx, const Call *c)
{
    SF *f = cx->f;
    const int lam = lambda_of(f, c);
    if (lam < 0)
        return 0;
    const St *s = &f->st[c->st];
    int uses_param = 0;
    for (int j = lam + 1; j < s->b && !(f->t[j].up == f->t[lam].up && is_op(&f->t[j], ":")); j++)
        if (f->t[j].k == K_NAME && !is_pykw(&f->t[j]))
            for (int k = c->root; k <= c->close && !uses_param; k++)
                uses_param = name_read(f, k, c->root) && f->t[k].id == f->t[j].id;
    const Call *driver = NULL;
    int mapped = 0;
    for (int ci = 0; ci < f->nc && !driver; ci++) {
        const Call *d = &f->c[ci];
        const char *m = last_seg(d->path);
        const int holds = d->st == c->st && d->open < lam && d->close > lam; /* the lambda is an argument of this call */
        if (holds && (!strcmp(m, "map") || !strcmp(m, "starmap") || !strcmp(m, "imap")))
            driver = d, mapped = 1;
        if (!(d->flags & C_DRIVER))
            continue;
        if (holds)
            driver = d;
        else if (s->kind == S_SIMPLE && s->eq == s->a + 1 && lam == s->eq + 1) /* name = lambda ...: is the name handed to a driver? */
            for (int j = d->open + 1; j < d->close && !driver; j++)
                if (name_read(f, j, d->open) && f->t[j].id == f->t[s->a].id)
                    driver = d;
    }
    if (!driver)
        return 1; /* nothing here says how often the lambda is called */
    if (mapped)
        report(cx->out, R1, L_CHECK, f, c->root,
               xfmt(g_ja ? "`%s(...)` は lambda の中にあり、`%s`（行 %d）がそれを要素ごとに呼ぶ" : "`%s(...)` is in a lambda that `%s` (line %d) applies to every element", c->path,
                    driver->path, f->t[driver->root].line));
    else if (uses_param)
        report(cx->out, R1F, L_NOTE, f, c->root,
               xfmt(g_ja ? "`%s(...)` は lambda の中にあり、`%s`（行 %d）がそれを繰り返し呼ぶ。引数は呼び出し側がそれまでの戻り値から決めている"
                         : "`%s(...)` is in a lambda that `%s` (line %d) calls repeatedly: its arguments are chosen by the caller from earlier return values",
                    c->path, driver->path, f->t[driver->root].line));
    return 1;
}

/* Is the statement under a condition inside its repetition (so it need not run every time)? */
static int under_cond(const SF *f, const Unit *u, int st)
{
    for (int q = f->st[st].parent, guard = 0; q >= 0 && q != u->st && guard < 64; q = f->st[q].parent, guard++) {
        const int k = f->st[q].kind;
        if (k == S_DEF || k == S_CLASS)
            break;
        if (k == S_IF || k == S_ELIF || k == S_EXCEPT || (k == S_ELSE && q > 0))
            return 1;
    }
    return 0;
}

static void rules_rt(Ctx *cx)
{
    SF *f = cx->f;
    for (int ci = 0; ci < f->nc; ci++) {
        const Call *c = &f->c[ci];
        const unsigned fl = c->flags;
        if (!(fl & (C_EXEC | C_PREP | C_BUILD | C_DOWN | C_UP | C_STATE)))
            continue;
        if ((fl & C_EXEC) && rule_lambda(cx, c))
            continue;
        Place pl[4];
        const int npl = places_of_call(cx, c, pl, 4);
        if (!npl)
            continue;
        Unit *u = pl[0].u;
        char *w = where(cx, u, c->st, pl[0].via);
        if (fl & C_EXEC) {
            int rule_of[4], level_of[4];
            const char *why_of[4];
            for (int k = 0; k < npl; k++) { /* the same call can be repeated from several places, with different answers */
                Unit *v = pl[k].u;
                const int dv = range_dep(cx, v, c->st, c->root, c->close + 1, 0), fb = exec_feedback(cx, v, c);
                int d = fb ? D_FEEDBACK : D_CLASS(dv), chain = 0;
                const char *why_en = "", *why_ja = "";
                if (fb == 2)
                    why_en = v->driver_args ? ": its arguments are chosen by the caller from earlier return values" : ": its arguments depend on results of earlier repetitions",
                    why_ja = v->driver_args ? "。引数は呼び出し側がそれまでの戻り値から決めている" : "。引数が前の反復までの結果に依存している";
                else if (v->control)
                    d = D_FEEDBACK, why_en = ": whether the repetition continues depends on results", why_ja = "。繰り返しを続けるかどうかが結果で決まる";
                else if (fb == 1)
                    chain = 1;
                else if (d == D_UNKNOWN && (dv & D_SELF))
                    why_en = ": results go into a method of the object that this file does not define, and attributes of the object are used here",
                    why_ja = "。結果が、このファイルに定義のないメソッドに渡されており、ここではそのオブジェクトの属性を使っている";
                else if (d == D_UNKNOWN && (dv & D_ARG))
                    why_en = ": results are passed to a function together with a value used here, and whether it stores them there is not visible",
                    why_ja = "。結果が、ここで使う値と一緒に関数へ渡されており、その関数が結果をそこへ保存するかどうかは見えない";
                else if (d == D_UNKNOWN)
                    why_en = ": results are handed to code outside this file, and a value used here comes back from it",
                    why_ja = "。結果をこのファイルの外のコードに渡しており、ここで使う値がそこから戻ってくる";
                else if (dv & D_OPAQUE)
                    why_en = "; calls this tool cannot see into were assumed not to pass results on",
                    why_ja = "。中身を追えない呼び出しは、結果を持ち回らないものと仮定した";
                const int overlap = (fl & C_ASYNC) && !v->has_wait && d == D_INDEP && !chain; /* submitted here, collected elsewhere */
                if (overlap && !(dv & D_OPAQUE))
                    why_en = "; the repetition does not wait for each result, so the round trips overlap, but every one is still a submission of its own",
                    why_ja = "。反復の中では結果を待っていないので往復どうしは重なるが、投入は1件ずつ別になっている";
                rule_of[k] = chain ? R1C : d == D_INDEP ? (varies(cx, v, c) ? R1 : -1) : d == D_FEEDBACK ? R1F : R1U;
                /* -1: the same execution repeated unchanged, a repetition for statistics and not a sweep */
                level_of[k] = rule_of[k] == R1F || rule_of[k] == R1C ? L_NOTE : rule_of[k] == R1 && !(fl & C_HEUR) && !(dv & D_OPAQUE) ? L_DEFINITE : L_CHECK;
                if (overlap && starts(c->canon, "cudaq."))
                    level_of[k] = L_NOTE; /* the asynchronous calls are that library's own way of spreading work */
                why_of[k] = g_ja ? why_ja : why_en;
            }
            for (int k = 0; k < npl; k++) {
                int first = rule_of[k] >= 0, others = 0, other = -1;
                for (int j = 0; j < k; j++)
                    first &= rule_of[j] != rule_of[k];
                if (!first)
                    continue;
                for (int j = k + 1; j < npl; j++)
                    if (rule_of[j] == rule_of[k]) {
                        level_of[k] = level_of[j] < level_of[k] ? level_of[j] : level_of[k];
                        other = other < 0 ? j : other;
                        others++;
                    }
                const char *also = "";
                if (others == 1)
                    also = keep(cx, xfmt(g_ja ? "（%s からも同じ）" : " (the same from %s)", where(cx, pl[other].u, c->st, pl[other].via)));
                else if (others > 1)
                    also = keep(cx, xfmt(g_ja ? "（%s ほか %d か所からも同じ）" : " (the same from %s and %d more place(s))",
                                         where(cx, pl[other].u, c->st, pl[other].via), others - 1));
                report(cx->out, rule_of[k], level_of[k], f, c->root,
                       xfmt(g_ja ? "`%s(...)` を、%sが繰り返し実行する%s%s" : "`%s(...)` is executed by %s%s%s", c->path, where(cx, pl[k].u, c->st, pl[k].via),
                            why_of[k], also));
            }
        }
        const int cond = under_cond(f, u, c->st);
        const char *cs = !cond ? "" : g_ja ? "（条件の下にあり、毎回とは限らない）" : " (under a condition: not necessarily every time)";
        const char *ts = !(fl & C_TORCH) ? "" : g_ja ? "（実行時にその装置が GPU である場合）" : " (if the device is a GPU when this runs)";
        if ((fl & C_PREP) && !(fl & C_EXEC)) {
            const int v = varies(cx, u, c);
            if (!v || u->has_exec)
                report(cx->out, R2, v || cond || (fl & C_HEUR) ? L_CHECK : L_DEFINITE, f, c->root,
                       xfmt(g_ja ? "`%s(...)`、%sの中。%s%s" : "`%s(...)` in %s; %s%s", c->path, w,
                            v ? (g_ja ? "引数は反復ごとに変わる" : "its arguments change from one iteration to the next")
                              : (g_ja ? "引数は毎回同じ" : "its arguments are the same every time"),
                            cs));
        }
        if ((fl & C_BUILD) && u->has_exec)
            report(cx->out, R4, L_CHECK, f, c->root, xfmt(g_ja ? "`%s(...)`、%sの中%s" : "`%s(...)` in %s%s", c->path, w, cs));
        if (fl & C_STATE)
            report(cx->out, T3, L_CHECK, f, c->root, xfmt(g_ja ? "`%s(...)`、%sの中%s" : "`%s(...)` in %s%s", c->path, w, cs));
        else if (fl & C_DOWN)
            report(cx->out, T1, cond || (fl & C_HEUR) ? L_CHECK : L_DEFINITE, f, c->root,
                   xfmt(g_ja ? "`%s(...)`、%sの中%s%s" : "`%s(...)` in %s%s%s", c->path, w, cs, ts));
        if (fl & C_UP)
            report(cx->out, T2, cond || (fl & C_HEUR) ? L_CHECK : L_DEFINITE, f, c->root,
                   xfmt(g_ja ? "`%s(...)`、%sの中%s%s" : "`%s(...)` in %s%s%s", c->path, w, cs, ts));
    }
    for (int k = 0; k < f->nfn; k++) /* a kernel defined inside repeated code is compiled again each time */
        if (f->fn[k].kernel && f->st[f->fn[k].st].parent >= 0 && stmt_repeats(cx, f->fn[k].st)) {
            Place pl[1];
            int npl = 0;
            places_of_stmt(cx, f->fn[k].st, -1, 0, pl, &npl, 1);
            if (npl)
                report(cx->out, R2, L_DEFINITE, f, f->st[f->fn[k].st].kw,
                       xfmt(g_ja ? "カーネル `%s` の定義、%sの中" : "definition of kernel `%s` in %s", f->idn[f->fn[k].name],
                            where(cx, pl[0].u, f->fn[k].st, pl[0].via)));
        }
}

/* Is this statement, with everything nested in it, an execution? Returns the call, or -1. */
static int exec_in(const SF *f, int st)
{
    for (int i = st; i < f->st[st].end; i++)
        for (int ci = f->st[i].c0; ci < f->st[i].c1; ci++)
            if ((f->c[ci].flags & C_EXEC) || (f->c[ci].fn >= 0 && f->fn[f->c[ci].fn].has_exec))
                return ci;
    return -1;
}

/* The statements [a, b) are the children of one block: compare each execution with the one before it. */
static void r3_block(Ctx *cx, Unit *u, int a, int b, unsigned char *tset)
{
    SF *f = cx->f;
    int prev = -1, prev_call = -1;
    for (int e = a; e < b; e = f->st[e].end > e ? f->st[e].end : e + 1) {
        const int ek = f->st[e].kind;
        if (ek == S_DEF || ek == S_CLASS || ek == S_FOR || ek == S_WHILE)
            continue; /* an inner loop is a repetition of its own */
        const int call = exec_in(f, e);
        if (call < 0)
            continue;
        if (ek != S_SIMPLE && f->st[e].end > e + 1)
            r3_block(cx, u, e + 1, f->st[e].end, tset); /* executions inside the same branch */
        int alt = 0; /* another branch of the statement that holds the earlier execution: only one of the two runs */
        if (prev >= 0 && (ek == S_ELIF || ek == S_ELSE || ek == S_EXCEPT || ek == S_FINALLY)) {
            alt = 1;
            for (int q = f->st[prev].end; q < e && alt; q = f->st[q].end)
                alt = f->st[q].kind == S_ELIF || f->st[q].kind == S_ELSE || f->st[q].kind == S_EXCEPT;
        }
        const int both_async = prev >= 0 && !u->has_wait && (f->c[call].flags & C_ASYNC) && (f->c[prev_call].flags & C_ASYNC);
        if (prev >= 0 && !alt && !both_async) {
            int opaque = 0;
            memset(tset, 0, (size_t)f->nvar + 1);
            for (int i = prev; i < e; i++) { /* forward, from the earlier execution to this one */
                const St *s = &f->st[i];
                int hit = i < f->st[prev].end; /* everything the earlier statement assigns is its result */
                for (int j = s->eq >= 0 ? s->eq + 1 : s->kw; j < s->b && !hit; j++)
                    hit = name_read(f, j, s->a) && tset[var_tok(f, i, j)];
                if (hit && s->kind == S_SIMPLE && s->eq >= 0)
                    for (int j = s->a; j < s->eq; j++)
                        if (f->t[j].up < 0 && name_read(f, j, s->a))
                            tset[var_tok(f, i, j)] = 1;
                if (hit && s->kind == S_FOR)
                    for (int j = s->kw + 1; j < top_kw(f, s, "in"); j++)
                        if (name_read(f, j, s->kw))
                            tset[var_tok(f, i, j)] = 1;
                for (int ci = s->c0; ci < s->c1 && i >= f->st[prev].end; ci++) {
                    const Call *c = &f->c[ci];
                    int arg_hit = 0;
                    for (int j = c->open + 1; j < c->close && !arg_hit; j++)
                        arg_hit = name_read(f, j, c->open) && tset[var_tok(f, i, j)];
                    if (c->nseg >= 1 && arg_hit && is_var(f, var_tok(f, i, c->root)))
                        tset[var_tok(f, i, c->root)] = 1;
                    if (c->flags & (C_EXEC | C_WAIT | C_POST | C_BIND))
                        continue;
                    /* the earlier result may reach the next execution by a way that is not followed here */
                    if (c->fn >= 0 || (arg_hit && (is_outside(cx, c) || (c->nseg == 1 && f->t[c->root].av >= 0))))
                        opaque = 1;
                }
            }
            int uses = 0;
            for (int i = e; i < f->st[e].end && !uses; i++)
                for (int ci = f->st[i].c0; ci < f->st[i].c1 && !uses; ci++) {
                    const Call *c = &f->c[ci];
                    if (!(c->flags & (C_EXEC | C_BIND)) && !(c->fn >= 0 && f->fn[c->fn].has_exec))
                        continue;
                    for (int j = c->root; j < c->close && !uses; j++)
                        uses = name_read(f, j, c->root) && tset[var_tok(f, i, j)];
                }
            if (!uses && !opaque)
                report(cx->out, R3, L_CHECK, f, f->c[call].root,
                       xfmt(g_ja ? "`%s(...)` は、同じ反復の中の行 %d の実行の結果を使っていない（%s）" : "`%s(...)` does not use the result of the execution at line %d of the same iteration (%s)",
                            f->c[call].path, f->t[f->c[prev_call].root].line, where(cx, u, e, -1)));
        }
        prev = e, prev_call = call;
    }
}

static void rule_r3(Ctx *cx)
{
    SF *f = cx->f;
    unsigned char *tset = xalloc((size_t)f->nvar + 1);
    for (int ui = 0; ui < cx->nunits; ui++) {
        Unit *u = cx->units[ui];
        if (u->kind != U_COMP && u->has_exec)
            r3_block(cx, u, u->st + 1, f->st[u->st].end, tset);
    }
    free(tset);
}

/* ------------------------------------------------------------------ */
/* rules M: timed regions                                              */
/* ------------------------------------------------------------------ */
typedef struct {
    int start, end, var;
    unsigned clock;
} Region;

static int timer_start(const SF *f, int si, int *var, unsigned *clock)
{
    const St *s = &f->st[si];
    if (s->kind != S_SIMPLE || s->eq != s->a + 1 || s->aug || f->t[s->a].k != K_NAME)
        return 0;
    const int ci = whole_call(f, s, s->eq + 1, s->b);
    if (ci < 0 || !(f->c[ci].flags & C_CLOCK))
        return 0;
    *var = f->t[s->a].id, *clock = f->c[ci].ret;
    return 1;
}

/* The statement inside k where a later reading minus `var` is formed; *left is the token before the '-'. */
static int find_stop(const SF *f, int k, int var, int *left)
{
    for (int i = k; i < f->st[k].end; i++) {
        const St *s = &f->st[i];
        for (int j = s->a + 1; j + 1 < s->b; j++) {
            const Tk *l = &f->t[j - 1], *r = &f->t[j + 1];
            if (!is_op(&f->t[j], "-") || r->k != K_NAME || r->id != var)
                continue;
            if (!(l->k == K_NAME || l->k == K_NUM || is_op(l, ")") || is_op(l, "]")))
                continue;
            if (j + 2 < s->b && (is_op(&f->t[j + 2], ".") || is_op(&f->t[j + 2], "(") || is_op(&f->t[j + 2], "[")))
                continue;
            *left = j - 1;
            return i;
        }
    }
    return -1;
}

static void rules_m(Ctx *cx)
{
    SF *f = cx->f;
    Region *rg = NULL;
    int nrg = 0;
    for (int S = 0; S < f->nst; S++) {
        int var, left = -1;
        unsigned clock;
        if (!timer_start(f, S, &var, &clock))
            continue;
        const int parent = f->st[S].parent, lim = parent >= 0 ? f->st[parent].end : f->nst;
        for (int k = f->st[S].end; k < lim; k = f->st[k].end) {
            const int x = find_stop(f, k, var, &left);
            int v2;
            unsigned c2;
            if (x >= 0) {
                int E = x; /* the end timestamp: taken in the statement itself, or read earlier into a name */
                const Tk *l = &f->t[left];
                if (l->k == K_NAME && !(left > 0 && is_op(&f->t[left - 1], ".")))
                    for (int y = x - 1; y > S; y--)
                        if (timer_start(f, y, &v2, &c2) && v2 == l->id) {
                            E = y;
                            break;
                        }
                Region r = {S, E, var, clock};
                PUSH(rg, nrg, r);
                break;
            }
            if (timer_start(f, k, &v2, &c2) && v2 == var)
                break; /* started again before it was read */
        }
    }
    for (int ri = 0; ri < nrg; ri++) {
        const Region r = rg[ri];
        const char *tname = f->idn[r.var];
        const int l0 = f->st[r.start].line, l1 = f->st[r.end].line;
        int n_exec = 0, n_rel = 0, n_wait = 0, has_loop = 0, last_gpu = -1, first_exec = -1;
        for (int i = r.start + 1; i < r.end; i++) {
            const St *s = &f->st[i];
            has_loop |= s->kind == S_FOR || s->kind == S_WHILE;
            for (int ci = s->c0; ci < s->c1; ci++) {
                const Call *c = &f->c[ci];
                const int ex = (c->flags & C_EXEC) || (c->fn >= 0 && f->fn[c->fn].has_exec);
                if (ex && first_exec < 0)
                    first_exec = ci;
                n_exec += ex;
                n_wait += (c->flags & (C_WAIT | C_STEP)) != 0;
                n_rel += ex || (c->flags & (C_WAIT | C_GPUOP | C_UP | C_DOWN | C_STEP | C_ASYNC)) != 0;
                if (c->flags & (C_GPUOP | C_UP))
                    last_gpu = ci;
                has_loop |= ex && c->comp >= 0;
            }
        }
        if (!n_rel)
            continue; /* this timer measures something this tool has no opinion about */
        /* M1: submitted inside, not finished inside */
        for (int i = r.start + 1; i < r.end; i++)
            for (int ci = f->st[i].c0; ci < f->st[i].c1; ci++) {
                const Call *c = &f->c[ci];
                if (!(c->flags & C_ASYNC))
                    continue;
                int done = 0;
                for (int k = ci + 1; k < f->nc && f->c[k].st < r.end && !done; k++)
                    done = (f->c[k].flags & C_WAIT) || (f->c[k].fn >= 0 && f->fn[f->c[k].fn].has_wait);
                if (!done)
                    report(cx->out, M1, (c->flags & C_EXEC) && !(c->flags & C_HEUR) ? L_DEFINITE : L_CHECK, f, c->root,
                           xfmt(g_ja ? "`%s(...)` の完了を待たないまま、計測 `%s`（行 %d〜%d）が終わる" : "`%s(...)` is not waited for before the timer `%s` (lines %d-%d) stops",
                                c->path, tname, l0, l1));
            }
        /* M1B: waited for inside, submitted before */
        for (int i = r.start + 1; i < r.end; i++)
            for (int ci = f->st[i].c0; ci < f->st[i].c1; ci++) {
                const Call *c = &f->c[ci];
                if (!(c->flags & C_WAIT) || c->nseg != 1 || c->prev >= 0)
                    continue;
                const int h = f->t[c->root].id;
                int inside = 0, before = -1;
                for (int k = r.start + 1; k < r.end && !inside; k++) {
                    const St *s = &f->st[k];
                    inside = (s->kind == S_SIMPLE && s->eq == s->a + 1 && f->t[s->a].id == h) || (s->kind == S_FOR && s->kw + 1 < s->b && f->t[s->kw + 1].id == h);
                }
                for (int k = r.start - 1; k >= 0 && before < 0 && !inside; k--) {
                    const St *s = &f->st[k];
                    if (s->func != f->st[r.start].func || s->kind != S_SIMPLE || s->eq != s->a + 1 || f->t[s->a].id != h)
                        continue;
                    const int a = whole_call(f, s, s->eq + 1, s->b);
                    if (a >= 0 && (f->c[a].flags & C_ASYNC))
                        before = k;
                    break;
                }
                if (before >= 0)
                    report(cx->out, M1B, L_CHECK, f, c->root,
                           xfmt(g_ja ? "`%s(...)` が待っているのは行 %d で投入したジョブで、計測 `%s` の開始（行 %d）より前である"
                                     : "`%s(...)` waits for a job submitted at line %d, before the timer `%s` starts (line %d)",
                                c->path, f->st[before].line, tname, l0));
            }
        /* M2: device work, no synchronisation before the end */
        if (last_gpu >= 0) {
            int sync = 0;
            for (int k = last_gpu + 1; k < f->nc && f->c[k].st < r.end; k++)
                sync |= (f->c[k].flags & (C_SYNC | C_DOWN)) != 0;
            if (!sync)
                report(cx->out, M2, f->c[last_gpu].flags & C_HEUR ? L_CHECK : L_DEFINITE, f, f->c[last_gpu].root,
                       xfmt(g_ja ? "計測 `%s`（行 %d〜%d）は、`%s(...)` のあと同期せずに終わる%s" : "the timer `%s` (lines %d-%d) stops after `%s(...)` without a synchronisation%s",
                            tname, l0, l1, f->c[last_gpu].path,
                            !(f->c[last_gpu].flags & C_TORCH) ? "" : g_ja ? "（実行時にその装置が GPU である場合）" : " (if the device is a GPU when this runs)"));
        }
        /* M3: the rest of the iteration is not in the region */
        {
            int b0 = -1, b1 = -1, covered = 0;
            const int L = f->st[r.start].loop, g = f->st[r.start].func >= 0 ? cx->fn_of_st[f->st[r.start].func] : -1;
            if (L >= 0)
                b0 = L + 1, b1 = f->st[L].end;
            else if (g >= 0 && (f->fn[g].netop || f->fn[g].callback || f->fn[g].rep_from >= 0))
                b0 = f->fn[g].st + 1, b1 = f->st[f->fn[g].st].end;
            for (int q = 0; q < nrg && !covered; q++) {
                if (q == ri)
                    continue;
                covered = rg[q].start < r.start && rg[q].end > r.end && f->st[rg[q].start].func == f->st[r.start].func;
                if (g >= 0 && f->fn[g].rep_from >= 0) {
                    const int cs = f->c[f->fn[g].rep_from].st;
                    covered |= rg[q].start < cs && rg[q].end > cs;
                }
            }
            if (b0 >= 0 && !covered) {
                char list[400];
                int n = 0, count = 0;
                list[0] = 0;
                for (int i = b0; i < b1; i++) {
                    if (i >= r.start && i <= r.end)
                        continue;
                    if (f->st[i].kind == S_DEF) { /* a nested definition is not executed here */
                        i = f->st[i].end - 1;
                        continue;
                    }
                    for (int ci = f->st[i].c0; ci < f->st[i].c1; ci++) {
                        const Call *c = &f->c[ci];
                        if (!(c->flags & (C_PREP | C_BIND | C_BUILD | C_EXEC | C_WAIT | C_POST | C_DOWN | C_UP | C_STATE | C_STEP)) &&
                            !(c->fn >= 0 && f->fn[c->fn].has_exec))
                            continue;
                        if (count++ < 5 && n < 320)
                            n += snprintf(list + n, sizeof list - (size_t)n, "%s`%s` (%s %d)", n ? ", " : "", c->path, g_ja ? "行" : "line", f->t[c->root].line);
                    }
                }
                if (count)
                    report(cx->out, M3, L_CHECK, f, f->st[r.start].a,
                           xfmt(g_ja ? "計測 `%s`（行 %d〜%d）の外に、同じ反復の処理がある：%s%s" : "the timer `%s` (lines %d-%d) leaves out work of the same iteration: %s%s", tname,
                                l0, l1, list, count > 5 ? (g_ja ? " ほか" : " and more") : ""));
            }
        }
        if (n_exec && !has_loop && !stmt_repeats(cx, r.start) && first_exec >= 0)
            report(cx->out, M4, L_NOTE, f, f->st[r.start].a,
                   xfmt(g_ja ? "計測 `%s`（行 %d〜%d）は `%s(...)` を1回だけ測っている" : "the timer `%s` (lines %d-%d) times `%s(...)` once", tname, l0, l1,
                        f->c[first_exec].path));
        if ((r.clock & V_CTIMER) && (n_exec || n_wait))
            report(cx->out, M5, L_CHECK, f, f->st[r.start].eq + 1,
                   xfmt(g_ja ? "計測 `%s`（行 %d〜%d）は CPU 時間の時計を使っているが、区間の中に待ちがある" : "the timer `%s` (lines %d-%d) uses a CPU-time clock, and the region waits", tname,
                        l0, l1));
        else if (r.clock & V_WTIMER)
            report(cx->out, M5, L_NOTE, f, f->st[r.start].eq + 1,
                   xfmt(g_ja ? "計測 `%s`（行 %d〜%d）は調整されうる壁時計を使っている" : "the timer `%s` (lines %d-%d) uses a wall clock that can be adjusted", tname, l0, l1));
    }
    free(rg);
    /* M6: times reported by the other side */
    static const char *const attrs[] = {"time_taken", "time_taken_execute", "usage_estimation", NULL};
    for (int i = 1; i < f->nt; i++) {
        const Tk *t = &f->t[i];
        int hit = 0;
        if (t->k == K_NAME && is_op(&f->t[i - 1], "."))
            for (const char *const *a = attrs; *a && !hit; a++)
                hit = kw_is(t, *a);
        if (t->k == K_STR && t->len < 40)
            for (int j = 0; j + 10 <= t->len && !hit; j++)
                hit = !memcmp(t->s + j, "time_taken", 10);
        if (!hit)
            continue;
        int dup = 0;
        for (int k = 0; k < cx->out->n; k++)
            dup |= cx->out->v[k].rule == M6 && cx->out->v[k].line == t->line;
        if (!dup)
            report(cx->out, M6, L_NOTE, f, i, xfmt("`%.*s`", t->len, t->s));
    }
    for (int ci = 0; ci < f->nc; ci++)
        if (f->c[ci].flags & C_REPORTED)
            report(cx->out, M6, L_NOTE, f, f->c[ci].root, xfmt("`%s()`", f->c[ci].path));
}

/* ------------------------------------------------------------------ */
/* one file                                                            */
/* ------------------------------------------------------------------ */
typedef struct {
    int json, brief, min_level, dump;
    int files, unreadable, lines, count[3], njson;
} Opt;

static char *slurp(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return NULL;
    size_t cap = 1 << 16, n = 0;
    char *buf = xalloc(cap);
    for (;;) {
        const size_t r = fread(buf + n, 1, cap - n - 1, fp);
        n += r;
        if (!r)
            break;
        if (n + 1 >= cap) {
            if (cap > (64u << 20)) { /* not a source file */
                fclose(fp);
                free(buf);
                return NULL;
            }
            buf = xrealloc(buf, cap *= 2);
        }
    }
    fclose(fp);
    buf[n] = 0;
    if (strlen(buf) != n) { /* a NUL byte: not text */
        free(buf);
        return NULL;
    }
    return buf;
}

static void json_str(const char *s)
{
    putchar('"');
    for (; *s; s++) {
        const unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\')
            printf("\\%c", ch);
        else if (ch < 0x20)
            printf("\\u%04x", ch);
        else
            putchar(ch);
    }
    putchar('"');
}

static int by_pos(const void *a, const void *b)
{
    const Finding *x = a, *y = b;
    return x->line != y->line ? x->line - y->line : x->col != y->col ? x->col - y->col : x->rule - y->rule;
}

static void dump(const SF *f)
{
    static const char *const kn[] = {"simple", "for", "while", "def", "class", "with", "if", "elif", "else", "try", "except", "finally", "block", "decor", "import"};
    for (int i = 0; i < f->nst; i++) {
        const St *s = &f->st[i];
        printf("%4d L%-4d %-7s parent %-3d end %-3d func %-3d loop %-3d", i, s->line, kn[s->kind], s->parent, s->end, s->func, s->loop);
        for (int ci = s->c0; ci < s->c1; ci++)
            printf("  %s[%x>%x%s]", f->c[ci].path, f->c[ci].flags, f->c[ci].ret, f->c[ci].comp >= 0 ? " comp" : "");
        putchar('\n');
    }
}

/* for --dump: what each repetition was found to carry */
static void dump_units(const Ctx *cx)
{
    const SF *f = cx->f;
    const char **name = xalloc(sizeof *name * (size_t)(f->nvar + 1));
    for (int v = 0; v <= f->nvar; v++)
        name[v] = v < f->nid ? f->idn[v] : "?";
    for (int h = 0; h < f->loc.cap; h++)
        if (f->loc.key[h] && f->loc.val[h])
            name[f->loc.val[h] - 1] = f->idn[f->loc.key[h] & 0xffffffffu];
    for (int i = 0; i < cx->nunits; i++) {
        const Unit *u = cx->units[i];
        printf("unit %s at line %d: control %d, self_all %d, ext %d\n", u->kind == U_LOOP ? "loop" : u->kind == U_FUNC ? "function" : "comprehension",
               f->st[u->st].line, u->control, u->self_all, u->next);
        for (int v = 0; v < u->nv; v++) {
            const int t = taint_time(cx, u, v, 0), c = taint_time(cx, u, v, 1);
            if (t != T_NEVER)
                printf("    %s%s%s: holds results from %d%s%s\n", name[v], f->vfunc[v] >= 0 ? " (local of a function)" : "", u->local[v] ? " [fresh each time]" : "",
                       t == T_ALWAYS ? -9 : t, c == T_NEVER ? "" : c == T_ALWAYS ? ", carried always" : ", carried", u->tt[v] == T_NEVER ? " (through its group)" : "");
        }
        for (int st = 0; st < f->nst; st++)
            if (u->inB[st] && u->seq[st] >= 0)
                printf("    line %d: seq %d inner %d\n", f->st[st].line, u->seq[st], u->inner[st]);
    }
    free(name);
}

static void scan_file(const char *path, Opt *o)
{
    SF f;
    memset(&f, 0, sizeof f);
    f.path = path;
    f.src = slurp(path);
    if (!f.src) {
        fprintf(stderr, g_ja ? "fusec scan: '%s' を読めない（テキストファイルでないか、大きすぎる）\n" : "fusec scan: cannot read '%s' (missing, not text, or too large)\n", path);
        o->unreadable++;
        return;
    }
    lex(&f);
    build(&f);
    imports(&f);
    find_calls(&f);
    int *fn_of_st = NULL;
    functions(&f, &fn_of_st);
    KMap km;
    memset(&km, 0, sizeof km);
    for (int pass = 0; pass < 6; pass++) { /* what a call returns depends on what its receiver is, and the other way round */
        km.changed = 0;
        for (int ci = 0; ci < f.nc; ci++)
            classify(&f, &km, ci);
        assign_kinds(&f, &km);
        if (!km.changed)
            break;
    }
    for (int ci = 0; ci < f.nc; ci++)
        classify(&f, &km, ci);
    Findings out = {NULL, 0};
    Ctx cx;
    char **tmp = NULL;
    int ntmp = 0;
    memset(&cx, 0, sizeof cx);
    cx.f = &f, cx.km = &km, cx.fn_of_st = fn_of_st, cx.out = &out, cx.tmp = &tmp, cx.ntmp = &ntmp;
    if (!km.cap)
        kslot(&km, -1, 0, 1); /* so that the table can be walked */
    mark_repeated(&cx);
    self_attrs(&f);
    build_locals(&f);
    comp_vars(&f);
    mark_objects(&f);
    build_groups(&cx);
    if (o->dump)
        dump(&f);
    rules_rt(&cx);
    rule_r3(&cx);
    rules_m(&cx);
    if (o->dump)
        dump_units(&cx);
    if (out.n)
        qsort(out.v, (size_t)out.n, sizeof *out.v, by_pos);

    o->files++, o->lines += f.nlines;
    static const char *const lv[2][3] = {{"note", "check", "definite"}, {"参考", "要確認", "確定"}};
    for (int i = 0; i < out.n; i++) {
        const Finding *x = &out.v[i];
        if (x->level < o->min_level)
            continue;
        const Rule *r = &RULES[x->rule];
        o->count[x->level]++;
        if (o->json) {
            printf("%s\n  {\"file\": ", o->njson++ ? "," : "");
            json_str(path);
            printf(", \"line\": %d, \"column\": %d, \"rule\": \"%s\", \"level\": \"%s\", \"title\": ", x->line, x->col + 1, r->id, lv[0][x->level]);
            json_str(r->title[g_ja]);
            printf(", \"detail\": ");
            json_str(x->detail);
            printf("}");
        } else {
            printf("%s:%d: %s [%s] %s\n    %s\n", path, x->line, r->id, lv[g_ja][x->level], r->title[g_ja], x->detail);
            if (!o->brief)
                printf(g_ja ? "    理由: %s\n    対処: %s\n" : "    why: %s\n    do:  %s\n", r->why[g_ja], r->act[g_ja]);
        }
    }
    if (f.truncated)
        fprintf(stderr, g_ja ? "fusec scan: '%s' は大きすぎるため途中までしか読んでいない\n" : "fusec scan: '%s' is too large; only its beginning was analysed\n", path);

    for (int i = 0; i < out.n; i++)
        free(out.v[i].detail);
    free(out.v);
    for (int i = 0; i < ntmp; i++)
        free(tmp[i]);
    free(tmp);
    for (int i = 0; i < cx.nunits; i++) {
        Unit *u = cx.units[i];
        free(u->inB), free(u->local), free(u->maybe), free(u->mutated), free(u->assigned), free(u->looptgt), free(u->memo), free(u->fn_taint), free(u->fn_pure);
        free(u->comp_called), free(u->seq), free(u->inner), free(u->tt), free(u->gt), free(u->tc), free(u->gc), free(u->ext), free(u->extn), free(u->defs), free(u);
    }
    free(cx.units), free(cx.uf), free(fn_of_st), free(km.key), free(km.val);
    for (int i = 0; i < f.nc; i++) {
        if (f.c[i].canon != f.c[i].path)
            free((char *)f.c[i].canon);
        free(f.c[i].path), free(f.c[i].recv);
    }
    for (int i = 0; i < f.nfn; i++)
        free(f.fn[i].par);
    for (int i = 0; i < f.nalias; i++)
        free((char *)f.alias[i]);
    for (int i = 0; i < f.nid; i++)
        free(f.idn[i]);
    for (int i = 0; i < f.nstars; i++)
        free(f.stars[i]);
    free(f.c), free(f.fn), free(f.alias), free(f.idn), free(f.htab), free(f.stars), free(f.st), free(f.t), free(f.src), free(f.obj), free(f.isattr), free(f.attr_set), free(f.vfunc), free(f.loc.key), free(f.loc.val), free(f.cv.key), free(f.cv.val);
}

/* ------------------------------------------------------------------ */
/* command line                                                        */
/* ------------------------------------------------------------------ */
static int by_name(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/* A file, or every .py file below a directory (in name order; hidden directories, caches and
 * installed packages are left out; links are not followed). */
static void scan_path(const char *path, Opt *o, int depth)
{
    struct stat sb;
    if (lstat(path, &sb) != 0 || !S_ISDIR(sb.st_mode)) {
        scan_file(path, o);
        return;
    }
    DIR *d = opendir(path);
    if (!d || depth > 32) {
        fprintf(stderr, g_ja ? "fusec scan: ディレクトリ '%s' を読めない\n" : "fusec scan: cannot read directory '%s'\n", path);
        o->unreadable++;
        if (d)
            closedir(d);
        return;
    }
    char **names = NULL;
    int n = 0;
    for (struct dirent *e; (e = readdir(d)) != NULL;) {
        static const char *const skip[] = {"__pycache__", "node_modules", "site-packages", "venv", "env", "build", "dist", NULL};
        if (e->d_name[0] == '.' || one_of_names(e->d_name, skip))
            continue;
        char *full = xfmt("%s%s%s", path, path[strlen(path) - 1] == '/' ? "" : "/", e->d_name);
        const size_t len = strlen(full);
        if (lstat(full, &sb) == 0 && (S_ISDIR(sb.st_mode) || (S_ISREG(sb.st_mode) && len > 3 && !strcmp(full + len - 3, ".py"))))
            PUSH(names, n, full);
        else
            free(full);
    }
    closedir(d);
    if (n)
        qsort(names, (size_t)n, sizeof *names, by_name);
    for (int i = 0; i < n; i++) {
        scan_path(names[i], o, depth + 1);
        free(names[i]);
    }
    free(names);
}

static void scan_usage(FILE *fp)
{
    fputs("usage: fusec scan [options] file.py|directory ...\n"
          "\n"
          "Reads Python source that drives quantum circuits or a GPU from a host loop (Qiskit, CUDA-Q,\n"
          "Brian2, CuPy, PyTorch) and reports one family of problems: host round trips repeated by a\n"
          "loop (R), host/device transfers inside a loop (T) and timed regions that leave out part of\n"
          "what they will be read as (M). Nothing is imported, executed or sent anywhere. For a directory,\n"
          "every .py file below it is read (hidden directories, caches and installed packages are left out).\n"
          "\n"
          "options:\n"
          "  --lang en|ja           language of the report (default: from FUSEC_LANG or the locale)\n"
          "  --level note|check|definite   lowest level to report (default: note)\n"
          "  --brief                leave out the 'why' and 'do' lines\n"
          "  --json                 machine-readable report\n"
          "  --rules                print the rules and exit\n"
          "\n"
          "exit status: 0 nothing at level 'check' or above, 2 otherwise, 1 a file could not be read\n",
          fp);
}

int scan_main(int argc, char **argv)
{
    Opt o;
    memset(&o, 0, sizeof o);
    const char *lang = getenv("FUSEC_LANG");
    if (!lang || !*lang)
        lang = getenv("LC_ALL");
    if (!lang || !*lang)
        lang = getenv("LC_MESSAGES");
    if (!lang || !*lang)
        lang = getenv("LANG");
    g_ja = lang && starts(lang, "ja");
    int rules = 0, nfiles = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            scan_usage(stdout);
            return 0;
        } else if (!strcmp(a, "--json"))
            o.json = 1;
        else if (!strcmp(a, "--brief"))
            o.brief = 1;
        else if (!strcmp(a, "--rules"))
            rules = 1;
        else if (!strcmp(a, "--dump"))
            o.dump = 1;
        else if (!strcmp(a, "--lang") && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "en") && strcmp(v, "ja"))
                die("scan: unknown language '%s' (en, ja)", v);
            g_ja = !strcmp(v, "ja");
        } else if (!strcmp(a, "--level") && i + 1 < argc) {
            const char *v = argv[++i];
            o.min_level = !strcmp(v, "note") ? L_NOTE : !strcmp(v, "check") ? L_CHECK : !strcmp(v, "definite") ? L_DEFINITE : -1;
            if (o.min_level < 0)
                die("scan: unknown level '%s' (note, check, definite)", v);
        } else if (a[0] == '-' && a[1])
            die("scan: unknown option %s (try fusec scan --help)", a);
        else
            nfiles++;
    }
    if (rules) {
        for (int r = 0; r < NRULES; r++)
            printf("%-4s %s\n     %s %s\n     %s %s\n", RULES[r].id, RULES[r].title[g_ja], g_ja ? "理由:" : "why:", RULES[r].why[g_ja], g_ja ? "対処:" : "do: ",
                   RULES[r].act[g_ja]);
        return 0;
    }
    if (!nfiles) {
        scan_usage(stderr);
        return 1;
    }
    if (o.json)
        printf("[");
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if ((!strcmp(a, "--lang") || !strcmp(a, "--level")) && i + 1 < argc) {
            i++;
            continue;
        }
        if (a[0] == '-' && a[1])
            continue;
        scan_path(a, &o, 0);
    }
    if (o.json)
        printf("%s]\n", o.njson ? "\n" : "");
    else {
        printf(g_ja ? "scan: %d ファイル、%d 行：確定 %d、要確認 %d、参考 %d\n" : "scan: %d file(s), %d lines: %d definite, %d to check, %d note(s)\n", o.files, o.lines,
               o.count[L_DEFINITE], o.count[L_CHECK], o.count[L_NOTE]);
        if (o.files && !(o.count[0] + o.count[1] + o.count[2]))
            puts(g_ja ? "      検出なしは問題なしを意味しない。解析は静的で、1ファイルの中だけを見ている（docs/SCAN.md）"
                      : "      nothing found is not the same as nothing wrong: the analysis is static and sees one file at a time (docs/SCAN.md)");
    }
    return o.unreadable ? 1 : o.count[L_DEFINITE] + o.count[L_CHECK] ? 2 : 0;
}
