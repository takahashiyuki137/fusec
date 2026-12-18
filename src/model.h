/* fusec - Layer-1 fusion compiler: shared definitions.
 *
 * One header for the whole compiler. The compiler is a short-lived batch
 * program, so memory is allocated and never freed.
 *
 * Pipeline:
 *   parse.c   .fz source            -> Model (syntax trees)
 *   sema.c    Model                 -> Model (resolved expressions, sizes)
 *   circ.c    circuit bodies        -> frozen operation lists + parameter slots
 *   sched.c   loop statements       -> static schedule of one tick
 *   lower.c   Model + schedule      -> IR  (the fusion IR, "FZIR")
 *   emit.c    IR                    -> C
 *   irjson.c  IR                    -> JSON (read by tools/fzir_run.py)
 */
#ifndef FUSEC_MODEL_H
#define FUSEC_MODEL_H

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FUSEC_VERSION "0.3.2"
#define FZIR_VERSION 1

#if defined(__GNUC__)
#define NORETURN __attribute__((noreturn))
#define PRINTF_LIKE(a, b) __attribute__((format(printf, a, b)))
#else
#define NORETURN
#define PRINTF_LIKE(a, b)
#endif

/* ------------------------------------------------------------------ util */

typedef struct {
    const char *file;
    int line, col;
} Loc;

void *xalloc(size_t n);
void *xrealloc(void *p, size_t n);
char *xstrdup(const char *s);
char *xstrndup(const char *s, size_t n);
char *xfmt(const char *fmt, ...) PRINTF_LIKE(1, 2);
NORETURN void die(const char *fmt, ...) PRINTF_LIKE(1, 2);
NORETURN void die_at(Loc loc, const char *fmt, ...) PRINTF_LIKE(2, 3);
void warn_at(Loc loc, const char *fmt, ...) PRINTF_LIKE(2, 3);
char *read_file(const char *path);
int scan_main(int argc, char **argv); /* scan.c: 'fusec scan' */
extern int g_warnings;

/* Append with capacity doubling; capacity is implied by n (power of two). */
#define PUSH(arr, n, val)                                                      \
    do {                                                                       \
        if (((n) & ((n)-1)) == 0)                                              \
            (arr) = xrealloc((arr), sizeof *(arr) * ((n) ? (size_t)(n)*2 : 1)); \
        (arr)[(n)++] = (val);                                                  \
    } while (0)

/* ----------------------------------------------------------------- lexer */

typedef enum { T_EOF, T_NL, T_ID, T_NUM, T_STR, T_PHYS, T_P } TokKind;

typedef struct {
    TokKind k;
    const char *s; /* identifier, string body or punctuation text */
    double num;
    int is_int;
    Loc loc;
} Tok;

typedef struct {
    Tok *v;
    int n;
} Toks;

Toks lex_source(const char *file, const char *src);

/* Parser cursor. nl_sig: newlines are significant (equation blocks).
 * depth: bracket depth inside an expression; newlines are skipped there. */
typedef struct {
    Tok *v;
    int n, pos;
    int nl_sig;
    int depth;
} PS;

Tok *ps_peek(PS *p);
Tok *ps_next(PS *p);
int ps_is_p(PS *p, const char *s);
int ps_is_id(PS *p, const char *s);
int ps_eat_p(PS *p, const char *s);
int ps_eat_id(PS *p, const char *s);
void ps_need_p(PS *p, const char *s);
void ps_need_id(PS *p, const char *s);
const char *ps_ident(PS *p, const char *what);
const char *tok_desc(const Tok *t);

/* ----------------------------------------------------------- expressions */

/* EX_VAR and EX_INDEX exist only before name resolution. After resolution
 * every leaf is a number, a buffer element (EX_LOAD), a scalar symbol
 * (EX_SYM) or a random draw (EX_RAND). */
typedef enum { EX_NUM, EX_VAR, EX_UN, EX_BIN, EX_CALL, EX_INDEX, EX_LOAD, EX_SYM, EX_RAND } ExKind;

typedef enum {
    OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MOD, OP_POW,
    OP_LT, OP_LE, OP_GT, OP_GE, OP_EQ, OP_NE,
    OP_AND, OP_OR, OP_NEG, OP_NOT
} Op;

/* How a buffer element is addressed. Every index is proven in range at
 * compile time: a loop variable over the buffer's length, a constant, an
 * entry of a constant table, or (compiler-generated only) a clamped
 * integer-valued expression. */
typedef enum { IX_VAR, IX_CONST, IX_TAB, IX_EXPR } IxKind;

typedef enum {
    SYM_T,      /* model time of the tick, k * dt */
    SYM_K,      /* tick number */
    SYM_IDX,    /* an index variable, as a number */
    SYM_LOCAL,  /* a local scalar defined earlier in the same block */
    SYM_STRESS  /* 1 in --stress runs, else 0 */
} SymKind;

typedef struct Expr Expr;
struct Expr {
    ExKind k;
    Op op;
    double num;
    /* EX_VAR: source name; EX_CALL: function; EX_LOAD: buffer name;
     * EX_SYM: index variable (SYM_IDX) or local name (SYM_LOCAL) */
    const char *name;
    Expr *a, *b; /* operands; EX_INDEX: a = base variable, b = index */
    Expr **args;
    int nargs;
    Loc loc;
    /* EX_LOAD */
    IxKind ixk;
    const char *ixvar; /* IX_VAR, IX_TAB: index variable; EX_RAND: element variable */
    int ixc;           /* IX_CONST */
    const char *ixtab; /* IX_TAB: constant int32 table */
    Expr *ixe;         /* IX_EXPR */
    int isint;         /* integer-typed buffer: the value is converted to a number on read */
    /* EX_SYM */
    SymKind sym;
    /* EX_RAND: counter-based draw, a pure function of (seed, tag, [tick], element) */
    int rtag, rnormal, rtick;
    /* loop context */
    int len;    /* vector length of this subexpression */
    int reduce; /* 1 sum, 2 mean, 3 max, 4 min */
    void *vec;  /* the Vec this load refers to */
    /* assignment target only: condition under which the write happens */
    Expr *guard;
};

Expr *ex_num(double v);
Expr *ex_var(const char *name, Loc loc);
Expr *ex_load(const char *buf, const char *var);
Expr *ex_load_c(const char *buf, int c);
Expr *ex_load_tab(const char *buf, const char *tab, const char *var);
Expr *ex_load_e(const char *buf, Expr *idx);
Expr *ex_sym(SymKind sym, const char *name);
Expr *ex_rand(int tag, const char *var, int normal, int tick);
Expr *ex_un(Op op, Expr *a, Loc loc);
Expr *ex_bin(Op op, Expr *a, Expr *b, Loc loc);
Expr *ex_call(const char *name, Expr **args, int n, Loc loc);
Expr *ex_call1(const char *name, Expr *a);
Expr *ex_call2(const char *name, Expr *a, Expr *b);
Expr *ex_call3(const char *name, Expr *a, Expr *b, Expr *c);
Expr *ex_clone(const Expr *e);
Expr *parse_expr(PS *p);
Expr *parse_postfix(PS *p);

int ex_is_fn(const char *name, int nargs);
int ex_fn_arity_ok(const char *name, int nargs, Loc loc);
const char *ex_fn_canon(const char *name);
int ex_fn_portable(const char *name); /* available with --math portable */
int builtin_const(const char *name, double *v);
double ex_apply_fn(const char *name, const double *a, int n);
double ex_apply_bin(Op op, double a, double b);
const char *ex_op_text(Op op);

/* Evaluate with a variable callback. Returns 1 on success, 0 if a variable
 * could not be evaluated. EX_INDEX nodes are passed to the callback too. */
typedef int (*VarFn)(void *ctx, const Expr *v, double *out);
int ex_eval_with(const Expr *e, VarFn fn, void *ctx, double *out);
int ex_eval(const Expr *e, double *out); /* constants only */

Expr *ex_simplify(Expr *e);
int ex_same_var(const Expr *a, const Expr *b);
int ex_depends(const Expr *e, const Expr *var);
int ex_uses_rand(const Expr *e);
Expr *ex_subst(const Expr *e, const Expr *var, const Expr *repl);
Expr *ex_diff(const Expr *e, const Expr *var); /* NULL if unsupported */
int ex_opcount(const Expr *e);
char *ex_str(const Expr *e);
void ex_emit(FILE *f, const Expr *e);
void ex_emit_lvalue(FILE *f, const Expr *e);
void emit_double(FILE *f, double v);
const char *ex_first_nonportable(const Expr *e);

/* Resolve names: lookup returns a resolved replacement, or NULL when the
 * name is unknown to that scope (then constants are tried). */
typedef Expr *(*LookupFn)(void *ctx, const Expr *v);
Expr *ex_resolve(const Expr *e, LookupFn fn, void *ctx);

/* ---------------------------------------------------------------- model */

typedef struct {
    const char *name;
    double val;
    Loc loc;
} ConstDef;

typedef enum { EQ_DIFF, EQ_SUB, EQ_PARAM } EqKind;

typedef struct {
    EqKind kind;
    const char *name;
    Expr *rhs;
    int unless_ref, event_driven;
    Loc loc;
} Eq;

typedef struct {
    Expr *lhs;
    int cop; /* -1 for '=', else the Op of a compound assignment */
    Expr *rhs;
    Loc loc;
} Assign;

typedef struct {
    Assign *v;
    int n;
} Assigns;

typedef struct {
    const char *name;
    const char *cname;
    int is_diff;
} NVar;

typedef struct NGroup NGroup;
struct NGroup {
    const char *name;
    Loc loc;
    Expr *n_expr;
    int n;
    Eq *eqs;
    int neqs;
    Expr *threshold;
    Assigns reset, init;
    Expr *refractory;
    const char *method;
    Loc method_loc;
    /* after analysis */
    NVar *vars;
    int nvars;
    Expr **upd;              /* per var: new-value expression, NULL for parameters */
    int *upd_unless;         /* per var: hold while refractory */
    const char **upd_method; /* per var: integrator actually used */
    Expr *thr;
    Assigns reset_r, init_r;
    int has_ref;
    long ref_steps;
    int hist; /* > 0: spike flags of the last `hist` ticks are kept (synaptic delays) */
    int ops_update, ops_thr, ops_reset;
    int depth; /* recursion guard for subexpression inlining */
    int in_diff; /* resolving the right-hand side of a differential equation */
};

typedef struct {
    const char *name;
    const char *cname;
    int event_driven;
    Expr *ea, *eb; /* dx/dt = ea + eb * x */
    Expr *upd;     /* value after the elapsed time fz_el since lastupdate */
    int tab_n;     /* > 0: decay factors exp(b * n * dt) are tabulated for n < tab_n */
    double tab_b;
    const char *tab_name;
} SVar;

enum { CONN_NONE, CONN_ONE_TO_ONE, CONN_ALL, CONN_ALL_NOSELF, CONN_PAIRS, CONN_RANDOM };

typedef struct SGroup SGroup;
struct SGroup {
    const char *name;
    Loc loc;
    const char *pre_name, *post_name;
    NGroup *pre, *post;
    Eq *eqs;
    int neqs;
    Assigns on_pre, on_post, init;
    int conn;
    Loc conn_loc;
    Expr *conn_p, *conn_seed;
    Expr **pair_e; /* 2 * npairs expressions */
    int npairs;
    Expr *delay_e[2]; /* [0] pre pathway, [1] post pathway; NULL: no delay */
    /* after analysis */
    int nsyn;
    int *spre, *spost;   /* per synapse, sorted by pre index */
    int *pre_start;      /* pre.n + 1 */
    int *post_start;     /* post.n + 1 */
    int *post_list;      /* synapse indices grouped by post index */
    SVar *vars;
    int nvars;
    int has_ed;
    int delay[2]; /* in ticks */
    Assigns on_pre_r, on_post_r, init_r;
    int ops_pre, ops_post;
    int depth;
};

/* --- circuits --- */

typedef struct {
    double c;
    int nt;
    int *elem; /* flattened input element index */
    double *a;
} Affine;

/* Operation kinds. Values must match the FZQ_* codes in runtime/fz_abi.h. */
enum {
    QG_ID, QG_X, QG_Y, QG_Z, QG_H, QG_S, QG_SDG, QG_T, QG_TDG,
    QG_SX, QG_SXDG, QG_RX, QG_RY, QG_RZ, QG_P, QG_CX, QG_MEASURE, QG_RESET, QG__N
};

typedef struct {
    int kind;
    int q0, q1;
    Affine ang;
    Loc loc;
    int dead;
    int slot; /* -1: constant angle */
    int cbit; /* >= 0: executed only if classical bit cbit == cval (within the shot) */
    int cval;
    int mbit; /* QG_MEASURE: classical bit written */
} QOp;

typedef struct {
    const char *name;
    int len, base, is_array;
} QInput;

typedef struct {
    const char *name;
    int len, base;
} QReg;

typedef struct {
    const char *reg;
    Expr *idx; /* NULL: whole register */
    Loc loc;
} QArg;

enum { CS_QDECL, CS_CDECL, CS_INPUT, CS_CONST, CS_GATE, CS_MEASURE, CS_FOR, CS_GATEDEF, CS_RESET, CS_IF };

typedef struct CStmt CStmt;
struct CStmt {
    int k;
    Loc loc;
    const char *name; /* register/input/const name or gate name or loop var */
    Expr *e;          /* declared length / const value */
    int is_array;
    Expr **angles;
    int nangles;
    QArg *qargs;
    int nqargs;
    QArg mq, mc;      /* measure: qubit operand, classical operand; if: mc is the condition bit */
    int cval;         /* if: required value of the condition bit */
    Expr *lo, *step, *hi;
    CStmt **body;
    int nbody;
    CStmt **ebody;    /* if: else branch */
    int nebody;
    const char **pnames, **qnames; /* gate definition: parameter and qubit names */
    int npnames, nqnames;
};

typedef struct Circuit Circuit;
struct Circuit {
    const char *name;
    Loc loc;
    const char *site;
    CStmt **body;
    int nbody;
    int id;
    /* after analysis */
    int nq, nc;
    QReg *qregs, *cregs;
    int nqregs, ncregs;
    QInput *inputs;
    int ninputs, nelems;
    ConstDef *lconsts;
    int nlconsts;
    CStmt **gdefs; /* user gate definitions */
    int ngdefs;
    QOp *src; /* unrolled: single-qubit gates, CX, and (dynamic circuits) measure/reset */
    int nsrc;
    QOp *ops; /* final list handed to the backend */
    int nops;
    int *meas; /* static circuits: classical bit -> qubit, -1 if never measured */
    Affine *slots;
    int nslots;
    int dynamic; /* has mid-circuit measurement, reset or classically conditioned operations */
    int depth, n_1q, n_2q, n_meas, n_reset, n_cond;
    int max_shots;
    int verified; /* 0 skipped, 1 state check passed, 2 outcome-distribution check passed */
};

/* --- loop-level vectors --- */

typedef enum { VK_GROUP, VK_SPIKE, VK_SYN, VK_STATE, VK_LET, VK_PORT_IN, VK_PORT_OUT } VecKind;

typedef struct Vec {
    const char *qname; /* name as written in the loop: G1.v, th, m */
    const char *cname;
    int len;
    VecKind kind;
    int isint;
    Expr *init;   /* VK_STATE: initial value (may use i) */
    Expr *init_r;
    Loc loc;
    void *owner;
    int id;
} Vec;

typedef struct {
    const char *name;
    Loc loc;
    int dir; /* 0 in, 1 out */
    Expr *len_e;
    int len;
    int is_bit;
    const char *site;
    Vec *vec;
    int id;
} Port;

typedef enum { LS_ASSIGN, LS_LET, LS_SAMPLE, LS_STEP, LS_RECV, LS_SEND } LSKind;

typedef struct LStmt LStmt;
struct LStmt {
    LSKind k;
    Loc loc;
    Assign as;        /* LS_ASSIGN */
    const char *name; /* LS_LET / LS_SAMPLE result name */
    Expr *rhs;        /* LS_LET */
    const char *circ_name;
    Circuit *circ;
    Expr **args;
    int nargs;
    Expr *shots_e;
    int shots;
    /* readouts: each is a per-element expression over the shot bits b[...],
     * averaged over the shots; several readouts share one set of shots */
    int nro;
    const char **ro_name;
    Expr **ro_e, **ro_len_e, **ro_r;
    int *ro_len;
    Vec **ro_dst;
    const char **step_names;
    int nstep_names;
    NGroup **sg;
    int nsg;
    SGroup **ss;
    int nss;
    int step_id;
    const char *port_name;
    Port *port;
    /* after analysis */
    Vec *dst;
    int dst_elem; /* -1: whole vector, else a single element */
    Expr *rhs_r;
    int cop;
    int needs_tmp;
    Expr **slot_src; /* per flattened circuit input element */
    Vec **reads, **writes;
    int nreads, nwrites;
    int ops, ops2; /* abstract operation counts (sample: submit, collect) */
    int sample_id;
    int idx; /* position in source order */
};

/* --- latency model and schedule --- */

typedef struct {
    const char *from, *to;
    double v;
    Loc loc;
} Link;

typedef struct {
    const char *circ;
    Expr *e;
    Loc loc;
} SampleCost;

typedef struct {
    const char *port;
    double v;
    Loc loc;
} Deadline;

typedef struct {
    const char **sites;
    int nsites;
    const char *home;
    Link *links;
    int nlinks;
    SampleCost *scost;
    int nscost;
    double op_cost;
    int op_cost_set;
    double margin;
    double budget;
    int has_budget;
    Loc budget_loc;
    Deadline *deadlines;
    int ndeadlines;
    int present;
} Latency;

typedef enum { TK_HOST, TK_SUBMIT, TK_COLLECT, TK_RECV, TK_SEND } TaskKind;

typedef struct {
    TaskKind k;
    LStmt *st;
    double dur, release, start, end;
    double link_out, remote_start, remote_end, link_back; /* TK_SUBMIT */
    double arrival;                                       /* TK_SEND */
    int *preds;
    int npreds;
    int done;
    char *label;
} Task;

typedef struct {
    Task *tasks;
    int ntasks;
    int *order;
    double makespan, host_busy, host_wait;
    int budget_ok, deadlines_ok;
} Schedule;

typedef struct {
    int *v;
    int n;
} IdxTab;

/* ------------------------------------------------------------ fusion IR
 *
 * The IR has two halves that meet at the tick:
 *   - stateful classical kernels: statically sized typed buffers plus blocks
 *     of straight-line statements under four loop shapes (map, events, fold,
 *     and the per-shot readout of a collect);
 *   - frozen circuits: operation lists (gates, measurement, reset, classical
 *     conditions inside a shot) whose only per-tick variables are parameter
 *     slots.
 * A tick is an ordered task list. SUBMIT binds classical values to the slots
 * of a circuit; COLLECT turns shot bits back into classical values.
 * Nothing in the IR names neurons or synapses: those are front-end sugar. */

typedef enum { BT_F64, BT_I64, BT_U8, BT_U64, BT_I32 } BufType;
typedef enum { BR_STATE, BR_TABLE, BR_SCRATCH } BufRole;

typedef struct {
    const char *name;
    const char *qname; /* source-level name, or NULL */
    BufType ty;
    BufRole role;
    int len;
    const int *idata; /* BR_TABLE of BT_I32: contents */
    int checksum;     /* included in the state checksum */
    const char *note;
} IRBuf;

typedef enum { ST_LOCAL, ST_STORE } IRStKind;

typedef struct {
    IRStKind k;
    const char *local; /* ST_LOCAL: name */
    Expr *dst;         /* ST_STORE: an EX_LOAD naming the element written */
    BufType ty;        /* ST_STORE: type of the destination buffer */
    int cop;           /* ST_STORE: -1, or the Op of a compound assignment */
    Expr *guard;       /* ST_STORE: write only if guard != 0 */
    Expr *rhs;
    const char *note;
} IRStmt;

typedef enum {
    BK_MAP,    /* for var in [0, n): [skip unless filter]; statements */
    BK_EVENTS, /* for e in [0, n): if econd(e): for each synapse of e, in table order: statements */
    BK_FOLD    /* acc = fold over var in [0, n) of fexpr; acc is a local visible to later blocks of the task */
} IRBlockKind;

typedef struct {
    IRBlockKind k;
    const char *note;
    const char *var;
    int n;
    Expr *filter;
    const char *xvar[2], *xtab[2]; /* BK_MAP: extra index variables, xvar = xtab[var] */
    /* BK_EVENTS */
    Expr *econd;        /* in terms of var */
    const char *start;  /* int32[n + 1]: range of positions of element var */
    const char *list;   /* NULL: the position is the synapse index s; else s = list[position] */
    const char *otab;   /* other end: ovar = otab[s] */
    const char *ovar;
    /* BK_FOLD */
    const char *acc;
    int fold; /* 1 sum, 2 mean, 3 max, 4 min */
    Expr *fexpr;
    IRStmt *st;
    int nst;
} IRBlock;

typedef struct {
    const char *name;
    IRBlock *b;
    int nb;
} IRFunc;

typedef struct {
    const char *dst;
    int len;
    Expr *e; /* loads of "fz_b" are the classical bits of the current shot */
} IRReadout;

typedef enum { TA_BLOCKS, TA_STEP, TA_SUBMIT, TA_COLLECT, TA_RECV, TA_SEND } IRTaskKind;

typedef struct {
    IRTaskKind k;
    const char *label;
    Loc loc;
    double start, end; /* modelled times within the tick */
    IRBlock *b;        /* TA_BLOCKS; TA_SUBMIT: computes the slot buffer */
    int nb;
    int step_id;       /* TA_STEP */
    int circ, sample_id, shots;
    const char *slots; /* TA_SUBMIT: slot buffer */
    int nslots;
    const char *words; /* TA_COLLECT: shot words buffer */
    int W, nc;
    IRReadout *ro;
    int nro;
    int port, plen, is_bit;
    const char *pbuf, *pwords;
} IRTask;

typedef struct {
    IRBuf *bufs;
    int nbufs;
    IRFunc init;
    IRFunc *steps;
    int nsteps;
    IRTask *tasks;
    int ntasks;
    const char **rec_name; /* recorded buffers */
    const char **rec_qname;
    int *rec_len;
    int nrec;
    const char **cks; /* buffers folded into the state checksum, in order */
    int ncks;
    int uses_tick_rand;
} IR;

typedef struct Model {
    const char *name;
    const char *file;
    ConstDef *consts;
    int nconsts;
    double dt;
    int has_dt;
    NGroup **groups;
    int ngroups;
    SGroup **syns;
    int nsyns;
    Circuit **circs;
    int ncircs;
    Vec **vecs;
    int nvecs;
    Port **ports;
    int nports;
    LStmt **loop;
    int nloop, has_loop, nsteps, nsamples;
    Loc loop_loc;
    Expr **record_e;
    Vec **records;
    int nrecords;
    Latency lat;
    Schedule sched;
    IdxTab *idxtabs;
    int nidxtabs;
    int no_opt; /* command line: keep the unrolled circuits as written */
    IR *ir;
} Model;

/* parse.c */
Model *parse_model(const char *path);

/* sema.c */
extern int g_uses_tick_rand;
void analyze_model(Model *m);
int model_const(Model *m, const char *name, double *v);
double const_eval(Model *m, Expr *e, const char *what);
long const_int(Model *m, Expr *e, const char *what);
Vec *find_vec(Model *m, const char *qname);
void check_name(const char *name, Loc loc, const char *what);

/* circ.c */
void circuit_build(Model *m, Circuit *c);
void circuit_probs(const Circuit *c, const double *in, int use_source, double *out);
void circuit_outcomes(const Circuit *c, const double *in, int use_source, double *out);
char *affine_str(const Circuit *c, const Affine *a);
char *affine_qasm(const Circuit *c, const Affine *a);
const char *qg_name(int kind);
int qg_is_rot(int kind);

/* sched.c */
void schedule_model(Model *m);
void print_schedule(FILE *f, Model *m);

/* lower.c */
void lower_model(Model *m);
IRBuf *ir_find_buf(IR *ir, const char *name);

/* dump.c */
void dump_ir(FILE *f, Model *m);
void print_report(FILE *f, Model *m);

/* emit.c */
enum { EMIT_PROGRAM, EMIT_HOST };
void emit_c(FILE *f, Model *m, int mode);

/* irjson.c */
void emit_json(FILE *f, Model *m);

/* export.c */
void export_qasm3(FILE *f, Model *m, Circuit *c);
void export_cudaq(FILE *f, Model *m, Circuit *c);

#endif
