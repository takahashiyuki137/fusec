/* fusec - command line driver. */
#define _POSIX_C_SOURCE 200809L /* readlink */
#include "model.h"

#if defined(__linux__)
#include <unistd.h>
#endif

#ifndef FUSEC_DEFAULT_HOME
#define FUSEC_DEFAULT_HOME "."
#endif

static void usage(FILE *f)
{
    fputs("fusec " FUSEC_VERSION " - layer-1 fusion compiler\n"
          "  stateful classical kernels (Brian2-style equations, vector statements) + parametric and dynamic\n"
          "  circuits (OpenQASM 3 subset) + a per-tick hybrid loop  ->  fusion IR  ->  one static C program\n"
          "\n"
          "usage: fusec <command> [options] model.fz\n"
          "\n"
          "commands:\n"
          "  check   analyse and schedule; print the report\n"
          "  ir      print the fusion IR (text listing, or --json for the machine-readable form)\n"
          "  emit    write the generated C (-o FILE, default: standard output)\n"
          "  build   emit and compile (-o FILE, default: ./<model name>)\n"
          "  probs   print the outcome probabilities of one circuit (--circuit NAME --inputs a,b,...)\n"
          "  export  write one circuit for another tool chain (--circuit NAME --format qasm3|cudaq)\n"
          "  scan    read existing Python (Qiskit, CUDA-Q, Brian2, CuPy, PyTorch) and report host round trips,\n"
          "          transfers and timing gaps in its loops; nothing is executed (fusec scan --help)\n"
          "\n"
          "options:\n"
          "  -o FILE               output file\n"
          "  --json                ir: write the IR as JSON\n"
          "  --lib                 emit/build: a library driven by a host (fz_h_* API) instead of a program\n"
          "  --target T            build: native (default) or wasm32 (implies --lib --math portable; needs clang and wasm-ld)\n"
          "  --backend NAME        build: sim (default), mps, null, shm, replay\n"
          "  --ports NAME          build: loopback (default), fanout\n"
          "  --math M              build: libm (default) or portable (bit-identical results on every target)\n"
          "  --cc CC               build: C compiler (default: $CC or cc)\n"
          "  --cflags \"FLAGS\"      build: extra compiler flags (default: -O2)\n"
          "  --circuit NAME        probs/export: which circuit (default: the first)\n"
          "  --inputs LIST         probs: comma-separated input values, in declaration order\n"
          "  --source              probs: use the unrolled source circuit instead of the optimised one\n"
          "  --format F            export: qasm3 (default) or cudaq\n"
          "  --no-opt              keep circuits exactly as written (no peephole optimisation)\n"
          "  --allow-over-budget   do not fail when the schedule exceeds the budget or a deadline\n"
          "  --home DIR            directory that contains runtime/ (default: $FUSEC_HOME, else next to this executable)\n"
          "  --version, --help\n"
          "\n"
          "exit status: 0 success, 1 error in the model, 2 budget or deadline violated\n",
          f);
}

static int has_runtime(const char *home)
{
    FILE *f = fopen(xfmt("%s/runtime/fz_rt.h", home), "r");
    if (f)
        fclose(f);
    return f != NULL;
}

/* Where runtime/ lives: $FUSEC_HOME, else next to the executable, else the
 * directory the compiler was built in. */
static const char *find_home(void)
{
    const char *env = getenv("FUSEC_HOME");
    if (env && *env)
        return env;
#if defined(__linux__)
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n > 0) {
        buf[n] = 0;
        char *slash = strrchr(buf, '/');
        if (slash) {
            *slash = 0;
            if (has_runtime(buf))
                return xstrdup(buf);
        }
    }
#endif
    return FUSEC_DEFAULT_HOME;
}

static void need_safe(const char *s, const char *what)
{
    if (strchr(s, '\''))
        die("%s must not contain a single quote: %s", what, s);
}

static int one_of(const char *v, const char *const *list)
{
    for (int i = 0; list[i]; i++)
        if (!strcmp(v, list[i]))
            return 1;
    return 0;
}

/* --math portable: every function used by the kernels must have a reproducible implementation */
static void check_block_portable(const IRBlock *b, int n)
{
    for (int i = 0; i < n; i++) {
        const char *bad = NULL;
        if (b[i].filter)
            bad = ex_first_nonportable(b[i].filter);
        if (!bad && b[i].econd)
            bad = ex_first_nonportable(b[i].econd);
        if (!bad && b[i].fexpr)
            bad = ex_first_nonportable(b[i].fexpr);
        for (int s = 0; !bad && s < b[i].nst; s++) {
            bad = ex_first_nonportable(b[i].st[s].rhs);
            if (!bad && b[i].st[s].guard)
                bad = ex_first_nonportable(b[i].st[s].guard);
        }
        if (bad)
            die("function '%s' has no bit-reproducible implementation, so this model cannot be built with --math portable "
                "(available: exp, expm1, log, log10, sqrt, sin, cos, tan, sinh, cosh, tanh, pow, sigmoid and the exact ones)",
                bad);
    }
}

static void check_portable(Model *m)
{
    const IR *ir = m->ir;
    check_block_portable(ir->init.b, ir->init.nb);
    for (int i = 0; i < ir->nsteps; i++)
        check_block_portable(ir->steps[i].b, ir->steps[i].nb);
    for (int i = 0; i < ir->ntasks; i++) {
        check_block_portable(ir->tasks[i].b, ir->tasks[i].nb);
        for (int r = 0; r < ir->tasks[i].nro; r++) {
            const char *bad = ex_first_nonportable(ir->tasks[i].ro[r].e);
            if (bad)
                die("function '%s' has no bit-reproducible implementation (--math portable)", bad);
        }
    }
}

int main(int argc, char **argv)
{
    if (argc >= 2 && !strcmp(argv[1], "scan"))
        return scan_main(argc - 1, argv + 1); /* a separate tool with its own arguments: see scan.c */
    const char *cmd = NULL, *in = NULL, *out = NULL, *backend = "sim", *ports = "loopback", *math = "libm", *target = "native";
    const char *cc = getenv("CC"), *cflags = "-O2", *format = "qasm3";
    const char *home = find_home();
    const char *pcirc = NULL, *pinputs = "";
    int no_opt = 0, allow_over = 0, use_source = 0, json = 0, lib = 0, cc_given = 0;
    if (!cc || !*cc)
        cc = "cc";
    else
        cc_given = 1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define ARG() (i + 1 < argc ? argv[++i] : (die("option %s needs a value", a), ""))
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            usage(stdout);
            return 0;
        } else if (!strcmp(a, "--version")) {
            puts("fusec " FUSEC_VERSION);
            return 0;
        } else if (!strcmp(a, "-o"))
            out = ARG();
        else if (!strcmp(a, "--backend"))
            backend = ARG();
        else if (!strcmp(a, "--ports"))
            ports = ARG();
        else if (!strcmp(a, "--math"))
            math = ARG();
        else if (!strcmp(a, "--target"))
            target = ARG();
        else if (!strcmp(a, "--format"))
            format = ARG();
        else if (!strcmp(a, "--cc"))
            cc = ARG(), cc_given = 1;
        else if (!strcmp(a, "--cflags"))
            cflags = ARG();
        else if (!strcmp(a, "--home"))
            home = ARG();
        else if (!strcmp(a, "--circuit"))
            pcirc = ARG();
        else if (!strcmp(a, "--inputs"))
            pinputs = ARG();
        else if (!strcmp(a, "--source"))
            use_source = 1;
        else if (!strcmp(a, "--json"))
            json = 1;
        else if (!strcmp(a, "--lib"))
            lib = 1;
        else if (!strcmp(a, "--no-opt"))
            no_opt = 1;
        else if (!strcmp(a, "--no-lower"))
            die("--no-lower no longer exists: fusec 0.2 does not lower circuits to a gate basis at all (use --no-opt to keep a "
                "circuit exactly as written)");
        else if (!strcmp(a, "--allow-over-budget"))
            allow_over = 1;
        else if (a[0] == '-' && a[1])
            die("unknown option %s (try --help)", a);
        else if (!cmd)
            cmd = a;
        else if (!in)
            in = a;
        else
            die("unexpected argument '%s'", a);
#undef ARG
    }
    if (!cmd || !in) {
        usage(stderr);
        return 1;
    }
    static const char *const cmds[] = {"check", "ir", "emit", "build", "probs", "export", NULL};
    static const char *const backends[] = {"sim", "mps", "null", "shm", "replay", NULL};
    static const char *const portlist[] = {"loopback", "fanout", NULL};
    static const char *const maths[] = {"libm", "portable", NULL};
    static const char *const targets[] = {"native", "wasm32", NULL};
    static const char *const formats[] = {"qasm3", "cudaq", NULL};
    if (!one_of(cmd, cmds))
        die("unknown command '%s' (check, ir, emit, build, probs, export)", cmd);
    if (!one_of(backend, backends))
        die("unknown backend '%s' (sim, mps, null, shm, replay)", backend);
    if (!one_of(ports, portlist))
        die("unknown port transport '%s' (loopback, fanout)", ports);
    if (!one_of(math, maths))
        die("unknown math mode '%s' (libm, portable)", math);
    if (!one_of(target, targets))
        die("unknown target '%s' (native, wasm32)", target);
    if (!one_of(format, formats))
        die("unknown export format '%s' (qasm3, cudaq)", format);
    const int wasm = !strcmp(target, "wasm32");
    if (wasm) {
        lib = 1;
        math = "portable";
    }

    Model *m = parse_model(in);
    m->no_opt = no_opt;
    analyze_model(m);
    schedule_model(m);
    if (m->has_loop)
        lower_model(m);

    int over = m->has_loop && (!m->sched.budget_ok || !m->sched.deadlines_ok);
    int rc = over && !allow_over ? 2 : 0;

    if (!strcmp(cmd, "probs") || !strcmp(cmd, "export")) {
        Circuit *c = NULL;
        for (int i = 0; i < m->ncircs; i++)
            if (!pcirc || !strcmp(m->circs[i]->name, pcirc)) {
                c = m->circs[i];
                break;
            }
        if (!c)
            die("no such circuit '%s'", pcirc ? pcirc : "(none defined)");
        if (!strcmp(cmd, "export")) {
            FILE *f = out ? fopen(out, "w") : stdout;
            if (!f)
                die("cannot write '%s'", out);
            if (!strcmp(format, "qasm3"))
                export_qasm3(f, m, c);
            else
                export_cudaq(f, m, c);
            if (out && fclose(f))
                die("error while writing '%s'", out);
            return 0;
        }
        if (c->nq > 24)
            die("circuit '%s' has %d qubits: too many for 'probs'", c->name, c->nq);
        double *vals = xalloc(sizeof(double) * (size_t)(c->nelems + 1));
        int n = 0;
        for (const char *p = pinputs; *p;) {
            char *end;
            double v = strtod(p, &end);
            if (end == p)
                die("--inputs: cannot parse '%s'", p);
            if (n < c->nelems)
                vals[n] = v;
            n++;
            p = *end == ',' ? end + 1 : end;
            if (*end && *end != ',')
                die("--inputs: unexpected '%c'", *end);
        }
        if (n != c->nelems)
            die("circuit '%s' takes %d input value(s) but %d were given", c->name, c->nelems, n);
        if (c->dynamic) {
            /* a dynamic circuit has no single final state: print the distribution over its classical bits */
            if (c->nc > 24)
                die("circuit '%s' has %d classical bits: too many for 'probs'", c->name, c->nc);
            size_t dim = (size_t)1 << c->nc;
            double *pr = xalloc(sizeof(double) * dim);
            circuit_outcomes(c, vals, use_source, pr);
            for (size_t i = 0; i < dim; i++)
                printf("%.17g\n", pr[i]);
            return 0;
        }
        size_t dim = (size_t)1 << c->nq;
        double *pr = xalloc(sizeof(double) * dim);
        circuit_probs(c, vals, use_source, pr);
        for (size_t i = 0; i < dim; i++)
            printf("%.17g\n", pr[i]);
        return 0;
    }
    if (!strcmp(cmd, "check")) {
        print_report(stdout, m);
        if (g_warnings)
            printf("%d warning%s\n", g_warnings, g_warnings == 1 ? "" : "s");
        return rc;
    }
    if (!strcmp(cmd, "ir")) {
        if (json)
            emit_json(stdout, m);
        else
            dump_ir(stdout, m);
        return rc;
    }
    if (rc) {
        print_schedule(stderr, m);
        fprintf(stderr, "fusec: error: the schedule violates the budget or a deadline (use --allow-over-budget to generate anyway)\n");
        return rc;
    }
    if (!m->has_loop)
        die("%s: nothing to generate: the model has no loop block", m->file);
    if (!strcmp(math, "portable"))
        check_portable(m);
    const int mode = lib ? EMIT_HOST : EMIT_PROGRAM;
    if (!strcmp(cmd, "emit")) {
        FILE *f = out ? fopen(out, "w") : stdout;
        if (!f)
            die("cannot write '%s'", out);
        emit_c(f, m, mode);
        if (out && fclose(f))
            die("error while writing '%s'", out);
        return 0;
    }
    /* build */
    char *exe = out ? xstrdup(out) : xfmt("./%s%s", m->name, wasm ? ".wasm" : lib ? ".so" : "");
    char *csrc = xfmt("%s.c", exe);
    if (wasm && !cc_given)
        cc = "clang";
    need_safe(exe, "output path");
    need_safe(home, "home directory");
    need_safe(cc, "compiler");
    need_safe(cflags, "compiler flags");
    FILE *f = fopen(csrc, "w");
    if (!f)
        die("cannot write '%s'", csrc);
    emit_c(f, m, mode);
    if (fclose(f))
        die("error while writing '%s'", csrc);
    char *rt = xfmt("%s/runtime", home);
    if (!has_runtime(home))
        die("cannot find the runtime at '%s' (set FUSEC_HOME or pass --home)", rt);
    const char *mdef = !strcmp(math, "portable") ? " -DFZ_MATH_PORTABLE" : "";
    char *cmdline;
    if (wasm)
        cmdline = xfmt("%s --target=wasm32 -std=c11 %s -DFZ_FREESTANDING -ffreestanding -nostdlib -ffp-contract=off -fno-builtin "
                       "-I'%s' '%s' '%s/ports_host.c' '%s/fz_freestanding.c' -Wl,--no-entry -Wl,--export-dynamic -o '%s'",
                       cc, cflags, rt, csrc, rt, rt, exe);
    else if (lib)
        cmdline = xfmt("%s -std=c11 %s%s -fPIC -shared -ffp-contract=off -fno-math-errno -I'%s' '%s' '%s/ports_host.c' -o '%s' -lm", cc, cflags,
                       mdef, rt, csrc, rt, exe);
    else
        cmdline = xfmt("%s -std=c11 %s%s -ffp-contract=off -fno-math-errno -I'%s' '%s' '%s/backend_%s.c' '%s/ports_%s.c' -o '%s' -lm", cc,
                       cflags, mdef, rt, csrc, rt, backend, rt, ports, exe);
    fprintf(stderr, "fusec: %s\n", cmdline);
    int st = system(cmdline);
    if (st != 0)
        die("the C compiler failed");
    return 0;
}
