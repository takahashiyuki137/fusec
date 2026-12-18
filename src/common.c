/* fusec - utilities and the lexer. */
#include "model.h"

int g_warnings = 0;

void *xalloc(size_t n)
{
    void *p = calloc(1, n ? n : 1);
    if (!p) {
        fprintf(stderr, "fusec: out of memory\n");
        exit(1);
    }
    return p;
}

void *xrealloc(void *p, size_t n)
{
    void *q = realloc(p, n ? n : 1);
    if (!q) {
        fprintf(stderr, "fusec: out of memory\n");
        exit(1);
    }
    return q;
}

char *xstrndup(const char *s, size_t n)
{
    char *d = xalloc(n + 1);
    memcpy(d, s, n);
    d[n] = 0;
    return d;
}

char *xstrdup(const char *s) { return xstrndup(s, strlen(s)); }

char *xfmt(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    char *s = xalloc((size_t)n + 1);
    va_start(ap, fmt);
    vsnprintf(s, (size_t)n + 1, fmt, ap);
    va_end(ap);
    return s;
}

void die(const char *fmt, ...)
{
    va_list ap;
    fprintf(stderr, "fusec: error: ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    exit(1);
}

void die_at(Loc loc, const char *fmt, ...)
{
    va_list ap;
    if (loc.file)
        fprintf(stderr, "%s:%d:%d: error: ", loc.file, loc.line, loc.col);
    else
        fprintf(stderr, "fusec: error: ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    exit(1);
}

void warn_at(Loc loc, const char *fmt, ...)
{
    va_list ap;
    if (loc.file)
        fprintf(stderr, "%s:%d:%d: warning: ", loc.file, loc.line, loc.col);
    else
        fprintf(stderr, "fusec: warning: ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    g_warnings++;
}

char *read_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        die("cannot open '%s'", path);
    size_t cap = 1 << 16, n = 0;
    char *buf = xalloc(cap);
    for (;;) {
        size_t r = fread(buf + n, 1, cap - n - 1, f);
        n += r;
        if (r == 0)
            break;
        if (n + 1 >= cap) {
            cap *= 2;
            buf = xrealloc(buf, cap);
        }
    }
    fclose(f);
    buf[n] = 0;
    if (strlen(buf) != n)
        die("'%s' contains a NUL byte", path);
    return buf;
}

/* ----------------------------------------------------------------- lexer */

static const char *const punct2[] = {"**", "->", "==", "!=", "<=", ">=", "+=", "-=", "*=", "/=", "&&", "||", NULL};

Toks lex_source(const char *file, const char *src)
{
    Toks ts = {0};
    int line = 1, col = 1;
    const char *p = src;

    while (*p) {
        unsigned char c = (unsigned char)*p;
        if (c == '\n') {
            Tok t = {T_NL, "\\n", 0, 0, {file, line, col}};
            PUSH(ts.v, ts.n, t);
            p++, line++, col = 1;
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\r') {
            p++, col++;
            continue;
        }
        if (c == '\\' && p[1] == '\n') {
            p += 2, line++, col = 1;
            continue;
        }
        if (c == '#' || (c == '/' && p[1] == '/')) {
            while (*p && *p != '\n')
                p++;
            continue;
        }
        if (c == '/' && p[1] == '*') {
            Loc loc = {file, line, col};
            p += 2, col += 2;
            while (*p && !(p[0] == '*' && p[1] == '/')) {
                if (*p == '\n')
                    line++, col = 1;
                else
                    col++;
                p++;
            }
            if (!*p)
                die_at(loc, "unterminated comment");
            p += 2, col += 2;
            continue;
        }
        Loc loc = {file, line, col};
        if (isdigit(c) || (c == '.' && isdigit((unsigned char)p[1]))) {
            const char *s = p;
            int is_int = 1;
            while (isdigit((unsigned char)*p))
                p++;
            if (*p == '.' && !(isalpha((unsigned char)p[1]) || p[1] == '_')) {
                is_int = 0;
                p++;
                while (isdigit((unsigned char)*p))
                    p++;
            }
            if ((*p == 'e' || *p == 'E') &&
                (isdigit((unsigned char)p[1]) || ((p[1] == '+' || p[1] == '-') && isdigit((unsigned char)p[2])))) {
                is_int = 0;
                p += 2;
                while (isdigit((unsigned char)*p))
                    p++;
            }
            if (isalpha((unsigned char)*p) || *p == '_')
                die_at(loc, "malformed number");
            char *txt = xstrndup(s, (size_t)(p - s));
            Tok t = {T_NUM, txt, strtod(txt, NULL), is_int, loc};
            PUSH(ts.v, ts.n, t);
            col += (int)(p - s);
            continue;
        }
        if (isalpha(c) || c == '_') {
            const char *s = p;
            while (isalnum((unsigned char)*p) || *p == '_')
                p++;
            Tok t = {T_ID, xstrndup(s, (size_t)(p - s)), 0, 0, loc};
            PUSH(ts.v, ts.n, t);
            col += (int)(p - s);
            continue;
        }
        if (c == '"') {
            const char *s = ++p;
            while (*p && *p != '"' && *p != '\n')
                p++;
            if (*p != '"')
                die_at(loc, "unterminated string");
            Tok t = {T_STR, xstrndup(s, (size_t)(p - s)), 0, 0, loc};
            PUSH(ts.v, ts.n, t);
            col += (int)(p - s) + 2;
            p++;
            continue;
        }
        if (c == '$' && isdigit((unsigned char)p[1])) {
            const char *s = ++p;
            while (isdigit((unsigned char)*p))
                p++;
            char *txt = xstrndup(s, (size_t)(p - s));
            Tok t = {T_PHYS, txt, strtod(txt, NULL), 1, loc};
            PUSH(ts.v, ts.n, t);
            col += (int)(p - s) + 1;
            continue;
        }
        int matched = 0;
        for (int i = 0; punct2[i]; i++) {
            if (p[0] == punct2[i][0] && p[1] == punct2[i][1]) {
                Tok t = {T_P, punct2[i], 0, 0, loc};
                PUSH(ts.v, ts.n, t);
                p += 2, col += 2;
                matched = 1;
                break;
            }
        }
        if (matched)
            continue;
        if (strchr("+-*/%^()[]{},;:.=<>!@", c)) {
            Tok t = {T_P, xstrndup(p, 1), 0, 0, loc};
            PUSH(ts.v, ts.n, t);
            p++, col++;
            continue;
        }
        if (c < 0x20 || c >= 0x7f)
            die_at(loc, "unexpected byte 0x%02x", c);
        die_at(loc, "unexpected character '%c'", c);
    }
    /* A few end markers, so that fixed look-ahead never leaves the array. */
    for (int i = 0; i < 4; i++) {
        Tok t = {T_EOF, "end of file", 0, 0, {file, line, col}};
        PUSH(ts.v, ts.n, t);
    }
    return ts;
}

/* --------------------------------------------------------- parser cursor */

Tok *ps_peek(PS *p)
{
    while (p->v[p->pos].k == T_NL && (!p->nl_sig || p->depth > 0))
        p->pos++;
    return &p->v[p->pos];
}

Tok *ps_next(PS *p)
{
    Tok *t = ps_peek(p);
    if (t->k != T_EOF)
        p->pos++;
    return t;
}

const char *tok_desc(const Tok *t)
{
    switch (t->k) {
    case T_EOF: return "end of file";
    case T_NL: return "end of line";
    case T_STR: return xfmt("\"%s\"", t->s);
    case T_PHYS: return xfmt("$%s", t->s);
    default: return xfmt("'%s'", t->s);
    }
}

int ps_is_p(PS *p, const char *s)
{
    Tok *t = ps_peek(p);
    return t->k == T_P && strcmp(t->s, s) == 0;
}

int ps_is_id(PS *p, const char *s)
{
    Tok *t = ps_peek(p);
    return t->k == T_ID && strcmp(t->s, s) == 0;
}

int ps_eat_p(PS *p, const char *s)
{
    if (ps_is_p(p, s)) {
        p->pos++;
        return 1;
    }
    return 0;
}

int ps_eat_id(PS *p, const char *s)
{
    if (ps_is_id(p, s)) {
        p->pos++;
        return 1;
    }
    return 0;
}

void ps_need_p(PS *p, const char *s)
{
    Tok *t = ps_peek(p);
    if (!ps_eat_p(p, s))
        die_at(t->loc, "expected '%s' but found %s", s, tok_desc(t));
}

void ps_need_id(PS *p, const char *s)
{
    Tok *t = ps_peek(p);
    if (!ps_eat_id(p, s))
        die_at(t->loc, "expected '%s' but found %s", s, tok_desc(t));
}

const char *ps_ident(PS *p, const char *what)
{
    Tok *t = ps_peek(p);
    if (t->k != T_ID)
        die_at(t->loc, "expected %s but found %s", what, tok_desc(t));
    p->pos++;
    return t->s;
}
