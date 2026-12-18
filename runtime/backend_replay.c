/* backend_replay.c - plays back recorded shots instead of running circuits.
 *
 *     ./model --ticks 200 --record run.fzrec          (any backend)
 *     ./model_replay --ticks 200 --opt file=run.fzrec  (built with --backend replay)
 *
 * The second run reproduces the first bit for bit without a quantum side.
 * The same mechanism feeds measurement records taken elsewhere into the
 * compiled classical side: write them as B lines of an fzrec file
 * (tools/fzrec.py converts lists of bit strings).
 *
 * File format (text, see docs/USAGE.md):
 *     B <tick> <sample> <bits of shot 0> <bits of shot 1> ...
 *     S <tick> <sample> <slot values>          (optional, used by check-slots=1)
 * Bit strings are written c[nc-1] ... c[0]. All other lines are ignored.
 * Blocks are consumed per circuit in file order, which is collection order.
 *
 * Options: file=PATH (required; or environment variable FZ_REPLAY),
 *          check-slots=1  compare the slot values of every submit with the
 *                         recorded ones, bit for bit; mismatches are counted
 *                         and shown in the backend line of the report.
 * The file is read when the option is given, before the loop starts;
 * submit/collect make no system call and allocate nothing.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fz_abi.h"

const int fz_backend_abi_version = FZ_ABI_VERSION;

typedef struct {
    uint64_t *words; /* shots * W */
    double *slots;   /* nslots, or NULL */
    uint32_t shots;
} block_t;

typedef struct {
    block_t *b;
    size_t n, cap, next;
} queue_t;

static const fz_circuit_t *g_circ;
static int g_ncirc, g_check, g_loaded;
static queue_t *g_q;
static uint32_t g_shots[256];
static unsigned long long g_mismatch, g_underrun, g_shotdiff, g_served;
static int *g_sample_circ, g_nsample_circ;
static char g_path[512];

static block_t *push_block(int circ)
{
    queue_t *q = &g_q[circ];
    if (q->n == q->cap) {
        q->cap = q->cap ? q->cap * 2 : 256;
        q->b = realloc(q->b, q->cap * sizeof *q->b);
        if (!q->b)
            return NULL;
    }
    memset(&q->b[q->n], 0, sizeof *q->b);
    return &q->b[q->n++];
}

static int load(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "backend replay: cannot open '%s'\n", path);
        return -1;
    }
    size_t cap = 1 << 16;
    char *line = malloc(cap);
    double *pending_slots[256];
    memset(pending_slots, 0, sizeof pending_slots);
    long lineno = 0;
    while (line && fgets(line, (int)cap, f)) {
        size_t len = strlen(line);
        while (len + 1 == cap && line[len - 1] != '\n') { /* long line: grow */
            cap *= 2;
            line = realloc(line, cap);
            if (!line || !fgets(line + len, (int)(cap - len), f))
                break;
            len = strlen(line);
        }
        lineno++;
        if (!line)
            break;
        if (!strncmp(line, "sample ", 7)) { /* header: sample <id> circuit <c> ... */
            int id, c;
            if (sscanf(line, "sample %d circuit %d", &id, &c) == 2 && id >= 0 && id < 4096 && c >= 0 && c < g_ncirc) {
                if (id >= g_nsample_circ) {
                    g_sample_circ = realloc(g_sample_circ, sizeof(int) * (size_t)(id + 1));
                    for (int i = g_nsample_circ; i <= id; i++)
                        g_sample_circ[i] = -1;
                    g_nsample_circ = id + 1;
                }
                g_sample_circ[id] = c;
            }
            continue;
        }
        if ((line[0] != 'B' && line[0] != 'S') || line[1] != ' ')
            continue;
        char *p = line + 2, *end;
        (void)strtoll(p, &end, 10); /* tick: informational */
        p = end;
        long id = strtol(p, &end, 10);
        if (end == p) {
            fprintf(stderr, "backend replay: %s:%ld: malformed line\n", path, lineno);
            goto fail;
        }
        p = end;
        /* without a header, sample i is assumed to use circuit i (the common single-circuit case) */
        int circ = id >= 0 && id < g_nsample_circ && g_sample_circ[id] >= 0 ? g_sample_circ[id] : (int)id;
        if (circ < 0 || circ >= g_ncirc || circ >= 256) {
            fprintf(stderr, "backend replay: %s:%ld: sample %ld does not map to a circuit of this model\n", path, lineno, id);
            goto fail;
        }
        const fz_circuit_t *c = &g_circ[circ];
        const uint32_t W = (c->nc + 63) / 64;
        if (line[0] == 'S') {
            double *sl = calloc(c->nslots + 1, sizeof *sl);
            for (uint32_t k = 0; sl && k < c->nslots; k++) {
                sl[k] = strtod(p, &end);
                if (end == p) {
                    fprintf(stderr, "backend replay: %s:%ld: expected %u slot values\n", path, lineno, c->nslots);
                    goto fail;
                }
                p = end;
            }
            free(pending_slots[circ]);
            pending_slots[circ] = sl;
            continue;
        }
        block_t *b = push_block(circ);
        if (!b)
            goto fail;
        b->slots = pending_slots[circ];
        pending_slots[circ] = NULL;
        b->words = calloc((size_t)c->max_shots * W + 1, sizeof *b->words);
        if (!b->words)
            goto fail;
        for (;;) {
            while (*p == ' ' || *p == '\t')
                p++;
            if (*p == '\n' || *p == '\r' || !*p)
                break;
            size_t nb = strspn(p, "01");
            if (nb != c->nc || (p[nb] != ' ' && p[nb] != '\n' && p[nb] != '\r' && p[nb] != 0 && p[nb] != '\t')) {
                fprintf(stderr, "backend replay: %s:%ld: a shot of circuit '%s' must be %u characters of 0/1\n", path, lineno, c->name, c->nc);
                goto fail;
            }
            if (b->shots >= c->max_shots) {
                fprintf(stderr, "backend replay: %s:%ld: more than %u shots for circuit '%s'\n", path, lineno, c->max_shots, c->name);
                goto fail;
            }
            for (uint32_t bit = 0; bit < c->nc; bit++)
                if (p[c->nc - 1 - bit] == '1')
                    b->words[(size_t)b->shots * W + (bit >> 6)] |= 1ull << (bit & 63);
            b->shots++;
            p += nb;
        }
    }
    free(line);
    fclose(f);
    g_loaded = 1;
    snprintf(g_path, sizeof g_path, "%s", path);
    return 0;
fail:
    fclose(f);
    return -1;
}

int fz_backend_init(const fz_circuit_t *circ, int ncirc, uint64_t seed)
{
    (void)seed;
    if (ncirc > 256)
        return -1;
    g_circ = circ;
    g_ncirc = ncirc;
    g_q = calloc((size_t)(ncirc > 0 ? ncirc : 1), sizeof *g_q);
    if (!g_q)
        return -1;
    const char *env = getenv("FZ_REPLAY");
    if (env && *env)
        return load(env);
    return 0;
}

void fz_backend_reset(uint64_t seed)
{
    (void)seed;
    for (int i = 0; i < g_ncirc; i++)
        g_q[i].next = 0;
    g_mismatch = g_underrun = g_shotdiff = g_served = 0;
}

void fz_backend_submit(int circ, const double *slots, uint32_t shots)
{
    queue_t *q = &g_q[circ];
    g_shots[circ] = shots;
    if (g_check && q->next < q->n && q->b[q->next].slots)
        g_mismatch += memcmp(q->b[q->next].slots, slots, g_circ[circ].nslots * sizeof *slots) != 0;
}

void fz_backend_collect(int circ, uint64_t *words)
{
    queue_t *q = &g_q[circ];
    const fz_circuit_t *c = &g_circ[circ];
    const uint32_t W = (c->nc + 63) / 64, shots = g_shots[circ];
    if (q->next >= q->n) { /* the record is shorter than the run: zeros, and say so in the report */
        g_underrun++;
        for (size_t i = 0; i < (size_t)shots * W; i++)
            words[i] = 0;
        return;
    }
    const block_t *b = &q->b[q->next++];
    g_shotdiff += b->shots != shots;
    for (size_t i = 0; i < (size_t)shots * W; i++)
        words[i] = b->words[i];
    g_served++;
}

const char *fz_backend_name(void)
{
    static char name[200];
    if (!g_loaded)
        return "replay (no file given: use --opt file=PATH)";
    snprintf(name, sizeof name, "replay (%llu block(s) played", g_served);
    if (g_check)
        snprintf(name + strlen(name), sizeof name - strlen(name), "; slot mismatches %llu", g_mismatch);
    if (g_underrun || g_shotdiff)
        snprintf(name + strlen(name), sizeof name - strlen(name), "; RECORD TOO SHORT for %llu collect(s), shot count differs in %llu", g_underrun,
                 g_shotdiff);
    snprintf(name + strlen(name), sizeof name - strlen(name), ")");
    return name;
}

int fz_backend_option(const char *key, const char *value)
{
    if (!strcmp(key, "file"))
        return load(value);
    if (!strcmp(key, "check-slots")) {
        g_check = atoi(value) != 0;
        return 0;
    }
    return -1;
}
