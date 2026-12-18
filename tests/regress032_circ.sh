# 0.3.2 regressions, circ lane (sourced by run_tests.sh: ROOT, FUSEC, OUT, ok, bad)
r32c_cc=${CC:-cc}
cat >"$OUT/r32c_seq.c" <<"EOF"
#include <fcntl.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "fz_fanout.h"
/* odd: leave every sequence counter odd (a writer killed mid-write); check: print how many are odd */
int main(int argc, char **argv)
{
    struct stat st;
    const int fd = argc == 3 ? open(argv[1], O_RDWR) : -1;
    if (fd < 0 || fstat(fd, &st) != 0)
        return 2;
    void *m = mmap(NULL, (size_t)st.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED)
        return 2;
    const fzf_header_t *h = m;
    int odd = 0;
    for (uint32_t i = 0; i < h->nport; i++) {
        fzf_block_t *b = (fzf_block_t *)((char *)m + h->port[i].offset);
        const uint64_t s = atomic_load(&b->seq);
        if (!strcmp(argv[2], "odd"))
            atomic_store(&b->seq, s | 1);
        else if (s & 1)
            odd++;
    }
    printf("%d\n", odd);
    return 0;
}
EOF
r32c_shm=$OUT/r32c_ports
rm -f "$r32c_shm"
if "$FUSEC" build "$ROOT/tests/fan.fz" -o "$OUT/r32c_fan" --cc "$r32c_cc" --ports fanout >"$OUT/r32c_fan.build" 2>&1 &&
    $r32c_cc -std=c11 -O2 -I"$ROOT/runtime" "$OUT/r32c_seq.c" -o "$OUT/r32c_seq" 2>"$OUT/r32c_seq.build" &&
    "$OUT/r32c_fan" --ticks 100 --opt path="$r32c_shm" >"$OUT/r32c_fan1.run" 2>&1 &&
    "$OUT/r32c_seq" "$r32c_shm" odd >/dev/null &&
    "$OUT/r32c_fan" --ticks 100 --opt path="$r32c_shm" >"$OUT/r32c_fan2.run" 2>&1; then
    r32c_odd=$("$OUT/r32c_seq" "$r32c_shm" check)
    [ "$r32c_odd" = 0 ] && ok "fanout: a port file left with odd sequence counters (killed writer) is evened when the writer reopens it" ||
        bad "fanout: $r32c_odd sequence counter(s) still odd after the writer reopened the file (readers would accept torn copies)"
else
    bad "fanout counter reset: could not build or run (see $OUT/r32c_fan.build, $OUT/r32c_seq.build)"
fi
rm -f "$r32c_shm"
# an if whose body or else writes its own condition bit is rejected (OpenQASM 3 evaluates the condition once)
sed "s|if (c\[0\]) { z q\[2\]; }|if (c[0]) { measure q[2] -> c[0]; }|" "$ROOT/tests/dyn.fz" >"$OUT/r32c_self.fz"
"$FUSEC" check "$OUT/r32c_self.fz" >"$OUT/r32c_self.out" 2>&1
r32c_rc=$?
[ $r32c_rc -ne 0 ] && grep -q "classical bit 0, the condition of the enclosing if" "$OUT/r32c_self.out" &&
    ok "if: measuring into the condition bit inside the body is rejected, naming the bit" ||
    bad "if: measuring into the condition bit inside the body was accepted or the message does not name the bit (rc $r32c_rc)"
sed "s|if (c\[2\]) x q\[0\]; else id q\[0\];|if (c[2]) x q[0]; else measure q[1] -> c[2];|" "$ROOT/tests/dyn.fz" >"$OUT/r32c_selfe.fz"
"$FUSEC" check "$OUT/r32c_selfe.fz" >"$OUT/r32c_selfe.out" 2>&1
r32c_rc=$?
[ $r32c_rc -ne 0 ] && grep -q "classical bit 2, the condition of the enclosing if" "$OUT/r32c_selfe.out" &&
    ok "if: measuring into the condition bit inside the else is rejected, naming the bit" ||
    bad "if: measuring into the condition bit inside the else was accepted or the message does not name the bit (rc $r32c_rc)"
