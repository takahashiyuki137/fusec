/* fz_msvc.h - lets the Microsoft C compiler build the library form of a fusec
 * model (the C of 'fusec emit --lib --math portable' plus runtime/ports_host.c)
 * without changing it. tests/windows/run_windows.ps1 passes it to cl with /FI.
 *
 * runtime/fz_rt.h, runtime/fz_math.h and runtime/fz_host.inc use some GCC and
 * Clang extensions with no fallback for other compilers:
 *   __attribute__((unused)), __attribute__((visibility("default"))),
 *   __builtin_inf, __builtin_nan, __builtin_fabs, __builtin_floor, __builtin_sqrt.
 * Here they are given standard C meanings. The attributes are dropped (the
 * fz_h_* functions are exported with a .def file instead). The others are exact
 * operations, so the results keep the same bits: infinity and the quiet NaN are
 * the C library constants, whose bit patterns (7ff0000000000000 and
 * 7ff8000000000000) are those of __builtin_inf() and __builtin_nan(""), the only
 * forms the runtime uses, and fabs, floor and sqrt are exactly rounded by
 * definition.
 *
 * The program form (runtime/fz_main.inc and the backends) needs far more than
 * this (Linux system interfaces, and C99 complex numbers in the simulator
 * backend) and is not covered.
 */
#ifndef FZ_MSVC_H
#define FZ_MSVC_H
#if defined(_MSC_VER) && !defined(__clang__)
#include <math.h>

#define __attribute__(x)
#define __builtin_inf() HUGE_VAL
#define __builtin_nan(s) ((double)NAN)
#define __builtin_fabs(x) fabs(x)
#define __builtin_floor(x) floor(x)
#define __builtin_sqrt(x) sqrt(x)

#endif
#endif
