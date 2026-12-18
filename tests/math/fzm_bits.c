/* fzm_bits.c - the portable math functions (runtime/fz_math.h) at scale.
 *
 * What it checks: that exp, expm1, log, log10, sin, cos, tan, sinh, cosh, tanh
 * and pow of runtime/fz_math.h give the same bit pattern for the same input on
 * every compiler, optimisation level, CPU architecture and C library.
 *
 * How: every function has a fixed input sequence. It starts with an edge set
 * (signed zeros, infinities, NaNs, subnormals, very large values, values next
 * to multiples of pi/2 and pi/4, next to 1, and next to every branch boundary
 * in fz_math.h: overflow and underflow thresholds, the reduction steps of exp
 * and sin/cos, the polynomial ranges of expm1, sinh and tanh, the integer
 * exponent path of pow). The rest is pseudo-random over the ranges each
 * function accepts, from a counter-based generator, so that every input can be
 * produced on its own and any block can be computed by any process. Inputs are
 * built from integer operations and exact or correctly rounded floating-point
 * operations only, so they are the same everywhere (their hash checks this).
 * Results are hashed in blocks of 2^20 inputs: once with every NaN replaced by
 * one canonical NaN (the comparison that counts), once with the raw bits (NaN
 * sign and payload are not specified by C and may differ). A differing block
 * can then be listed input by input ('list'). With --ftz the functions run with
 * subnormal numbers flushed to zero, as native programs made by fusec run by
 * default (x86-64 and AArch64 only).
 * tests/math/same_bits.py builds this file with each compiler it finds and
 * compares the block hashes; tests/math/accuracy.py reads the 'dump' output.
 *
 * Needs: a C11 compiler and runtime/fz_math.h on the include path, built with
 * -ffp-contract=off as fusec builds generated programs. The hosted build uses
 * <stdio.h>, <stdlib.h> and <string.h>; -DFZM_LIBM adds the C library's own
 * functions to the 'dump' records (for tests/math/accuracy.py). With
 * -DFZM_FREESTANDING it uses no C library at all (wasm32; the functions are
 * exported instead of main). MSVC builds it with the stand-ins below
 * (cl /std:c11 /O2 /I runtime tests\math\fzm_bits.c; tests/math/msvc_bits.cmd).
 *
 *   fzm_bits [--ftz] hash FUNC|all N [PART NPARTS]   block hashes of inputs 0..N-1
 *                                             (only blocks b with b % NPARTS == PART)
 *   fzm_bits [--ftz] list FUNC FIRST COUNT    one line per input: index, x, y, result (bits)
 *   fzm_bits [--ftz] dump FUNC FIRST COUNT    binary records: x, y, result, C library result
 *   fzm_bits [--ftz] eval FUNC X [Y]          the result (bits) for one input given as C constants
 *   fzm_bits edges                            size of the edge set of each function
 */
#include <stdint.h>

#if defined(_MSC_VER) && !defined(__clang__)
/* fz_math.h uses three GCC/Clang built-in functions that MSVC does not have.
 * These stand-ins give the same values: floor is exact in every C library, and
 * the NaN has the bit pattern of __builtin_nan(""). */
#include <math.h>
static double fzm_msvc_nan(void)
{
    union {
        uint64_t u;
        double d;
    } v;
    v.u = 0x7FF8000000000000ull;
    return v.d;
}
#define __builtin_floor(x) floor(x)
#define __builtin_inf() HUGE_VAL
#define __builtin_nan(s) fzm_msvc_nan()
#endif

#include "fz_math.h"

#define NFN 11
#define BLK 1048576u /* inputs per hash block */
#define SIGN 0x8000000000000000ull
#define MANT 0x000FFFFFFFFFFFFFull
#define NV(a) ((int)(sizeof(a) / sizeof((a)[0])))

static const char *const fzm_name[NFN] = {"exp", "expm1", "log", "log10", "sin", "cos", "tan", "sinh", "cosh", "tanh", "pow"};

static double d_of(uint64_t u)
{
    union {
        uint64_t u;
        double d;
    } v;
    v.u = u;
    return v.d;
}

static uint64_t u_of(double d)
{
    union {
        uint64_t u;
        double d;
    } v;
    v.d = d;
    return v.u;
}

/* SplitMix64: a bijective mixer; used both as the counter-based generator and for hashing */
static uint64_t sm64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double nbr(double c, int64_t d) { return d_of(u_of(c) + (uint64_t)d); } /* d units in the last place away (bit pattern + d) */
static double neg(double x) { return d_of(u_of(x) ^ SIGN); }
static double p2(int e) { return e >= -1022 ? d_of((uint64_t)(e + 1023) << 52) : d_of(1ull << (e + 1074)); } /* -1074 <= e <= 1023 */

/* ------------------------------------------------------------ edge sets */

/* --- tables written by tests/math/edge_tables.py --- */
/* special and ordinary values, used with both signs: zero, subnormals, the smallest normal, the largest finite, infinity, quiet, signalling and payload NaNs */
static const uint64_t t_common[] = {
    0x0000000000000000ull, 0x0000000000000001ull, 0x0000000000000002ull, 0x000fffffffffffffull, 0x0010000000000000ull,
    0x0010000000000001ull, 0x7fefffffffffffffull, 0x7feffffffffffffeull, 0x3ff0000000000000ull, 0x3fe0000000000000ull,
    0x4000000000000000ull, 0x3ff8000000000000ull, 0x4008000000000000ull, 0x3fb999999999999aull, 0x3fd3333333333333ull,
    0x3fe6666666666666ull, 0x3feccccccccccccdull, 0x3fefae147ae147aeull, 0x3ff028f5c28f5c29ull, 0x3ff199999999999aull,
    0x4024000000000000ull, 0x4059000000000000ull, 0x3ddb7cdfd9d7bdbbull, 0x4202a05f20000000ull, 0x01a56e1fc2f8f359ull,
    0x7e37e43c8800759cull, 0x400921fb54442d18ull, 0x3ff921fb54442d18ull, 0x3fe921fb54442d18ull, 0x401921fb54442d18ull,
    0x7ff0000000000000ull, 0x7ff8000000000000ull, 0x7ff0000000000001ull, 0x7ff800000000deadull,
};
/* exp: overflow threshold, underflow threshold, start of subnormal results, smallest subnormal result */
static const uint64_t t_exp_thr[] = {
    0x40862e42fefa39efull, 0xc0874910d52d3052ull, 0xc086232bdd7abcd2ull, 0xc0874385446d71c3ull, 0x4086280000000000ull,
    0xc086280000000000ull,
};
/* expm1: ends of the polynomial branch */
static const uint64_t t_expm1_thr[] = {
    0x3fe0000000000000ull, 0xbfe0000000000000ull,
};
/* expm1: where the result reaches -1; exp thresholds */
static const uint64_t t_expm1_thr2[] = {
    0xc042b708872320e2ull, 0x40862e42fefa39efull, 0xc0874910d52d3052ull, 0xc086232bdd7abcd2ull,
};
/* log: 1 */
static const uint64_t t_one[] = {
    0x3ff0000000000000ull,
};
/* log: 1 + 2^-k (k = 1..52) and 1 - 2^-k (k = 1..53) */
static const uint64_t t_near1[] = {
    0x3ff8000000000000ull, 0x3fe0000000000000ull, 0x3ff4000000000000ull, 0x3fe8000000000000ull, 0x3ff2000000000000ull,
    0x3fec000000000000ull, 0x3ff1000000000000ull, 0x3fee000000000000ull, 0x3ff0800000000000ull, 0x3fef000000000000ull,
    0x3ff0400000000000ull, 0x3fef800000000000ull, 0x3ff0200000000000ull, 0x3fefc00000000000ull, 0x3ff0100000000000ull,
    0x3fefe00000000000ull, 0x3ff0080000000000ull, 0x3feff00000000000ull, 0x3ff0040000000000ull, 0x3feff80000000000ull,
    0x3ff0020000000000ull, 0x3feffc0000000000ull, 0x3ff0010000000000ull, 0x3feffe0000000000ull, 0x3ff0008000000000ull,
    0x3fefff0000000000ull, 0x3ff0004000000000ull, 0x3fefff8000000000ull, 0x3ff0002000000000ull, 0x3fefffc000000000ull,
    0x3ff0001000000000ull, 0x3fefffe000000000ull, 0x3ff0000800000000ull, 0x3feffff000000000ull, 0x3ff0000400000000ull,
    0x3feffff800000000ull, 0x3ff0000200000000ull, 0x3feffffc00000000ull, 0x3ff0000100000000ull, 0x3feffffe00000000ull,
    0x3ff0000080000000ull, 0x3fefffff00000000ull, 0x3ff0000040000000ull, 0x3fefffff80000000ull, 0x3ff0000020000000ull,
    0x3fefffffc0000000ull, 0x3ff0000010000000ull, 0x3fefffffe0000000ull, 0x3ff0000008000000ull, 0x3feffffff0000000ull,
    0x3ff0000004000000ull, 0x3feffffff8000000ull, 0x3ff0000002000000ull, 0x3feffffffc000000ull, 0x3ff0000001000000ull,
    0x3feffffffe000000ull, 0x3ff0000000800000ull, 0x3fefffffff000000ull, 0x3ff0000000400000ull, 0x3fefffffff800000ull,
    0x3ff0000000200000ull, 0x3fefffffffc00000ull, 0x3ff0000000100000ull, 0x3fefffffffe00000ull, 0x3ff0000000080000ull,
    0x3feffffffff00000ull, 0x3ff0000000040000ull, 0x3feffffffff80000ull, 0x3ff0000000020000ull, 0x3feffffffffc0000ull,
    0x3ff0000000010000ull, 0x3feffffffffe0000ull, 0x3ff0000000008000ull, 0x3fefffffffff0000ull, 0x3ff0000000004000ull,
    0x3fefffffffff8000ull, 0x3ff0000000002000ull, 0x3fefffffffffc000ull, 0x3ff0000000001000ull, 0x3fefffffffffe000ull,
    0x3ff0000000000800ull, 0x3feffffffffff000ull, 0x3ff0000000000400ull, 0x3feffffffffff800ull, 0x3ff0000000000200ull,
    0x3feffffffffffc00ull, 0x3ff0000000000100ull, 0x3feffffffffffe00ull, 0x3ff0000000000080ull, 0x3fefffffffffff00ull,
    0x3ff0000000000040ull, 0x3fefffffffffff80ull, 0x3ff0000000000020ull, 0x3fefffffffffffc0ull, 0x3ff0000000000010ull,
    0x3fefffffffffffe0ull, 0x3ff0000000000008ull, 0x3feffffffffffff0ull, 0x3ff0000000000004ull, 0x3feffffffffffff8ull,
    0x3ff0000000000002ull, 0x3feffffffffffffcull, 0x3ff0000000000001ull, 0x3feffffffffffffeull, 0x3fefffffffffffffull,
};
/* log10: nearest doubles to 10^k, k = -30..30 */
static const uint64_t t_pow10[] = {
    0x39b4484bfeebc2a0ull, 0x39e95a5efea6b347ull, 0x3a1fb0f6be506019ull, 0x3a53ce9a36f23c10ull, 0x3a88c240c4aecb14ull,
    0x3abef2d0f5da7dd9ull, 0x3af357c299a88ea7ull, 0x3b282db34012b251ull, 0x3b5e392010175ee6ull, 0x3b92e3b40a0e9b4full,
    0x3bc79ca10c924223ull, 0x3bfd83c94fb6d2acull, 0x3c32725dd1d243acull, 0x3c670ef54646d497ull, 0x3c9cd2b297d889bcull,
    0x3cd203af9ee75616ull, 0x3d06849b86a12b9bull, 0x3d3c25c268497682ull, 0x3d719799812dea11ull, 0x3da5fd7fe1796495ull,
    0x3ddb7cdfd9d7bdbbull, 0x3e112e0be826d695ull, 0x3e45798ee2308c3aull, 0x3e7ad7f29abcaf48ull, 0x3eb0c6f7a0b5ed8dull,
    0x3ee4f8b588e368f1ull, 0x3f1a36e2eb1c432dull, 0x3f50624dd2f1a9fcull, 0x3f847ae147ae147bull, 0x3fb999999999999aull,
    0x3ff0000000000000ull, 0x4024000000000000ull, 0x4059000000000000ull, 0x408f400000000000ull, 0x40c3880000000000ull,
    0x40f86a0000000000ull, 0x412e848000000000ull, 0x416312d000000000ull, 0x4197d78400000000ull, 0x41cdcd6500000000ull,
    0x4202a05f20000000ull, 0x42374876e8000000ull, 0x426d1a94a2000000ull, 0x42a2309ce5400000ull, 0x42d6bcc41e900000ull,
    0x430c6bf526340000ull, 0x4341c37937e08000ull, 0x4376345785d8a000ull, 0x43abc16d674ec800ull, 0x43e158e460913d00ull,
    0x4415af1d78b58c40ull, 0x444b1ae4d6e2ef50ull, 0x4480f0cf064dd592ull, 0x44b52d02c7e14af6ull, 0x44ea784379d99db4ull,
    0x45208b2a2c280291ull, 0x4554adf4b7320335ull, 0x4589d971e4fe8402ull, 0x45c027e72f1f1281ull, 0x45f431e0fae6d721ull,
    0x46293e5939a08ceaull,
};
/* sin/cos/tan: the 84 doubles in (0, 1.6e6] closest to a multiple of pi/2 (absolutely, and relative to the multiple) */
static const uint64_t t_hard[] = {
    0x3ff921fb54442d18ull, 0x400921fb54442d18ull, 0x4012d97c7f3321d2ull, 0x401921fb54442d18ull, 0x401f6a7a2955385eull,
    0x4022d97c7f3321d2ull, 0x4025fdbbe9bba775ull, 0x402921fb54442d18ull, 0x40407e4cef4cbd98ull, 0x4043a28c59d5433bull,
    0x4046c6cbc45dc8deull, 0x4049eb0b2ee64e81ull, 0x404d0f4a996ed424ull, 0x4056c6cbc45dc8deull, 0x4059eb0b2ee64e81ull,
    0x4062a738888a9978ull, 0x4066c6cbc45dc8deull, 0x406e0a9e6ab97de7ull, 0x4074b7022674312bull, 0x4076c6cbc45dc8deull,
    0x40800d3404518acdull, 0x4086c6cbc45dc8deull, 0x408b7099e6806f3cull, 0x4096c6cbc45dc8deull, 0x40991bb2d56f1c0dull,
    0x40a23f8c5bcf003eull, 0x40a6c6cbc45dc8deull, 0x40ada2f23dfde4adull, 0x40b4832c1016648eull, 0x40b6c6cbc45dc8deull,
    0x40bfe691f24548fdull, 0x40c5a4fbea3a16b6ull, 0x40c6c6cbc45dc8deull, 0x40d635e3d74befcaull, 0x40d6c6cbc45dc8deull,
    0x40e635e3d74befcaull, 0x40e67e57cdd4dc54ull, 0x40f65a1dd290660full, 0x40f67e57cdd4dc54ull, 0x4100dec1da5fa53full,
    0x41065a1dd290660full, 0x41067e57cdd4dc54ull, 0x410bf9b3c6059d24ull, 0x410c1dedc14a1369ull, 0x4110dec1da5fa53full,
    0x41139c6fd67805a7ull, 0x41165a1dd290660full, 0x41167e57cdd4dc54ull, 0x41193c05c9ed3cbcull, 0x411bf9b3c6059d24ull,
    0x411c1dedc14a1369ull, 0x411eb761c21dfd8cull, 0x411edb9bbd6273d1ull, 0x4120dec1da5fa53full, 0x41223d98d86bd573ull,
    0x41239c6fd67805a7ull, 0x4124fb46d48435dbull, 0x41265a1dd290660full, 0x41267e57cdd4dc54ull, 0x4127b8f4d09c9643ull,
    0x4127dd2ecbe10c88ull, 0x41293c05c9ed3cbcull, 0x412a9adcc7f96cf0ull, 0x412bf9b3c6059d24ull, 0x412c1dedc14a1369ull,
    0x412d588ac411cd58ull, 0x412d7cc4bf56439dull, 0x412eb761c21dfd8cull, 0x412edb9bbd6273d1ull, 0x4130dec1da5fa53full,
    0x41318e2d5965bd59ull, 0x41323d98d86bd573ull, 0x4132ed045771ed8dull, 0x41339c6fd67805a7ull, 0x41344bdb557e1dc1ull,
    0x4134fb46d48435dbull, 0x4135aab2538a4df5ull, 0x4135ceec4ecec43aull, 0x41365a1dd290660full, 0x41367e57cdd4dc54ull,
    0x4137098951967e29ull, 0x41372dc34cdaf46eull, 0x4137b8f4d09c9643ull, 0x4137dd2ecbe10c88ull,
};
/* sin/cos/tan: end of the accurate reduction */
static const uint64_t t_trig_thr[] = {
    0x41386a0000000000ull,
};
/* sinh/cosh: branch at 22, expm1 branch, overflow of exp, overflow of sinh and cosh */
static const uint64_t t_hyp_thr[] = {
    0x4036000000000000ull, 0x3fe0000000000000ull, 0x40862e42fefa39efull, 0x408633ce8fb9f87eull, 0x3ff0000000000000ull,
    0x4086280000000000ull, 0x4034000000000000ull,
};
/* tanh: branch at 20, expm1(2a) branch, where tanh rounds to 1 */
static const uint64_t t_tanh_thr[] = {
    0x4034000000000000ull, 0x3fd0000000000000ull, 0x40330fc1931f09caull, 0x4036000000000000ull, 0x3fe0000000000000ull,
    0x3ff0000000000000ull, 0x3fc0000000000000ull,
};
/* pow: bases of the special-value grid */
static const uint64_t t_pow_gx[] = {
    0x0000000000000000ull, 0x8000000000000000ull, 0x3ff0000000000000ull, 0xbff0000000000000ull, 0x3fe0000000000000ull,
    0xbfe0000000000000ull, 0x4000000000000000ull, 0xc000000000000000ull, 0x7ff0000000000000ull, 0xfff0000000000000ull,
    0x7ff8000000000000ull, 0x0000000000000001ull, 0x8000000000000001ull, 0x7fefffffffffffffull, 0xffefffffffffffffull,
    0x3ff0000000000001ull, 0x3fefffffffffffffull, 0x4008000000000000ull, 0xc008000000000000ull, 0x4024000000000000ull,
    0x3fb999999999999aull, 0x01a56e1fc2f8f359ull, 0x7e37e43c8800759cull, 0x000fffffffffffffull, 0x0010000000000000ull,
    0x3ff8000000000000ull, 0xbff8000000000000ull, 0x3fe8000000000000ull, 0x4010000000000000ull, 0x4004000000000000ull,
};
/* pow: exponents of the special-value grid */
static const uint64_t t_pow_gy[] = {
    0x0000000000000000ull, 0x8000000000000000ull, 0x3ff0000000000000ull, 0xbff0000000000000ull, 0x3fe0000000000000ull,
    0xbfe0000000000000ull, 0x4000000000000000ull, 0xc000000000000000ull, 0x4008000000000000ull, 0xc008000000000000ull,
    0x7ff0000000000000ull, 0xfff0000000000000ull, 0x7ff8000000000000ull, 0x408ff80000000000ull, 0xc08ff80000000000ull,
    0x4090000000000000ull, 0xc090000000000000ull, 0x4090040000000000ull, 0xc090040000000000ull, 0x4090000000000001ull,
    0x408fffffffffffffull, 0xc090000000000001ull, 0x4340000000000000ull, 0x4340000000000001ull, 0x43e0000000000000ull,
    0x7e37e43c8800759cull, 0xfe37e43c8800759cull, 0x4012000000000000ull, 0xc012000000000000ull, 0x3fb999999999999aull,
    0x0000000000000001ull, 0x8000000000000001ull, 0x01a56e1fc2f8f359ull, 0x4090c80000000000ull, 0xc090c80000000000ull,
    0x4090cc0000000000ull, 0xc090cc0000000000ull, 0x3fd5555555555555ull, 0x4202a05f20000000ull, 0x401c000000000000ull,
    0xc01c000000000000ull,
};
/* pow: bases used with every integer exponent in [-1100, 1100] */
static const uint64_t t_pow_nx[] = {
    0x4000000000000000ull, 0x3fe0000000000000ull, 0x4024000000000000ull, 0x3fb999999999999aull, 0xbff8000000000000ull,
    0xbfe8000000000000ull, 0x3ff000001ad7f29bull, 0x3fefffffca501acbull, 0x3ff004189374bc6aull, 0xbff004189374bc6aull,
    0x4008000000000000ull, 0x3fd3333333333333ull,
};
/* pow: exponents whose neighbours are tried (end of the integer path, overflow) */
static const uint64_t t_pow_yc[] = {
    0x4090000000000000ull, 0xc090000000000000ull, 0x408ff80000000000ull, 0xc08ff80000000000ull, 0x3fe0000000000000ull,
    0x4000000000000000ull, 0x430c6bf526340000ull, 0x40734413509f79ffull,
};
/* pow: bases used with those exponents */
static const uint64_t t_pow_yx[] = {
    0x4000000000000000ull, 0x3fe0000000000000ull, 0x3ff00068db8bac71ull, 0x3fefff2e48e8a71eull, 0xc000000000000000ull,
    0x4024000000000000ull, 0x3ff8000000000000ull,
};
/* pow: bases whose neighbours are tried */
static const uint64_t t_pow_xc[] = {
    0x3ff0000000000000ull, 0x4000000000000000ull, 0x3fe0000000000000ull, 0x4024000000000000ull,
};
/* pow: exponents used with those bases */
static const uint64_t t_pow_xy[] = {
    0x3fe0000000000000ull, 0xbfe0000000000000ull, 0x40f86a0000000000ull, 0xc0f86a0000000000ull, 0x430c6bf526340000ull,
    0x4340000000000000ull, 0x7e37e43c8800759cull, 0x408ffc0000000000ull, 0xc090ca0000000000ull, 0x4008000000000000ull,
    0xc008000000000000ull,
};
/* --- end of tables --- */
static const uint64_t t_lowsub[] = {0x0000000000000401ull}; /* 1025 * 2^-1074: its 1024 neighbours on each side are the smallest subnormals */
static const uint64_t t_zero[] = {0x0000000000000000ull};

enum {
    S_VALS,   /* the table values */
    S_NEIGH,  /* the table values and w neighbours on each side */
    S_POW2,   /* 2^e for e in [a, b], with w neighbours */
    S_KPI4,   /* the double next to k*pi/4 for k in [a, b], with w neighbours */
    S_SPREAD, /* the double next to k*pi/2 for k = floor(b*j/a), j = 1..a, with w neighbours */
    S_KLN2H,  /* (k + 1/2) * ln 2 for k in [a, b]: where exp's reduction changes k */
    S_KLN2,   /* k * ln 2 for k in [a, b] */
    S_SQRT2,  /* sqrt(2) * 2^e for e in [a, b]: where log's reduction moves to the next binade */
    S_INTS,   /* the integers in [a, b] */
    S_TOP,    /* the w largest finite doubles */
    S_GRID,   /* pow: every pair of a table of bases and a table of exponents */
    S_POWN,   /* pow: every integer exponent in [a, b] with every base of the table */
    S_YNEIGH, /* pow: w neighbours of each exponent of table 2, with every base of table 1 */
    S_XNEIGH  /* pow: w neighbours of each base of table 1, with every exponent of table 2 */
};

typedef struct {
    int kind, a, b, w, sgn; /* sgn: each input is also used negated */
    const uint64_t *v;
    int nv;
    const uint64_t *v2;
    int nv2;
} Seg;

typedef struct {
    double x, y;
} XY;

static const Seg e_exp[] = {
    {.kind = S_VALS, .sgn = 1, .v = t_common, .nv = NV(t_common)},
    {.kind = S_POW2, .a = -1074, .b = -1, .sgn = 1},
    {.kind = S_NEIGH, .w = 4096, .v = t_exp_thr, .nv = NV(t_exp_thr)},
    {.kind = S_KLN2H, .a = -1076, .b = 1025, .w = 2},
    {.kind = S_KLN2, .a = -1075, .b = 1024, .w = 1},
    {.kind = S_INTS, .a = -746, .b = 710},
};
static const Seg e_expm1[] = {
    {.kind = S_VALS, .sgn = 1, .v = t_common, .nv = NV(t_common)},
    {.kind = S_POW2, .a = -1074, .b = -1, .sgn = 1},
    {.kind = S_NEIGH, .w = 8192, .v = t_expm1_thr, .nv = NV(t_expm1_thr)},
    {.kind = S_NEIGH, .w = 256, .v = t_expm1_thr2, .nv = NV(t_expm1_thr2)},
    {.kind = S_KLN2H, .a = -60, .b = 1025, .w = 2},
    {.kind = S_INTS, .a = -60, .b = 60},
};
static const Seg e_log[] = {
    {.kind = S_VALS, .sgn = 1, .v = t_common, .nv = NV(t_common)},
    {.kind = S_POW2, .a = -1074, .b = 1023, .w = 2},
    {.kind = S_SQRT2, .a = -1074, .b = 1023, .w = 4},
    {.kind = S_NEIGH, .w = 16384, .v = t_one, .nv = NV(t_one)},
    {.kind = S_NEIGH, .w = 2, .v = t_near1, .nv = NV(t_near1)},
    {.kind = S_NEIGH, .w = 2, .v = t_pow10, .nv = NV(t_pow10)},
    {.kind = S_TOP, .w = 1024},
    {.kind = S_NEIGH, .w = 1024, .v = t_lowsub, .nv = NV(t_lowsub)},
};
static const Seg e_trig[] = {
    {.kind = S_VALS, .sgn = 1, .v = t_common, .nv = NV(t_common)},
    {.kind = S_POW2, .a = -1074, .b = -1, .sgn = 1},
    {.kind = S_NEIGH, .w = 2, .sgn = 1, .v = t_hard, .nv = NV(t_hard)},
    {.kind = S_NEIGH, .w = 4096, .sgn = 1, .v = t_trig_thr, .nv = NV(t_trig_thr)},
    {.kind = S_KPI4, .a = 1, .b = 4096, .w = 2, .sgn = 1},
    {.kind = S_KPI4, .a = 4097, .b = 12288, .w = 1},
    {.kind = S_SPREAD, .a = 4096, .b = 1018591, .w = 2},
    {.kind = S_POW2, .a = 21, .b = 1023, .w = 1, .sgn = 1},
    {.kind = S_TOP, .w = 2048, .sgn = 1},
};
static const Seg e_hyp[] = {
    {.kind = S_VALS, .sgn = 1, .v = t_common, .nv = NV(t_common)},
    {.kind = S_POW2, .a = -1074, .b = -1, .sgn = 1},
    {.kind = S_NEIGH, .w = 2048, .sgn = 1, .v = t_hyp_thr, .nv = NV(t_hyp_thr)},
    {.kind = S_KLN2H, .a = 0, .b = 1025, .w = 1},
};
static const Seg e_tanh[] = {
    {.kind = S_VALS, .sgn = 1, .v = t_common, .nv = NV(t_common)},
    {.kind = S_POW2, .a = -1074, .b = -1, .sgn = 1},
    {.kind = S_NEIGH, .w = 2048, .sgn = 1, .v = t_tanh_thr, .nv = NV(t_tanh_thr)},
    {.kind = S_NEIGH, .sgn = 1, .v = t_zero, .nv = NV(t_zero)},
};
static const Seg e_pow[] = {
    {.kind = S_GRID, .v = t_pow_gx, .nv = NV(t_pow_gx), .v2 = t_pow_gy, .nv2 = NV(t_pow_gy)},
    {.kind = S_POWN, .a = -1100, .b = 1100, .v = t_pow_nx, .nv = NV(t_pow_nx)},
    {.kind = S_YNEIGH, .w = 64, .v = t_pow_yx, .nv = NV(t_pow_yx), .v2 = t_pow_yc, .nv2 = NV(t_pow_yc)},
    {.kind = S_XNEIGH, .w = 256, .v = t_pow_xc, .nv = NV(t_pow_xc), .v2 = t_pow_xy, .nv2 = NV(t_pow_xy)},
};

static const Seg *const fzm_edges[NFN] = {e_exp, e_expm1, e_log, e_log, e_trig, e_trig, e_trig, e_hyp, e_hyp, e_tanh, e_pow};
static const int fzm_nseg[NFN] = {NV(e_exp), NV(e_expm1), NV(e_log), NV(e_log), NV(e_trig), NV(e_trig),
                                  NV(e_trig), NV(e_hyp), NV(e_hyp), NV(e_tanh), NV(e_pow)};
#define MAXSEG 12
static uint64_t seg_first[NFN][MAXSEG + 1]; /* index of the first input of each segment; the last entry is the edge-set size */

static uint64_t seg_count(const Seg *s)
{
    const uint64_t per = (uint64_t)(2 * s->w + 1) * (s->sgn ? 2u : 1u);
    switch (s->kind) {
    case S_VALS: return (uint64_t)s->nv * (s->sgn ? 2u : 1u);
    case S_NEIGH: return (uint64_t)s->nv * per;
    case S_POW2: case S_KPI4: case S_KLN2H: case S_KLN2: case S_SQRT2: case S_INTS: return (uint64_t)(s->b - s->a + 1) * per;
    case S_SPREAD: return (uint64_t)s->a * per;
    case S_TOP: return (uint64_t)s->w * (s->sgn ? 2u : 1u);
    case S_GRID: return (uint64_t)s->nv * (uint64_t)s->nv2;
    case S_POWN: return (uint64_t)(s->b - s->a + 1) * (uint64_t)s->nv;
    case S_YNEIGH: return (uint64_t)s->nv2 * (uint64_t)(2 * s->w + 1) * (uint64_t)s->nv;
    case S_XNEIGH: return (uint64_t)s->nv * (uint64_t)(2 * s->w + 1) * (uint64_t)s->nv2;
    }
    return 0;
}

static void fzm_init_edges(void)
{
    for (int f = 0; f < NFN; f++) {
        uint64_t n = 0;
        for (int s = 0; s < fzm_nseg[f]; s++) {
            seg_first[f][s] = n;
            n += seg_count(&fzm_edges[f][s]);
        }
        seg_first[f][fzm_nseg[f]] = n;
    }
}

static uint64_t fzm_edge_size(int f) { return seg_first[f][fzm_nseg[f]]; }

static double unif(uint64_t r) { return (double)(r >> 11) * (1.0 / 9007199254740992.0); } /* exact, in [0, 1) */
/* The sums below are taken of stored (volatile) products, so that even a build that contracts a*b+c into a fused
 * multiply-add (the control build of same_bits.py) produces the same inputs. */
static double add_rounded(double p, double q)
{
    volatile double a = p, b = q;
    return a + b;
}
static double in_range(uint64_t r, double a, double b) { return add_rounded(a, (b - a) * unif(r)); }

/* input j of segment s */
static XY seg_at(const Seg *s, uint64_t j)
{
    XY o = {0.0, 0.0};
    const uint64_t per = (uint64_t)(2 * s->w + 1);
    int ng = 0;
    double c;
    switch (s->kind) {
    case S_GRID:
        o.x = d_of(s->v[j / (uint64_t)s->nv2]);
        o.y = d_of(s->v2[j % (uint64_t)s->nv2]);
        return o;
    case S_POWN:
        o.y = (double)((int64_t)s->a + (int64_t)(j / (uint64_t)s->nv));
        o.x = d_of(s->v[j % (uint64_t)s->nv]);
        return o;
    case S_YNEIGH: {
        const uint64_t i = j / (per * (uint64_t)s->nv), r = j % (per * (uint64_t)s->nv);
        o.y = nbr(d_of(s->v2[i]), (int64_t)(r / (uint64_t)s->nv) - s->w);
        o.x = d_of(s->v[r % (uint64_t)s->nv]);
        return o;
    }
    case S_XNEIGH: {
        const uint64_t i = j / (per * (uint64_t)s->nv2), r = j % (per * (uint64_t)s->nv2);
        o.x = nbr(d_of(s->v[i]), (int64_t)(r / (uint64_t)s->nv2) - s->w);
        o.y = d_of(s->v2[r % (uint64_t)s->nv2]);
        return o;
    }
    default:
        break;
    }
    if (s->sgn) {
        ng = (int)(j & 1u);
        j >>= 1;
    }
    switch (s->kind) {
    case S_VALS: o.x = d_of(s->v[j]); break;
    case S_TOP: o.x = d_of(0x7FEFFFFFFFFFFFFFull - j); break;
    default: {
        const uint64_t i = j / per;
        const int64_t d = (int64_t)(j % per) - s->w;
        const int k = s->a + (int)i;
        switch (s->kind) {
        case S_NEIGH: c = d_of(s->v[i]); break;
        case S_POW2: c = p2(k); break;
        case S_KPI4: c = add_rounded((double)k * (FZM_PIO2_1 * 0.5), (double)k * (FZM_PIO2_2 * 0.5)); break;
        case S_SPREAD: {
            const double kk = (double)(int64_t)(((uint64_t)s->b * (i + 1)) / (uint64_t)s->a);
            c = add_rounded(kk * FZM_PIO2_1, kk * FZM_PIO2_2);
            break;
        }
        case S_KLN2H: c = add_rounded(((double)k + 0.5) * FZM_LN2_HI, ((double)k + 0.5) * FZM_LN2_LO); break;
        case S_KLN2: c = add_rounded((double)k * FZM_LN2_HI, (double)k * FZM_LN2_LO); break;
        case S_SQRT2: c = k >= -1022 ? d_of((u_of(FZM_SQRT2) & MANT) | ((uint64_t)(k + 1023) << 52)) : (FZM_SQRT2 * p2(k + 54)) * p2(-54); break;
        default: c = (double)k; break; /* S_INTS */
        }
        o.x = nbr(c, d);
    }
    }
    if (ng)
        o.x = neg(o.x);
    return o;
}

/* ------------------------------------------------------- random inputs */

/* random significand, exponent uniform in [e0, e1] (subnormal below -1022), random sign if sgn */
static double logu(uint64_t ra, uint64_t rb, int e0, int e1, int sgn)
{
    const int e = e0 + (int)(ra % (uint64_t)(e1 - e0 + 1));
    uint64_t u;
    if (e >= -1022)
        u = ((uint64_t)(e + 1023) << 52) | (rb & MANT);
    else
        u = (1ull << (e + 1074)) | (rb & ((1ull << (e + 1074)) - 1u));
    if (sgn && (ra >> 63))
        u |= SIGN;
    return d_of(u);
}

static XY gen_random(int f, uint64_t i)
{
    const uint64_t base = sm64(0x243F6A8885A308D3ull + (uint64_t)f * 0x9E3779B97F4A7C15ull);
    const uint64_t r0 = sm64(base + 4u * i), r1 = sm64(base + 4u * i + 1u), r2 = sm64(base + 4u * i + 2u), r3 = sm64(base + 4u * i + 3u);
    const unsigned c = (unsigned)(r0 % 100u);
    XY o = {0.0, 0.0};
    switch (f) {
    case 0: /* exp */
        o.x = c < 30 ? in_range(r1, -745.2, 709.9) : c < 55 ? in_range(r1, -1.0, 1.0) : c < 80 ? logu(r1, r2, -60, 9, 1)
            : c < 90 ? in_range(r1, -40.0, 40.0) : d_of(r1);
        break;
    case 1: /* expm1 */
        o.x = c < 30 ? in_range(r1, -0.5, 0.5) : c < 50 ? logu(r1, r2, -60, -2, 1) : c < 70 ? in_range(r1, -40.0, 710.0)
            : c < 85 ? in_range(r1, -2.0, 2.0) : c < 90 ? in_range(r1, -745.2, -40.0) : d_of(r1);
        break;
    case 2: case 3: /* log, log10 */
        o.x = c < 30 ? logu(r1, r2, -1074, 1023, 0) : c < 55 ? 1.0 + logu(r1, r2, -60, -1, 1) : c < 75 ? in_range(r1, 0.5, 2.0)
            : c < 90 ? in_range(r1, 0.0, 1e6) : d_of(r1);
        break;
    case 4: case 5: case 6: /* sin, cos, tan; the last two classes go beyond 1.6e6, where fz_math.h is documented as inaccurate */
        o.x = c < 25 ? in_range(r1, -0.8, 0.8) : c < 45 ? in_range(r1, -10.0, 10.0) : c < 60 ? in_range(r1, -1e4, 1e4)
            : c < 75 ? logu(r1, r2, -60, 20, 1) : c < 90 ? in_range(r1, -1.6e6, 1.6e6) : c < 95 ? logu(r1, r2, 21, 1023, 1) : d_of(r1);
        break;
    case 7: case 8: /* sinh, cosh */
        o.x = c < 30 ? in_range(r1, -710.5, 710.5) : c < 55 ? in_range(r1, -25.0, 25.0) : c < 75 ? logu(r1, r2, -60, 4, 1)
            : c < 90 ? in_range(r1, -1.0, 1.0) : d_of(r1);
        break;
    case 9: /* tanh */
        o.x = c < 30 ? in_range(r1, -22.0, 22.0) : c < 55 ? in_range(r1, -1.0, 1.0) : c < 80 ? logu(r1, r2, -60, 5, 1)
            : c < 90 ? in_range(r1, -0.6, 0.6) : d_of(r1);
        break;
    default: /* pow */
        if (c < 25) { /* any normal base; the exponent spreads log2 of the result over [-1100, 1100] */
            o.x = logu(r1, r2, -1022, 1023, 0);
            const uint64_t u = u_of(o.x);
            const double l2 = (double)((int)(u >> 52) - 1023) + (d_of((u & MANT) | 0x3FF0000000000000ull) - 1.0); /* about log2(x) */
            const double t = in_range(r3, -1100.0, 1100.0);
            o.y = l2 != 0.0 ? t / l2 : t;
        } else if (c < 40) { /* base next to 1, large exponent */
            o.x = 1.0 + logu(r1, r2, -53, -1, 1);
            o.y = in_range(r3, -1e6, 1e6);
        } else if (c < 55) { /* integer exponent in [-1100, 1100], base of either sign */
            o.y = (double)((int64_t)(r1 % 2201u) - 1100);
            o.x = 1.0 + logu(r2, r3, -30, 0, 1);
            if (r1 >> 63)
                o.x = neg(o.x);
        } else if (c < 60) { /* subnormal base */
            o.x = logu(r1, r2, -1074, -1023, 0);
            o.y = in_range(r3, -1.1, 1.1);
        } else if (c < 75) { /* the range of tests/math_test.c */
            o.x = in_range(r1, 0.0, 10.0);
            o.y = in_range(r2, -4.0, 4.0);
        } else if (c < 85) {
            o.x = in_range(r1, 0.0, 2.0);
            o.y = in_range(r2, -100.0, 100.0);
        } else if (c < 93) { /* negative bases with small integer exponents */
            o.x = in_range(r1, -10.0, 10.0);
            o.y = (double)((int64_t)(r2 % 61u) - 30);
        } else {
            o.x = d_of(r1);
            o.y = d_of(r2);
        }
        break;
    }
    return o;
}

static XY fzm_input(int f, uint64_t i)
{
    if (i < fzm_edge_size(f)) {
        int s = 0;
        while (i >= seg_first[f][s + 1])
            s++;
        return seg_at(&fzm_edges[f][s], i - seg_first[f][s]);
    }
    return gen_random(f, i);
}

static double fzm_eval(int f, double x, double y)
{
    switch (f) {
    case 0: return fz_m_exp(x);
    case 1: return fz_m_expm1(x);
    case 2: return fz_m_log(x);
    case 3: return fz_m_log10(x);
    case 4: return fz_m_sin(x);
    case 5: return fz_m_cos(x);
    case 6: return fz_m_tan(x);
    case 7: return fz_m_sinh(x);
    case 8: return fz_m_cosh(x);
    case 9: return fz_m_tanh(x);
    default: return fz_m_pow(x, y);
    }
}

/* ------------------------------------------ flush-to-zero mode (--ftz) */
/* Native programs made by fusec flush subnormal numbers to zero by default
 * (runtime/fz_main.inc, fz_set_ftz: MXCSR FTZ and DAZ on x86-64, FPCR.FZ on
 * AArch64); libraries and wasm32 modules do not. With --ftz the functions are
 * evaluated in that mode. Only the evaluation: the inputs are made with it
 * off, so that both modes see the same inputs. Inputs are evaluated in chunks;
 * the mode is switched by a call through a volatile pointer that receives the
 * chunk, so that no compiler can move the evaluation across the switch. */
#define CH 1024
typedef struct {
    double x[CH], y[CH], r[CH];
} Chunk;
static Chunk fzm_chunk;
static int fzm_ftz;

#if defined(FZM_FREESTANDING)
static int fzm_ftz_mode(int on, Chunk *c)
{
    (void)on, (void)c;
    return -1;
}
#elif defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
static int fzm_ftz_mode(int on, Chunk *c)
{
    (void)c;
    _mm_setcsr(on ? (_mm_getcsr() | 0x8040u) : (_mm_getcsr() & ~0x8040u));
    return 1;
}
#elif defined(__aarch64__)
static int fzm_ftz_mode(int on, Chunk *c)
{
    uint64_t fpcr;
    (void)c;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    fpcr = on ? (fpcr | (1ull << 24)) : (fpcr & ~(1ull << 24));
    __asm__ volatile("msr fpcr, %0" : : "r"(fpcr));
    return 1;
}
#else
static int fzm_ftz_mode(int on, Chunk *c)
{
    (void)on, (void)c;
    return -1;
}
#endif
static int (*volatile fzm_ftz_switch)(int, Chunk *) = fzm_ftz_mode;

/* inputs first..first+m-1 (m <= CH) of function f and their results, in fzm_chunk */
static void fzm_eval_chunk(int f, uint64_t first, uint64_t m)
{
    Chunk *c = &fzm_chunk;
    for (uint64_t k = 0; k < m; k++) {
        const XY in = fzm_input(f, first + k);
        c->x[k] = in.x;
        c->y[k] = in.y;
    }
    if (fzm_ftz)
        fzm_ftz_switch(1, c);
    for (uint64_t k = 0; k < m; k++)
        c->r[k] = fzm_eval(f, c->x[k], c->y[k]);
    if (fzm_ftz)
        fzm_ftz_switch(0, c);
}

typedef struct {
    uint64_t hin, hout, hraw, nan;
} Blk;

static void fzm_run(int f, uint64_t first, uint64_t count, Blk *b)
{
    uint64_t hin = sm64(0x1000u + (uint64_t)f), hout = sm64(0x2000u + (uint64_t)f), hraw = sm64(0x3000u + (uint64_t)f), nan = 0;
    for (uint64_t c0 = first; c0 < first + count; c0 += CH) {
        const uint64_t m = first + count - c0 < CH ? first + count - c0 : CH;
        fzm_eval_chunk(f, c0, m);
        for (uint64_t k = 0; k < m; k++) {
            const double r = fzm_chunk.r[k];
            uint64_t u = u_of(r);
            hin = sm64(hin ^ u_of(fzm_chunk.x[k]));
            hin = sm64(hin ^ u_of(fzm_chunk.y[k]));
            hraw = sm64(hraw ^ u);
            if (r != r) {
                nan++;
                u = 0x7FF8000000000000ull;
            }
            hout = sm64(hout ^ u);
        }
    }
    b->hin = hin;
    b->hout = hout;
    b->hraw = hraw;
    b->nan = nan;
}

#ifdef FZM_FREESTANDING
/* ------------------------------------------------- wasm32 entry points */
#define FZM_EXPORT(n) __attribute__((export_name(n)))
static Blk fzm_last;
static XY fzm_last_in;
FZM_EXPORT("fzm_init") int fzm_init(void)
{
    fzm_init_edges();
    return NFN;
}
FZM_EXPORT("fzm_edges") uint64_t fzm_edges_of(int f) { return fzm_edge_size(f); }
FZM_EXPORT("fzm_block") uint64_t fzm_block(int f, uint64_t first, uint64_t count)
{
    fzm_run(f, first, count, &fzm_last);
    return fzm_last.hout;
}
FZM_EXPORT("fzm_hin") uint64_t fzm_hin(void) { return fzm_last.hin; }
FZM_EXPORT("fzm_hraw") uint64_t fzm_hraw(void) { return fzm_last.hraw; }
FZM_EXPORT("fzm_nan") uint64_t fzm_nan(void) { return fzm_last.nan; }
FZM_EXPORT("fzm_one") uint64_t fzm_one(int f, uint64_t i)
{
    fzm_last_in = fzm_input(f, i);
    return u_of(fzm_eval(f, fzm_last_in.x, fzm_last_in.y));
}
FZM_EXPORT("fzm_in_x") uint64_t fzm_in_x(void) { return u_of(fzm_last_in.x); }
FZM_EXPORT("fzm_in_y") uint64_t fzm_in_y(void) { return u_of(fzm_last_in.y); }
#else
/* ------------------------------------------------------ hosted program */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef FZM_LIBM
#include <math.h>
static double fzm_libm(int f, double x, double y)
{
    switch (f) {
    case 0: return exp(x);
    case 1: return expm1(x);
    case 2: return log(x);
    case 3: return log10(x);
    case 4: return sin(x);
    case 5: return cos(x);
    case 6: return tan(x);
    case 7: return sinh(x);
    case 8: return cosh(x);
    case 9: return tanh(x);
    default: return pow(x, y);
    }
}
#else
static double fzm_libm(int f, double x, double y)
{
    (void)f, (void)x, (void)y;
    return d_of(0x7FF8000000000000ull);
}
#endif

static int fzm_find(const char *name)
{
    for (int f = 0; f < NFN; f++)
        if (!strcmp(fzm_name[f], name))
            return f;
    return -1;
}

static const char *fzm_build(void)
{
#if defined(__clang__)
    return "clang " __clang_version__;
#elif defined(__GNUC__)
    return "gcc " __VERSION__;
#elif defined(_MSC_VER)
    return "msvc";
#else
    return "unknown compiler";
#endif
}

static int usage(void)
{
    fprintf(stderr, "usage: fzm_bits [--ftz] hash FUNC|all N [PART NPARTS] | list FUNC FIRST COUNT | dump FUNC FIRST COUNT"
                    " | eval FUNC X [Y] | edges\n");
    return 2;
}

int main(int argc, char **argv)
{
    fzm_init_edges();
    if (argc > 1 && !strcmp(argv[1], "--ftz")) {
        if (fzm_ftz_mode(0, &fzm_chunk) < 0) {
            fprintf(stderr, "fzm_bits: --ftz is not supported on this CPU\n");
            return 2;
        }
        fzm_ftz = 1;
        argc--, argv++;
    }
    if (argc == 2 && !strcmp(argv[1], "edges")) {
        for (int f = 0; f < NFN; f++)
            printf("%s %llu\n", fzm_name[f], (unsigned long long)fzm_edge_size(f));
        return 0;
    }
    if ((argc == 4 || argc == 5) && !strcmp(argv[1], "eval")) { /* one input, in the mode chosen */
        const int f = fzm_find(argv[2]);
        Chunk *c = &fzm_chunk;
        if (f < 0)
            return usage();
        c->x[0] = strtod(argv[3], NULL);
        c->y[0] = argc == 5 ? strtod(argv[4], NULL) : 0.0;
        if (fzm_ftz)
            fzm_ftz_switch(1, c);
        c->r[0] = fzm_eval(f, c->x[0], c->y[0]);
        if (fzm_ftz)
            fzm_ftz_switch(0, c);
        printf("%016llx\n", (unsigned long long)u_of(c->r[0]));
        return 0;
    }
    if (argc < 4)
        return usage();
    const int all = !strcmp(argv[2], "all"), f0 = all ? 0 : fzm_find(argv[2]);
    if (f0 < 0) {
        fprintf(stderr, "fzm_bits: unknown function '%s'\n", argv[2]);
        return 2;
    }
    const int f1 = all ? NFN : f0 + 1;
    if (!strcmp(argv[1], "hash")) {
        const uint64_t n = strtoull(argv[3], NULL, 10);
        const uint64_t part = argc > 5 ? strtoull(argv[4], NULL, 10) : 0, nparts = argc > 5 ? strtoull(argv[5], NULL, 10) : 1;
#ifdef _MSC_VER
        printf("# build %s %d%s\n", fzm_build(), (int)_MSC_FULL_VER, fzm_ftz ? ", flush to zero" : "");
#else
        printf("# build %s%s\n", fzm_build(), fzm_ftz ? ", flush to zero" : "");
#endif
        for (int f = f0; f < f1; f++)
            for (uint64_t b = part; b * BLK < n; b += nparts) {
                const uint64_t first = b * BLK, count = n - first < BLK ? n - first : BLK;
                Blk h;
                fzm_run(f, first, count, &h);
                printf("B %s %llu %llu %llu %016llx %016llx %016llx %llu\n", fzm_name[f], (unsigned long long)b,
                       (unsigned long long)first, (unsigned long long)count, (unsigned long long)h.hin,
                       (unsigned long long)h.hout, (unsigned long long)h.hraw, (unsigned long long)h.nan);
                fflush(stdout);
            }
        return 0;
    }
    if (argc < 5 || all)
        return usage();
    const uint64_t first = strtoull(argv[3], NULL, 10), count = strtoull(argv[4], NULL, 10);
    const int list = !strcmp(argv[1], "list"), dump = !strcmp(argv[1], "dump");
    if (!list && !dump)
        return usage();
    static double rec[4 * CH];
    for (uint64_t c0 = first; c0 < first + count; c0 += CH) {
        const uint64_t m = first + count - c0 < CH ? first + count - c0 : CH;
        fzm_eval_chunk(f0, c0, m);
        for (uint64_t k = 0; k < m; k++) {
            const double x = fzm_chunk.x[k], y = fzm_chunk.y[k], r = fzm_chunk.r[k];
            if (list)
                printf("%llu %016llx %016llx %016llx\n", (unsigned long long)(c0 + k), (unsigned long long)u_of(x),
                       (unsigned long long)u_of(y), (unsigned long long)u_of(r));
            rec[4 * k] = x;
            rec[4 * k + 1] = y;
            rec[4 * k + 2] = r;
            rec[4 * k + 3] = dump ? fzm_libm(f0, x, y) : 0.0;
        }
        if (dump && fwrite(rec, sizeof(double), 4 * m, stdout) != 4 * m)
            return 1;
    }
    return 0;
}
#endif
