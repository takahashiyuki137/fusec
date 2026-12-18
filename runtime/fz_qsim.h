/* fz_qsim.h - a small state-vector kernel. Shared by the compiler
 * (translation validation, exact outcome distributions) and by the reference
 * simulator backend. Qubit 0 is the least significant bit of an amplitude
 * index, as in Qiskit. */
#ifndef FZ_QSIM_H
#define FZ_QSIM_H

#include <complex.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "fz_abi.h"

/* With FZ_MATH_PORTABLE the simulator uses the reproducible sin/cos too, so
 * a whole run (kernels and reference backend) is bit-identical across
 * machines. */
#ifdef FZ_MATH_PORTABLE
#include "fz_math.h"
#define FZQ_COS fz_m_cos
#define FZQ_SIN fz_m_sin
#else
#define FZQ_COS cos
#define FZQ_SIN sin
#endif

/* m = {U00, U01, U10, U11} */
static inline void fzq_matrix(int kind, double a, double complex m[4])
{
    const double r = 0.70710678118654752440;
    const double c = FZQ_COS(a / 2), s = FZQ_SIN(a / 2);
    m[0] = 1, m[1] = 0, m[2] = 0, m[3] = 1;
    switch (kind) {
    case FZQ_X: m[0] = 0, m[1] = 1, m[2] = 1, m[3] = 0; break;
    case FZQ_Y: m[0] = 0, m[1] = -I, m[2] = I, m[3] = 0; break;
    case FZQ_Z: m[3] = -1; break;
    case FZQ_H: m[0] = r, m[1] = r, m[2] = r, m[3] = -r; break;
    case FZQ_S: m[3] = I; break;
    case FZQ_SDG: m[3] = -I; break;
    case FZQ_T: m[3] = r + r * I; break;
    case FZQ_TDG: m[3] = r - r * I; break;
    case FZQ_SX: m[0] = 0.5 + 0.5 * I, m[1] = 0.5 - 0.5 * I, m[2] = 0.5 - 0.5 * I, m[3] = 0.5 + 0.5 * I; break;
    case FZQ_SXDG: m[0] = 0.5 - 0.5 * I, m[1] = 0.5 + 0.5 * I, m[2] = 0.5 + 0.5 * I, m[3] = 0.5 - 0.5 * I; break;
    case FZQ_RX: m[0] = c, m[1] = -I * s, m[2] = -I * s, m[3] = c; break;
    case FZQ_RY: m[0] = c, m[1] = -s, m[2] = s, m[3] = c; break;
    case FZQ_RZ: m[0] = c - I * s, m[3] = c + I * s; break;
    case FZQ_P: m[3] = FZQ_COS(a) + I * FZQ_SIN(a); break;
    default: break;
    }
}

static inline void fzq_apply1(double complex *psi, int n, int q, const double complex m[4])
{
    const size_t dim = (size_t)1 << n, step = (size_t)1 << q;
    if (m[1] == 0 && m[2] == 0) { /* diagonal: rz, p, z, s, t */
        const double complex d0 = m[0], d1 = m[3];
        for (size_t base = 0; base < dim; base += 2 * step)
            for (size_t j = base; j < base + step; j++) {
                psi[j] *= d0;
                psi[j + step] *= d1;
            }
        return;
    }
    for (size_t base = 0; base < dim; base += 2 * step)
        for (size_t j = base; j < base + step; j++) {
            const double complex a0 = psi[j], a1 = psi[j + step];
            psi[j] = m[0] * a0 + m[1] * a1;
            psi[j + step] = m[2] * a0 + m[3] * a1;
        }
}

static inline void fzq_applycx(double complex *psi, int n, int c, int t)
{
    const size_t dim = (size_t)1 << n, cb = (size_t)1 << c, tb = (size_t)1 << t;
    for (size_t i = 0; i < dim; i++)
        if ((i & cb) && !(i & tb)) {
            const double complex tmp = psi[i];
            psi[i] = psi[i | tb];
            psi[i | tb] = tmp;
        }
}

/* probability that qubit q reads 1 */
static inline double fzq_prob1(const double complex *psi, int n, int q)
{
    const size_t dim = (size_t)1 << n, step = (size_t)1 << q;
    double p = 0;
    for (size_t base = 0; base < dim; base += 2 * step)
        for (size_t j = base + step; j < base + 2 * step; j++)
            p += creal(psi[j]) * creal(psi[j]) + cimag(psi[j]) * cimag(psi[j]);
    return p;
}

/* project qubit q onto `value` (which has probability p > 0) and renormalise */
static inline void fzq_collapse(double complex *psi, int n, int q, int value, double p)
{
    const size_t dim = (size_t)1 << n, bit = (size_t)1 << q;
    const double s = 1.0 / sqrt(p);
    for (size_t i = 0; i < dim; i++) {
        if ((int)((i & bit) != 0) == value)
            psi[i] *= s;
        else
            psi[i] = 0;
    }
}

/* Run the gates of a frozen static circuit from |0...0>. */
static inline void fzq_run(double complex *psi, int n, const fz_qop_t *ops, int nops, const double *slots)
{
    const size_t dim = (size_t)1 << n;
    for (size_t i = 0; i < dim; i++)
        psi[i] = 0;
    psi[0] = 1;
    for (int k = 0; k < nops; k++) {
        const fz_qop_t *o = &ops[k];
        if (o->kind == FZQ_CX) {
            fzq_applycx(psi, n, o->q0, o->q1);
        } else {
            double complex m[4];
            fzq_matrix(o->kind, o->slot >= 0 ? slots[o->slot] : o->angle, m);
            fzq_apply1(psi, n, o->q0, m);
        }
    }
}

#endif
