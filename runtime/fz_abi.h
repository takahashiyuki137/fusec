/* fz_abi.h - the boundary between generated code and everything outside it.
 *
 * Layer 1 ends here. A backend implements the fz_backend_* functions; a port
 * transport implements the fz_port_* functions. Both are bound at link time,
 * so the tick loop contains direct calls only.
 *
 * What crosses this boundary is logical: named gates on logical qubits,
 * measurements into classical bits, parameter values. Nothing here says how
 * an operation is realised, on which physical qubit, or when.
 *
 * Per tick and per sample statement the generated code makes exactly one
 * submit and one collect. Both have fixed-size arguments:
 *   submit : nslots doubles (the parameter slots of the frozen circuit)
 *   collect: shots * ceil(nc / 64) words; bit c of shot s is
 *            (words[s * W + c / 64] >> (c % 64)) & 1,  W = ceil(nc / 64)
 */
#ifndef FZ_ABI_H
#define FZ_ABI_H

#include <stdint.h>

#define FZ_ABI_VERSION 2

enum {
    FZQ_ID, FZQ_X, FZQ_Y, FZQ_Z, FZQ_H, FZQ_S, FZQ_SDG, FZQ_T, FZQ_TDG,
    FZQ_SX, FZQ_SXDG, FZQ_RX, FZQ_RY, FZQ_RZ, FZQ_P, FZQ_CX,
    FZQ_MEASURE, /* q0 -> classical bit mbit (dynamic circuits only) */
    FZQ_RESET    /* q0 -> |0>            (dynamic circuits only) */
};

/* One operation of a frozen circuit. If slot >= 0 the angle is taken from
 * the per-tick parameter slots, otherwise `angle` is used. If cbit >= 0 the
 * operation runs only in shots where classical bit cbit currently equals
 * cval; that decision belongs to whatever executes the shot. */
typedef struct {
    uint8_t kind;
    uint8_t cval;
    uint16_t q0, q1; /* single-qubit operations use q0; CX: q0 control, q1 target */
    int32_t slot;
    int32_t cbit;
    int32_t mbit;
    double angle;
} fz_qop_t;

#define FZ_CIRC_DYNAMIC 1u /* contains FZQ_MEASURE / FZQ_RESET / conditioned operations */

typedef struct {
    const char *name;
    uint32_t nq, nc, nslots, nops;
    const fz_qop_t *ops;
    const int32_t *meas; /* static circuits: classical bit -> qubit measured after the last gate, -1: reads 0 */
    uint32_t max_shots;
    uint32_t flags;
} fz_circuit_t;

/* --- backend (quantum side) --- */
extern const int fz_backend_abi_version;                                  /* must equal FZ_ABI_VERSION */
int fz_backend_init(const fz_circuit_t *circ, int ncirc, uint64_t seed); /* 0 on success */
void fz_backend_reset(uint64_t seed);
void fz_backend_submit(int circ, const double *slots, uint32_t shots);
void fz_backend_collect(int circ, uint64_t *words);
const char *fz_backend_name(void);
int fz_backend_option(const char *key, const char *value); /* 0 if accepted */

/* --- ports (other classical sites) --- */
/* The generated program describes its ports with this table, so that a
 * transport can lay out its buffers before the loop starts. */
typedef struct {
    const char *name;
    uint8_t out;   /* 0: input port (recv), 1: output port (send) */
    uint8_t bits;  /* 1: sent as packed bits (fz_port_send_bits), else doubles */
    uint32_t n;    /* elements */
} fz_port_info_t;
extern const fz_port_info_t fz_port_table[];
extern const int fz_port_count;

void fz_ports_reset(uint64_t seed);
void fz_port_recv(int port, double *dst, uint32_t n);
void fz_port_send_f64(int port, const double *src, uint32_t n);
void fz_port_send_bits(int port, const uint64_t *words, uint32_t nbits);
uint64_t fz_ports_checksum(void);
int fz_ports_option(const char *key, const char *value); /* 0 if accepted */
const char *fz_ports_name(void);

#endif
