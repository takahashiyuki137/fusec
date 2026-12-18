/* ports_host.c - port transport for library builds (--lib, wasm32).
 * The host is the other end of every port: it writes an input port's buffer
 * before calling fz_h_tick and reads an output port's buffer afterwards
 * (both are in the buffer directory, role "input port" / "output port").
 * So the transport itself has nothing to move. */
#include "fz_abi.h"

void fz_ports_reset(uint64_t seed) { (void)seed; }

void fz_port_recv(int port, double *dst, uint32_t n) { (void)port, (void)dst, (void)n; }

void fz_port_send_f64(int port, const double *src, uint32_t n) { (void)port, (void)src, (void)n; }

void fz_port_send_bits(int port, const uint64_t *words, uint32_t nbits) { (void)port, (void)words, (void)nbits; }

uint64_t fz_ports_checksum(void) { return 0; }

const char *fz_ports_name(void) { return "host (the host reads and writes the port buffers)"; }

int fz_ports_option(const char *key, const char *value)
{
    (void)key, (void)value;
    return -1;
}
