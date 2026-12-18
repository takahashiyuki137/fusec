/* fz_host.inc - library harness, included at the end of a program generated
 * with --lib. The host owns the loop and the quantum side:
 *
 *     fz_h_init(seed);
 *     for (k = 0; ...; k++)
 *         while ((s = fz_h_tick(k)) >= 0) {       // tick k needs the shots of sample s
 *             run circuit fz_h_sample_circuit(s) with the slot values at fz_h_slots(s),
 *                 fz_h_sample_shots(s) times, wherever and however the host likes;
 *             write the shots to fz_h_words(s);    // layout of fz_abi.h
 *             fz_h_supply(s);
 *         }
 *
 * fz_h_tick runs the scheduled tasks until it reaches a collect whose shots
 * have not been supplied, returns that sample id, and resumes there on the
 * next call. Slots of every sample submitted so far are already available,
 * so a host may start several samples before supplying the first.
 *
 * Every exported function takes and returns integers or pointers only
 * (plus fz_h_dt), nothing is allocated, nothing is called back. The same
 * source builds as a shared library and as a freestanding wasm32 module.
 * Ports: the host writes input-port buffers before the tick and reads
 * output-port buffers after it (fz_h_buffer_*).
 */
#ifdef FZ_FREESTANDING
#define FZ_EXPORT(n) __attribute__((export_name(#n), visibility("default")))
#else
#define FZ_EXPORT(n) __attribute__((visibility("default")))
#endif

FZ_EXPORT(fz_h_abi) int fz_h_abi(void) { return FZ_ABI_VERSION; }
FZ_EXPORT(fz_h_model) const char *fz_h_model(void) { return FZ_MODEL_NAME; }
FZ_EXPORT(fz_h_math) const char *fz_h_math(void) { return FZ_MATH_NAME; }
FZ_EXPORT(fz_h_dt) double fz_h_dt(void) { return FZ_DT; }

FZ_EXPORT(fz_h_init) void fz_h_init(uint64_t seed)
{
    fz_ports_reset(seed);
    fz_init(seed);
    fz_h_pc = 0;
    for (int i = 0; i <= FZ_NSAMPLE; i++)
        fz_h_ready[i] = fz_h_pending[i] = 0;
}

FZ_EXPORT(fz_h_tick) int fz_h_tick(int64_t k) { return fz_tick_host(k); }
FZ_EXPORT(fz_h_supply) void fz_h_supply(int s)
{
    if (s >= 0 && s < FZ_NSAMPLE)
        fz_h_ready[s] = 1;
}
FZ_EXPORT(fz_h_is_pending) int fz_h_is_pending(int s) { return s >= 0 && s < FZ_NSAMPLE ? fz_h_pending[s] : 0; }

FZ_EXPORT(fz_h_nsample) int fz_h_nsample(void) { return FZ_NSAMPLE; }
FZ_EXPORT(fz_h_sample_circuit) int fz_h_sample_circuit(int s) { return s >= 0 && s < FZ_NSAMPLE ? fz_samples[s].circ : -1; }
FZ_EXPORT(fz_h_sample_shots) int fz_h_sample_shots(int s) { return s >= 0 && s < FZ_NSAMPLE ? fz_samples[s].shots : 0; }
FZ_EXPORT(fz_h_sample_nslots) int fz_h_sample_nslots(int s) { return s >= 0 && s < FZ_NSAMPLE ? fz_samples[s].nslots : 0; }
FZ_EXPORT(fz_h_sample_nwords) int fz_h_sample_nwords(int s) { return s >= 0 && s < FZ_NSAMPLE ? fz_samples[s].nwords : 0; }
FZ_EXPORT(fz_h_slots) const double *fz_h_slots(int s) { return s >= 0 && s < FZ_NSAMPLE ? fz_samples[s].slots : 0; }
FZ_EXPORT(fz_h_words) uint64_t *fz_h_words(int s) { return s >= 0 && s < FZ_NSAMPLE ? fz_samples[s].words : 0; }

FZ_EXPORT(fz_h_ncircuit) int fz_h_ncircuit(void) { return FZ_NCIRC; }
FZ_EXPORT(fz_h_circuit) const fz_circuit_t *fz_h_circuit(int c) { return c >= 0 && c < FZ_NCIRC ? &fz_circuits[c] : 0; }
FZ_EXPORT(fz_h_circuit_nq) int fz_h_circuit_nq(int c) { return c >= 0 && c < FZ_NCIRC ? (int)fz_circuits[c].nq : 0; }
FZ_EXPORT(fz_h_circuit_nc) int fz_h_circuit_nc(int c) { return c >= 0 && c < FZ_NCIRC ? (int)fz_circuits[c].nc : 0; }

FZ_EXPORT(fz_h_nbuffer) int fz_h_nbuffer(void) { return FZ_NBUFFER; }
FZ_EXPORT(fz_h_buffer_name) const char *fz_h_buffer_name(int i) { return i >= 0 && i < FZ_NBUFFER ? fz_buffers[i].name : 0; }
FZ_EXPORT(fz_h_buffer_source) const char *fz_h_buffer_source(int i) { return i >= 0 && i < FZ_NBUFFER ? fz_buffers[i].source_name : 0; }
/* 0 f64, 1 i64, 2 u8, 3 u64, 4 i32 */
FZ_EXPORT(fz_h_buffer_type) int fz_h_buffer_type(int i) { return i >= 0 && i < FZ_NBUFFER ? fz_buffers[i].type : -1; }
FZ_EXPORT(fz_h_buffer_len) int fz_h_buffer_len(int i) { return i >= 0 && i < FZ_NBUFFER ? fz_buffers[i].len : 0; }
FZ_EXPORT(fz_h_buffer_ptr) void *fz_h_buffer_ptr(int i) { return i >= 0 && i < FZ_NBUFFER ? fz_buffers[i].ptr : 0; }

FZ_EXPORT(fz_h_checksum) uint64_t fz_h_checksum(void) { return fz_checksum(); }
FZ_EXPORT(fz_h_record_len) int fz_h_record_len(void) { return FZ_RECORD_LEN; }
FZ_EXPORT(fz_h_record) void fz_h_record(double *dst) { fz_record(dst); }
