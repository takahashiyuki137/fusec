# Verification index

Run all commands from the repository root after building with `make`. The original records are written in Japanese. Section numbers refer to [VERIFICATION.md](../VERIFICATION.md).

| Evidence | Where to look |
| --- | --- |
| Versions, platforms and optional dependencies | §1 and [ENVIRONMENTS.md](../ENVIRONMENTS.md) |
| Test suites and per-library reference comparisons | §§2–3 and §13 |
| Comparison with earlier releases | §5, §13 and [BOUNDARY.md](../BOUNDARY.md) §9 |
| CPU timing, including the pinned-core run and the later scheduler experiment | §6, especially §§6.1, 6.3 and 6.4 |
| GPU distributions, timings and checksum comparisons | §§3.3, 10.1, 10.3–10.5 and 10.8 |
| Scan rules, known misses and evaluation limits | §9, especially §9.8 |
| Boundary checks | [audit.log](audit.log), [audit script](../../tools/audit.sh) and [scope](../BOUNDARY.md) |
| Scan test and two individual findings | [scan.log](scan.log) |
| Additional test run on the original 0.3.2 rev1 source | [test.log](test.log) |

The schedule printed by the model checker in the scan log uses simulated costs supplied in the example. It is not a timing measurement.

The historical CPU and GPU figures are recorded in the original verification document. They are not new hardware measurements from the packaging environment. The tables and summaries in that document are not per-shot GPU traces.

## Additional checks during packaging

The original source archive was unpacked without a Git history. All 152 entries in its original manifest matched. The [source checksums](source.sha256) cover the files in that manifest other than README.md, which was edited for publication.

The [test log](test.log) is the output of `make test` on the original archive in a restricted Linux environment, including the failures and skips. This run had no GPU or optional quantum SDKs. The system-call check in section 17 needs a usable strace. In this environment even tracing a trivial command was denied with `PTRACE_TRACEME: Operation not permitted`. The trace was empty. The test expected one process launch and saw zero. This is not evidence that the system-call test passed. Rerun it on a host that permits tracing.

The [scan log](scan.log) and [audit log](audit.log) are from the public snapshot. Run `sh tests/scan/check.sh` and `make audit` to repeat them. To check file integrity, run `sha256sum -c MANIFEST.sha256` in a clean checkout with LF line endings. The audit script checks specific code and file patterns. The manifest also covers the license and these logs.

The scan examples are included for reproducibility. Their expected findings are part of the tests. Field accuracy on other source code must be evaluated separately.
