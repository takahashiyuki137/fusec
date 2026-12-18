#!/bin/sh
# Compare what 'fusec scan' reports for the example files in this directory with the
# expectations written in them:  "# EXPECT: R1 M3" at the end of a line means exactly
# these rules must be reported for that line; a line without the comment must be clean.
#   sh tests/scan/check.sh [path/to/fusec]
DIR=$(cd "$(dirname "$0")" && pwd)
FUSEC=${1:-$DIR/../../fusec}
bad=0
files=0
want_total=0
for f in "$DIR"/*.py; do
    files=$((files + 1))
    awk '{ i = index($0, "# EXPECT:"); if (i) { n = split(substr($0, i + 9), r, " "); for (k = 1; k <= n; k++) print NR, r[k] } }' "$f" | sort >"${TMPDIR:-/tmp}/fz_scan_want.$$"
    "$FUSEC" scan --lang en --brief "$f" 2>&1 | awk -F: -v p="$f" 'index($0, p ":") == 1 { split($3, w, " "); print $2, w[1] }' | sort >"${TMPDIR:-/tmp}/fz_scan_got.$$"
    want_total=$((want_total + $(wc -l <"${TMPDIR:-/tmp}/fz_scan_want.$$")))
    if ! cmp -s "${TMPDIR:-/tmp}/fz_scan_want.$$" "${TMPDIR:-/tmp}/fz_scan_got.$$"; then
        bad=$((bad + 1))
        echo "MISMATCH $(basename "$f")"
        echo "  expected (line rule): $(tr '\n' ';' <"${TMPDIR:-/tmp}/fz_scan_want.$$")"
        echo "  reported (line rule): $(tr '\n' ';' <"${TMPDIR:-/tmp}/fz_scan_got.$$")"
    fi
done
rm -f "${TMPDIR:-/tmp}/fz_scan_want.$$" "${TMPDIR:-/tmp}/fz_scan_got.$$"
echo "scan examples: $files files, $want_total expected findings, $bad file(s) with a difference"
[ $bad -eq 0 ]
