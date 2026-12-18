# Regression items for 0.3.2, lane winpath (docs/VERIFICATION.md 11.4).
# Sourced by tests/run_tests.sh: ROOT, FUSEC, OUT, ok, bad are provided.
# Linux side: '/' paths behave as before, include and "circuit ... from"
# resolve against the model's directory (not the current directory), and a
# backslash stays an ordinary filename character.

_wp=$OUT/winpath
rm -rf "$_wp"
mkdir -p "$_wp/sub/inc" "$_wp/run"
cp "$ROOT/tests/inc_main.fz" "$ROOT/tests/inc_site.fz" "$_wp/sub/" 2>/dev/null

# 1. a model in a subdirectory, its include resolved against that directory
#    (run from an unrelated current directory)
if (cd "$_wp/run" && "$FUSEC" check ../sub/inc_main.fz) >"$_wp/o1" 2>&1 &&
   (cd "$ROOT/tests" && "$FUSEC" check inc_main.fz) >"$_wp/o1ref" 2>&1 &&
   [ -s "$_wp/o1ref" ]; then
    ok "winpath: include from a model in a subdirectory resolves against its directory"
else
    bad "winpath: include from a model in a subdirectory resolves against its directory"
fi

# 2. a file whose name contains a backslash is an ordinary file on Linux:
#    'include "inc\site.fz"' names the file "inc\site.fz" in the model's
#    directory, not inc/site.fz (which here holds a broken model)
cp "$ROOT/tests/inc_site.fz" "$_wp/sub/inc\\site.fz"
printf 'this is not a model\n' >"$_wp/sub/inc/site.fz"
sed 's|include "inc_site.fz"|include "inc\\site.fz"|' "$ROOT/tests/inc_main.fz" >"$_wp/sub/bs.fz"
if (cd "$_wp/run" && "$FUSEC" check ../sub/bs.fz) >"$_wp/o2" 2>&1 &&
   grep -q 'include "inc\\site.fz"' "$_wp/sub/bs.fz"; then
    ok "winpath: backslash stays an ordinary filename character on Linux"
else
    bad "winpath: backslash stays an ordinary filename character on Linux"
fi
