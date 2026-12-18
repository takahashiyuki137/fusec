@echo off
rem msvc_bits.cmd - block hashes of the portable math functions built with MSVC, for tests/math/same_bits.py.
rem
rem What it does: builds tests/math/fzm_bits.c with the Microsoft C compiler twice (cl /O2, and
rem cl /O2 /arch:AVX2) and writes the block hashes of the first N inputs of every function of
rem runtime/fz_math.h, with IEEE subnormal numbers and with subnormal numbers flushed to zero (--ftz),
rem to four files in the current directory: msvc_O2.txt, msvc_O2_ftz.txt, msvc_O2_avx2.txt and
rem msvc_O2_avx2_ftz.txt. It compares nothing itself: copy the files to a machine with the same tree
rem and compare them with the reference there, for example
rem   python3 tests/math/same_bits.py --n N --import msvc_O2.txt msvc-O2 --import msvc_O2_ftz.txt msvc-O2-ftz
rem (same N; the mode of each file is read from its first line).
rem How: cl /std:c11 /O2 /fp:precise, which does not contract a*b+c into a fused multiply-add (fz_math.h
rem needs that, like -ffp-contract=off elsewhere); fzm_bits.c supplies stand-ins for the three GCC
rem built-in functions that fz_math.h uses.
rem Needs: Windows on x64 and MSVC; run it from a Developer Command Prompt for VS (x64), or after
rem vcvars64.bat, in a directory where it may write.
rem
rem   tests\math\msvc_bits.cmd             N = 8388608 (8 blocks of 2^20 inputs per function)
rem   tests\math\msvc_bits.cmd 100663296   the size of same_bits.py --large (96 blocks)
rem
rem Exit status 0 when every build and run succeeded, 1 otherwise.
setlocal
set N=%1
if "%N%"=="" set N=8388608
set SRCDIR=%~dp0
set RT=%~dp0..\..\runtime
where cl >nul 2>nul || (echo msvc bits: FAILED ^(cl not found: run vcvars64.bat first^) & exit /b 1)
cl /nologo /std:c11 /O2 /fp:precise /I "%RT%" "%SRCDIR%fzm_bits.c" /Fefzm_msvc_O2.exe /Fofzm_msvc_O2.obj >msvc_build.log 2>&1 || (type msvc_build.log & echo msvc bits: FAILED ^(build /O2^) & exit /b 1)
cl /nologo /std:c11 /O2 /fp:precise /arch:AVX2 /I "%RT%" "%SRCDIR%fzm_bits.c" /Fefzm_msvc_O2_avx2.exe /Fofzm_msvc_O2_avx2.obj >>msvc_build.log 2>&1 || (type msvc_build.log & echo msvc bits: FAILED ^(build /O2 /arch:AVX2^) & exit /b 1)
.\fzm_msvc_O2.exe hash all %N% >msvc_O2.txt || (echo msvc bits: FAILED ^(run /O2^) & exit /b 1)
.\fzm_msvc_O2.exe --ftz hash all %N% >msvc_O2_ftz.txt || (echo msvc bits: FAILED ^(run /O2 --ftz^) & exit /b 1)
.\fzm_msvc_O2_avx2.exe hash all %N% >msvc_O2_avx2.txt || (echo msvc bits: FAILED ^(run /O2 /arch:AVX2^) & exit /b 1)
.\fzm_msvc_O2_avx2.exe --ftz hash all %N% >msvc_O2_avx2_ftz.txt || (echo msvc bits: FAILED ^(run /O2 /arch:AVX2 --ftz^) & exit /b 1)
echo msvc bits: OK (hashes of %N% inputs per function written to msvc_O2.txt, msvc_O2_ftz.txt, msvc_O2_avx2.txt, msvc_O2_avx2_ftz.txt)
exit /b 0
