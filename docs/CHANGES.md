# 変更の記録

## 0.3.1 から 0.3.2

0.3.1 で見つけて直していなかった不具合のうち、短い時間で直して確かめられたものだけを直した版である。言語、融合IR、`fz_abi.h`、コマンドとオプションは変えていない。直していないものは docs/VERIFICATION.md 13章にまとめた。

直したもの（それぞれ tests/regress032_*.sh に回帰の項目がある。テスト一式の18節）：

- OpenQASM 3 の書き出し（src/export.c）：条件を `if (c[k])`／`if (!c[k])` と書く。0.3.1 までの `if (c[k] == v)` は qiskit.qasm3.loads が読めなかった。syndrome_feedback の書き出しを qiskit.qasm3.loads で読み、Aer の結果が `fusec probs` と合うことを確かめた（入力2組、20万ショット、ずれの最大 2.05 標準誤差）。
- CUDA-Q の書き出し（src/export.c）：Python の予約語、カーネルの中で使う名前（ry、x、h、reset、mz、bool など）、`c` と数字の名前を回路名にすると、書き出しをエラーにする（終了コード 1）。0.3.1 は壊れたファイルを書いて終了コード 0 だった。
- 回路の `if`（src/circ.c）：本体か else の部分で条件のビット自身へ測定する回路を、`fusec check` と `build` がエラーにする。fusec は条件を文ごとに読み直すので、OpenQASM 3（条件を1回だけ評価する）と結果が違っていた。1回だけ評価する意味の実装はしていない。
- fanout ポート（runtime/ports_fanout.c）：書き手がファイルを開くとき、奇数のまま残った通番を偶数に戻す。殺された書き手が残したファイルで、読み手が書き込み途中の複写を受け入れることがあった。
- 可搬な数学関数（runtime/fz_math.h と tools/fz_math.py）：log10 の定数 FZM_INV_LN10 を 1/ln 10 に最も近い倍精度数にした（log10(10) が 1 になる）。sin・tan・sinh・tanh・expm1 が −0 に −0 を返す。pow(1, y) は NaN を含むどの y でも 1、pow(x, ±inf) は C99 の附属書 F のとおり。make test の設定で、附属書 F と違う特殊な入力は 52 個から 28 個になった。
- scan（src/scan.c）：括弧で囲んだデコレータ `@(cudaq.kernel)`（F7）と、テンプレート文字列の接頭辞 t・rt・tr（F4）を認識する。
- Windows でのパス（src/parse.c）：`_WIN32` でコンパイルしたとき、include と `circuit ... from` のパスで `\` も区切りとして扱い、ドライブ文字と UNC のパスを絶対パスとして扱う。Linux での動作は変えていない（`\` は普通の文字のまま）。Windows の実機では確かめていない。

出力が変わるもの：`fusec export --format qasm3` の条件の行。条件の無い回路と、ほかのコマンドの出力（emit、ir、check）は、版の文字列を除いて 0.3.1 と同じ（docs/VERIFICATION.md 13章）。`--math portable` の生成プログラムは、上の数学関数の結果が変わる分だけ値が変わりうる。

## 0.3.0 から 0.3.1

0.3.0 で見つかった誤りを1つ直し、0.3.0 で確かめていなかったことのいくつかを確かめた版である。コンパイラの機能は加えていない（CUDA-Q のシミュレータを量子側にする接続例 bridges/cudaq_sampler.py と、検証・計測のためのスクリプトを加えた）。確かめた結果は docs/VERIFICATION.md（2〜5章・6.4節・7章・9.8節・9.9節・10〜12章）にある。

直したもの：

- `fusec ir`（テキストの一覧）：loop ブロックの無いファイル（include で読ませる側のファイル。例：tests/inc_site.fz）に使うと、異常終了した。src/dump.c が、loop ブロックの無いモデルでは作られない IR を参照していた。0.3.1 では定数と回路を一覧し、`no loop block: nothing to schedule or generate` と書いて終了コード 0 で終わる。`ir --json` と `emit` がこのファイルをエラーにする動作は変えていない。ファズのコマンドを9つに広げて見つかった（docs/VERIFICATION.md 4章）。
- 版数の文字列（src/model.h）。src/ の変更はこの2つだけである。0.3.0 と 0.3.1 のコンパイラに同じ 19 モデル × 6 通り（emit、emit --lib、emit --lib --math portable、ir、ir --json、check）を与えると、114 個の出力のうち 113 個が版数の文字列を除いて一致した。違ったのは inc_site の `ir` だけで、上の修正による（docs/VERIFICATION.md 5章）。
- runtime/fz_math.h：先頭のコメントだけを直した（精度を実測値に替え、NaN の符号と非正規化数を0にする場合の例外を書き加えた）。コードは変えていない。

テスト一式（tests/run_tests.sh、tests/fuzz.py）の変更：

- 1節に回帰の項目を1つ加えた（loop ブロックの無いファイルに対する `fusec ir`）。
- 5節で tests/math の2つのスクリプトを小さな大きさで実行する（構成をまたいで同じビットか、正確な値との誤差）。
- 17節は、Python 3.12 以降なら tests/scan/syntax_py312.py も実行し、実行した数を「何本中何本」の形で出す。
- 項目数は 92 から 95 になった。
- tests/fuzz.py がコンパイラに与えるコマンドを6つから9つにした（`ir --allow-over-budget`、`probs`、`emit --lib --math portable --allow-over-budget` を加えた）。

加えたテストとスクリプト：

- tests/gpu/：GPU を使う確認。make test からは呼ばない。GPU のある機械で手で実行する。
  - translation_check.py：fusec 自身の変換検証の上限を超える回路で、最適化の前後を CUDA-Q（GPU、倍精度）で比べる。
  - mps_accuracy.py、mps_probe.c、mps_timing.py：行列積状態バックエンドが重みを捨てたときの精度と時間。
  - fanout_gpu.fz、fanout_gpu_reader.py、fanout_gpu_check.py、fanout_gpu_timing.py：fanout ポートを読み、GPU（CuPy）で計算する読み手と、その確認・時間の測定。
  - bridge_cudaq_check.py、bridge_timing.py：CUDA-Q を量子側にした接続例の確認と時間の測定。
- tests/math/：可搬な数学関数の確認。same_bits.py（構成をまたいで同じビットか）、accuracy.py（mpmath で求めた正確な値との誤差）、edge_tables.py、fzm_bits.c、msvc_bits.cmd（MSVC 用）。
- tests/windows/：Windows ネイティブ（MSVC）での確認。run_windows.ps1、windows_check.py と、compat/（ディレクトリ関数の代わり、回路を含むモデルを拒否する src/circ.c の代わり、GCC の拡張を補うヘッダ）。src/ と runtime/ は変えずに使う。
- tests/scan/：Python 3.12〜3.14 の文法の中にループを置いた例題 syntax_py312.py・syntax_py313.py・syntax_py314.py。例題は 27 本から 30 本に、期待は 62 件から 75 件に、検出のあるべきファイルは 22 から 25 になった。
- tests/crosscheck/：
  - brian_check.py に --config（ref、hh、plast、all）、--seed、--set、--tol、--detail、--keep、--list を加え、構成を2つ加えた（brian_hh.fz：Hodgkin-Huxley 型、brian_plast.fz：AdEx と可塑性）。ランダム結合は fusec が選んだ対を Brian2 に渡すので、結合の規則そのものは比べていない。
  - qiskit_check.py に --device CPU|GPU、--precision、--aer-statevector を加えた。
  - cudaq_check.py に --target、--target-option、--static-only を加えた。--shots が 222 以下のとき分散の計算で止まることがあったのを直した（既定の 4,000 ショットでは起きない）。
  - cudaq_wide.py：10〜20 量子ビットの静的回路で、CUDA-Q の状態を `fusec probs` と Qiskit と比べる。単精度の実行先（GPU があるときの既定）では許容値が 1e-4 と緩く、小さな位相の誤り（約 0.02 rad まで）を見逃す。倍精度の実行先で使うこと。
  - オプションを付けなければ、変更した3つのスクリプトは 0.3.0 と同じ確認をする（brian_check.py と qiskit_check.py は出力も1バイトも違わない。cudaq_check.py は結果の行に実行先が加わった）。
- bridges/cudaq_sampler.py：ライブラリ形式のモデルの量子側を CUDA-Q（qpp-cpu または nvidia）にする接続例。bridges/qiskit_sampler.py には実行先の指定（device='CPU' または 'GPU'）を加えた。既定の動作は変わらない。
- bench/scan_measure_gpu.py（scan の GPU の規則 T1・T2・M2 が実際に時間を変えるか。CuPy と PyTorch）、bench/gpu_roundtrip.py（ホストと GPU の1往復の時間）、bench/rt_probe.c（環境が CPU を奪う時間）。

文書の訂正（0.3.0 の文書のうち、実測と合わなかった記述、強すぎた記述）：

- README の「C11 だけで書かれており」：C11 では任意の機能である複素数型と、POSIX を使う。MSVC の `/std:c11` では src/circ.c と src/scan.c がコンパイルできない。
- README の「GPU を使う検証は1つも行っていない」：0.3.1 で行った。GPU 向けのコードを生成しないことは変わらない。
- SPEC 4.6、USAGE 5章、ENVIRONMENTS 4.4・5.1 の「可搬な数学関数なら、どのコンパイラ・CPU・Cライブラリでも（別の機械でも）同じ値」：確かめた範囲と、3つの例外（NaN の符号、非正規化数を0にする設定での pow の境目、定数の畳み込み）を書いた。
- SPEC 4.6 の精度（exp・log 1 ULP … pow 101 ULP）：mpmath で求めた正確な値との誤差の実測値に替えた。pow の 101 ULP は y が −4〜4 の範囲でだけ成り立つ。log と glibc の差は 2 ULP だった。
- SPEC 4.6 の「|x| > 1.6e6 では sin・cos・tan の精度が落ちる」：[−1, 1] の外の値、inf、NaN を返すことがある。
- SPEC 5章の「乱数で選んだ入力4組で変換を検証する」：動的回路では3組である。
- ENVIRONMENTS 1章の「共有ライブラリは C11 コンパイラだけで作れる」：gcc と clang についての話である。MSVC では GCC の組み込み関数を補うヘッダが要る。
- ENVIRONMENTS 3章の「GPU を使う構成すべて（7章）」：その章は無い。GPU は 4.5 節。
- USAGE 8.1 の「書き出した OpenQASM 3 は qiskit.qasm3.loads で読める」：条件付きの操作を含む回路は読めない（下の既知の問題）。
- SCAN.md 3.3 の「GPU のライブラリは処理を積んだ時点で戻る」と、その例（cp.linalg.svd）：CuPy の svd は、それまでに積まれた処理を呼び出しの中で待ち、時間のほとんどを呼び出しの中で使う。戻った時点で装置に処理は残っていたが、同期しない時計との差は小さかった（1000×1000 で 411 ms と 418 ms）。PyTorch の svd は装置の処理が終わってから戻った。処理を積んだだけで戻るのは、行列積などの呼び出しである。
- VERIFICATION の冒頭の「最後の章に、確かめていないことをまとめてある」：その章（8章）は最後の章ではない。

見つかったが、0.3.1 では直していない問題（どれも該当する文書に書いた）：

- 可搬な数学関数（docs/SPEC.md 4.6、docs/VERIFICATION.md 12章）
  - log10 の定数 FZM_INV_LN10 が1単位小さい。log10(10) が 0.9999999999999999 になる。
  - sinh・cosh が 709.78 < |x| ≦ 約 710.48 で inf を返す（正確な値は有限）。
  - sin・cos・tan が |x| > 1.6e6 で [−1, 1] の外の値、inf、NaN を返すことがある。
  - pow：負の整数の指数で、正確な値が非正規化数のときに 0 を返す。誤差は、指数が大きいと 1,572 ULP に達する。
  - 特殊な値で C99 の附属書 F と違う結果がある（tests/math/accuracy.py の既定の 150,000 入力で 53 個。make test の設定 `--n 20000` では 52 個。差は同じ違いを2回数えたもので、種類は 24）。
- x86-64 と AArch64 の境目
  - 不正な演算でできる NaN の符号が違う。状態に NaN が入ると、最終状態のチェックサムが違う。
  - 非正規化数を0にする設定（生成プログラムの既定）では、丸めるとちょうど 2^-1022 になる pow の結果が、x86-64 では 2^-1022、AArch64 では 0 になる（逆数側では 2^1022 と inf）。この pow を使うモデルのチェックサムも違った。`--no-ftz` では一致する。
- 定数の畳み込み：`--math portable` でも、定数だけの数学関数の呼び出しは、コンパイル時に fusec を動かす機械の libm で計算される（src/expr.c）。
- Windows のネイティブ環境（docs/VERIFICATION.md 11章）：src/circ.c（複素数型）と src/scan.c（dirent.h。日本語の文字列のため `/utf-8` も要る）を MSVC でコンパイルできない。`fusec build` は gcc 形式のオプションを渡す。単独で動くプログラムは cl でコンパイルできない（CLOCK_MONOTONIC、sched.h）。実行時のヘッダは GCC の組み込み関数と属性を使う。`\` で書いたパスでは include の基準が現在のディレクトリになり、ドライブ文字から始まるパスは相対パスとして扱われる。scan に `\` で終わるディレクトリを渡すと、報告のパスの書き方が Linux と違う。NORETURN が gcc・clang でしか効かないので、cl では警告 C4715・C4701 が出る（ほかに C4996）。
- scan と新しい Python の文法（docs/SCAN.md 6章の F1〜F8）。
- scan の値の種類の追跡（docs/SCAN.md 6章）：CuPy の配列が入っていた名前に NumPy の配列や PyTorch のテンソルを入れ直しても CuPy として扱い、T1 を「確定」で出す。モジュールの階層の名前の種類が、同じ名前の関数の引数やローカル変数に移る。演算子（`@`、`*`）や nn.Module の呼び出しで書いた GPU の処理は、M2 の対象にならない。種類の分からない値との二項演算のあとの複写（T1）と、`.get()` の結果を装置へ戻す転送（T2）も見逃す。
- 回路の `if`：条件を、本体と else の部分の文ごとに読み直す。本体の中で条件のビット自身へ測定すると、条件を1回だけ評価する OpenQASM 3 と結果が違う。前後の回路を同じ解釈で比べるので、fusec の変換検証はこれを見つけない（docs/SPEC.md 3.5）。
- OpenQASM 3 の書き出しは、条件を `if (c[k] == v)`（v は 0 か 1）の形で書く。qiskit.qasm3.loads はこの形を受け付けない（`== true` の形なら読める）。
- CUDA-Q の書き出しは、回路名をそのままカーネルの Python の関数名にする。Python の予約語や、カーネルの中で呼ぶ関数の名前（ry、x、h、reset、mz、bool など）を回路名にすると、書き出したファイルを import できないか、CUDA-Q がコンパイルできない。そのとき `fusec check` と `fusec export` は終了コード 0 を返す。bridges/cudaq_sampler.py はそのような回路を、理由を示して拒否する。
- fanout ポート：書き手が通番の2回の書き込みのあいだで止められる（SIGKILL で確認）と、通番が奇数のまま残る。同じファイルで次に実行すると偶奇が逆になり、読み手が書き込み途中の複写を整合と判定する。書き手自身の結果は変わらない。実行前にファイルを消せば起きない（docs/SPEC.md 8.5）。

変えていないもの：

- `.fz` の言語、融合IR、`fz_abi.h`、生成コード、実行時（runtime/fz_math.h のコメントを除く）、コマンドとオプション（上の `fusec ir` を除く）。したがって 0.3.0 で作ったモデル、バックエンド、記録ファイルはそのまま使える。

入れなかったもの：

- GPU 向けコードの生成。0.3.1 では GPU を検証に使ったが、生成は加えていない。
- 第二層に関するもの。何も作っておらず、その代わりになるものも作っていない。
- 上に挙げた既知の問題の修正。

## 0.2.0 から 0.3.0

加えたものは1つだけである。

- `fusec scan`：既存の Python コード（Qiskit、CUDA-Q、Brian2、CuPy、PyTorch）を読み、ループの中で繰り返される往復（R）、ホストと装置のあいだの転送（T）、計測区間の漏れ（M）を報告する。読むだけで、実行も import も通信もしない。コンパイラ本体（C）の一部で、Python もライブラリも要らない。規則は 17 個、水準は 確定／要確認／参考 の3つ、報告は日本語と英語、`--json` あり。docs/SCAN.md。
- それに伴うもの：例題 27 本と照合スクリプト（tests/scan/）、テスト一式の 17 節、壊した入力による確認（tests/fuzz_scan.py）、実測スクリプト（bench/scan_measure.py）、監査の G 節と許可リストの6行（docs/BOUNDARY.md 5章・10章）。

変えていないもの：

- `.fz` の言語、融合IR、`fz_abi.h`、生成コード、実行時、既存のコマンドとオプション。0.2.0 と 0.3.0 で、19 モデル × 6 通りの出力（emit、emit --lib、emit --lib --math portable、ir、ir --json、check）が、版数の文字列を除いて一致することを確かめた。
- したがって 0.2.0 で作ったモデル、バックエンド、記録ファイルはそのまま使える。

入れなかったもの：

- scan による自動の書き換え。報告するだけで、ファイルには触れない。
- 複数ファイルをまたぐ解析、Jupyter ノートブックの直接の読み込み。
- 特定の事業者のサービスに固有の名前の認識（境界の監査 A に反するため）。

# 0.1.0 から 0.2.0

## 取り除いたもの（境界の整理）

- 回路を rz・sx・cx へ書き換える変換とその検証、`target` ブロック、結合の記述と検査、物理量子ビットの記法（`$n`）、`--no-lower`。オプションで無効にするのではなく、コードを削除した。書くとエラーになる。
- 理由と、機械的な確認方法は docs/BOUNDARY.md。

0.1.0 のモデルを移すには、`target` ブロックを消すだけでよい（`circuit 名前 on サイト名` はそのまま）。回路を書き換えない設定で動かしていたモデルは、同じ種で 0.1.0 と同じ最終状態になる（同梱の例すべてで確認）。

## 構造の変更

- 融合IR（fzir 1）を明示的な段にした。Cはこの IR から生成する。JSON で書き出せる（`fusec ir --json`、docs/IR.md）。
- IR だけを読む独立の実行器（tools/fzir_run.py）を加えた。コンパイル済みプログラムとビット単位で照合できる。
- 外部境界 `fz_abi.h` を版 2 にした。操作に測定・reset・条件の欄、回路に flags、バックエンドに版番号、ポートに一覧表と名前・オプションの関数が加わった。0.1.0 用に書いたバックエンドは、`fz_backend_abi_version` の定義と操作の初期化子の欄を合わせる必要がある。

## 加えたもの

言語：

- 動的回路：回路途中の測定、`reset`、古典ビット1個を条件とする操作（`if` / `else`）
- シナプスの遅延（`delay`、`delay_post`）
- 雑音項 `xi`（加法的、Euler–Maruyama）
- ループ内の乱数 `rand()`・`randn()`（状態を持たない方式）
- `lastspike` の初期値を Brian2 と同じ −10000 秒に
- 生成構文 `for 変数 in [a:b] { ... }` と名前の合成 `@`（層数などを定数1つに）
- 1ティックに複数の sample 文（同じ回路を複数回でもよい）

コマンド：

- `fusec export`（OpenQASM 3、CUDA-Q カーネル）
- `fusec ir --json`
- `fusec probs` が動的回路の結果分布も厳密に計算する
- `--lib`、`--target wasm32`、`--math portable`、`--ports`、`--no-opt`
- 生成プログラムの `--record`、`--describe`

実行時：

- バックエンド mps（行列積状態。80量子ビットの例を厳密に計算できる）、replay（記録の再生、外部の測定記録の流し込み）
- sim・mps の動的回路対応
- ポート fanout（読み手の数と状態に依存しない書き込み）
- ライブラリ形式（ホストがループと量子側を持つ）、Python からの駆動（tools/fz_host.py、tools/fz_wasm.py）、Qiskit のシミュレータを量子側にする例（bridges/）
- 可搬な数学関数（機械をまたいでビット単位で同じ結果）

例：

- deep_layers（層数を定数に）、vqe_spsa・phase_lock・syndrome_feedback（ニューロンを含まない3例）

検証：

- 監査スクリプト tools/audit.sh
- CUDA-Q との突き合わせ、Qiskit との突き合わせの拡張（動的回路、書き出しの往復）、Brian2 との突き合わせの拡張（遅延、lastspike）
- 生成コードを sanitizers の下で走らせるファズ
- AArch64（エミュレーション）と wasm32 での一致確認
- 同じループを Brian2 + Qiskit で書いた場合との比較（bench/）

## 入れなかったもの

- GPU 向けコードの生成。確認できる GPU が無く、動かしていないコードを入れることになるため見送った。GPU 側との接点は fanout ポートである。
- マルチスレッド実行、複数サイトそれぞれの実行体の生成
- シナプスごとに異なる遅延、乗法的雑音
- 入力ポートの値の記録
