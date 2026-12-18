# Fusec Layer 1 · 0.3.2

**Find round trips in hybrid quantum–classical Python workflows, then test which ones can be removed without changing the next circuit instruction.**

`fusec scan` reads Python source without running it. It flags repeated calls, data transfers and incomplete timing measurements. It distinguishes independent submissions from loops that need a previous measurement. A separate compiler takes an explicit `.fz` model and compiles state updates, a supported subset of dynamic quantum circuits and their feedback loop into one C program. The scan does not automatically translate Python.

This snapshot contains the device-independent first layer. GPU results below use external simulators or GPU libraries. Fusec does not emit GPU code. **No physical QPU was connected. Layer 2, device control and real-time guarantees are outside this release.**

[License](LICENSE) · [Verification records](docs/VERIFICATION.md) · [Boundary audit](docs/results/audit.log) · [Scan results](docs/results/scan.log) · [Environment details](docs/ENVIRONMENTS.md) · [SHA-256 manifest](MANIFEST.sha256)

## Try it on a CPU

On Linux with a C11 compiler, Make, POSIX utilities and libm, run these commands from the repository root. No QPU account or Python installation is needed for these checks.

```sh
sha256sum -c MANIFEST.sha256
make
./fusec check examples/closed_loop.fz
sh tests/scan/check.sh
make audit
```

Compare two loop shapes. Exit code 2 means that the scan found something to review.

```sh
./fusec scan --lang en tests/scan/sweep.py
./fusec scan --lang en tests/scan/closed_loop.py
```

The first example repeats independent work. In the second, each result determines the next step, so batching would change the experiment. See [the rules and limitations](docs/SCAN.md).

## What was measured

| Version | Test conditions | Observed result |
| --- | --- | --- |
| 0.3.2 | Bundled Python scan cases | 30 files, all 75 expected findings matched. This measures regression coverage on those files, not accuracy on arbitrary programs. |
| 0.3.2 | Outputs compared with 0.3.1 | 19 models × 6 commands. All 114 outputs matched apart from version strings. The export command was excluded. See §13 of the verification records. |
| 0.3.1 | CUDA-Q nvidia simulator on one RTX 3060 (12 GB), WSL2, fp32 and fp64 | 16 circuits including 8 dynamic circuits, 4,000 shots each. The distribution checks passed on this target. See §3.3 for discrepancies on other targets. |
| 0.3.1 | Qiskit Aer GPU on the same RTX 3060 | All 920 circuit executions reported GPU use. The final checksums of both examples matched the CPU results (§10.3). |
| 0.3.1 | 9-qubit CPU simulation on an isolated WSL2 vCPU with SCHED_FIFO | Median 8.57 µs, maximum 522 µs, zero ticks over 1 ms in 5 million. Without SCHED_FIFO, one tick in a million exceeded 1 ms (§6.4). |
| 0.3.0 | Original environment A | 92 tests passed. See §§2–3 for Brian2, Qiskit and CUDA-Q comparisons. |
| 0.2.0 | 9-qubit, 3-shot CPU simulation | Median 12.8 µs in environment A and 8.2 µs in D. In D, zero of 1 million ticks on a pinned core exceeded 1 ms (§§6.1–6.3). |

The GPU and historical CPU entries summarize the original [experiment records](docs/VERIFICATION.md). For example, timing one CuPy matrix multiplication before synchronization gave a median of 0.172 ms, versus 17.021 ms when waiting for completion. Both timings refer to the same work (§10.1).

For the original 0.3.2 suite, 112 of 113 tests passed. The manifest check failed before the manifest was regenerated. The subsequent boundary audit passed 21/21 (§13). The [additional CPU-only rerun](docs/results/test.log) in a restricted environment recorded 102 passed, 9 skipped and 1 failed. The tracing utility was installed but could not trace a process, leaving the scan system-call check inconclusive. [Reproduction notes](docs/results/README.md) explain the difference. The [current audit](docs/results/audit.log) is a separate mechanical check.

## Integrity and license

- Apache License 2.0 ([full text](LICENSE)). Copyright 2026 takahashiyuki137.
- Original source archive, before the packaging changes — `fusec-layer1-0.3.2-rev1.zip`, SHA-256 `5cbeefaf8f7bdf664bf258800ac15d11f220bc988fd545ae8b08f0f6bc97727e`.
- Unchanged implementation and tests — [source checksums](docs/results/source.sha256), SHA-256 `f81b26c5e73d8b174b9dc00144e0e62e65ba40ee68c28cfa72804395acf93453` for the checksum file. To verify it, run `sha256sum docs/results/source.sha256`, then `sha256sum -c docs/results/source.sha256` in the repository root.
- The [full manifest](MANIFEST.sha256) covers every distributed file except the manifest itself. GitHub-generated ZIP downloads have their own archive hashes.

## 日本語版

公開版は、装置非依存の第一層だけを収録しています。原本の実装とテストをそのまま収録し、公開用の説明、ライセンス、改行設定、再検証ログを加え、配布ファイルのハッシュ一覧を更新しました。GPUの結果は0.3.1で外部シミュレータなどを使った測定です。量子実機との往復、実時間の保証、第二層は対象外です。


状態を持つ古典カーネル（スパイキングニューロンの方程式を Brian2 の記法で、またはベクトル文で）、量子回路（OpenQASM 3 のサブセット。動的回路を含む）、1ティックごとのハイブリッドループを、融合IRを経て1つのCプログラムにするコンパイラ。C11（C11 では任意の機能である複素数型を含む）と POSIX で書かれており、外部ライブラリは要らない（libm のみ）。生成コードが取り込む実行時のヘッダは GCC の組み込み関数を使う。確かめたのは Linux の gcc と clang で、Windows の cl ではそのままではビルドできない（docs/VERIFICATION.md 11章）。

0.3.0 で、単独で使える小さな機能を1つ加えた。`fusec scan` は、すでにある Python のコード（Qiskit、CUDA-Q、Brian2、CuPy、PyTorch）を読んで、ループの中のホスト往復・転送・計測漏れだけを報告する。読むだけで、実行も通信もしない（docs/SCAN.md）。`.fz` のモデルを書かなくても使える。それ以外は 0.2.0 と同じである。

0.3.1 はコンパイラの機能を加えていない（加えたのは、CUDA-Q のシミュレータを量子側にする接続例と、検証・計測のためのスクリプトである）。0.3.0 で見つかったコンパイラの誤り1件（loop ブロックの無いファイルに `fusec ir` を使うと異常終了する）を直し、0.3.0 で検証していなかったことのうち、実際の量子装置と第二層を除くいくつか（GPU、隔離した CPU での時間、Windows、可搬な数学関数の大規模な確認、scan の精度）を確かめた。コンパイラの出力（生成コード、IR、報告）は、直した1か所を除いて 0.3.0 と同じである（docs/CHANGES.md）。

0.3.2 は、0.3.1 で見つけて直していなかった不具合のうち、短い時間で直して確かめられたもの（OpenQASM 3 の書き出しの条件の形、CUDA-Q の書き出しの回路名、条件のビットへ書く if、fanout ポートの通番、可搬な数学関数の一部、scan の F4・F7、Windows でのパスの区切り）を直した版である。残りは docs/VERIFICATION.md 13章にまとめた。

第一層として、装置に依存しない部分だけを含む。実在の装置・施設に関する情報と、その制御は入っていない。0.1.0 に一部混ざっていた装置寄りの処理は 0.2.0 で削除した（docs/BOUNDARY.md）。例題の数値はすべて仮の値である。

## 現在の状態（0.3.2）

- 装置に依存しない第一層の試作としては動いている。神経モデルと動的量子回路を、1つのCプログラムに事前に融合できる。
- テスト一式は 113 項目のうち 112 項目に合格した。失敗した1項目は、マニフェストを作り直す前に走らせた境界の監査で、作り直したあとは 21 項目すべて合格（環境E、0.3.2）。
- Brian2・Qiskit・CUDA-Q のシミュレータとの突き合わせを通る。0.3.1 では GPU 上のシミュレータ（CUDA-Q の nvidia ターゲット、Qiskit Aer の GPU 版）でも通った（docs/VERIFICATION.md 3章・10章）。fusec 自身は GPU 向けのコードを生成しない。
- CPU 上のシミュレータ込みの閉ループ（9量子ビット）は、0.3.0 までの測定で1ティック中央値 8〜13 µs（環境A・D）、コアを固定した環境Dでは100万ティックで 1 ms 超過 0 回だった（隔離していない共有の環境Aでは、ほかの例でまれに 1 ms を超えた）。0.3.1 では環境E（Windows 上の WSL2）の隔離した vCPU で SCHED_FIFO を使い、500万ティックで中央値 8.57 µs、最長 522 µs、1 ms 超過 0 回だった。SCHED_FIFO を使わないと、隔離した vCPU でも100万ティックに1回 1 ms を超えた。WSL2 の上の測定であって、保証ではない（下の「時間（0.3.1、環境E）」）。
- 既存の Python コードの往復を見つける機能（`fusec scan`）が付いている。開発に使っていない公開コードで測ると、適合率 98%、再現率 53%（候補のパターンに合うループの中での値。母集団への重み付けでは 43%。正解は AI が付けたもので、人が付けたものではない。docs/VERIFICATION.md 9.8）。
- 対応しているのは、Brian2・Qiskit・CUDA-Q それぞれの機能の一部だけである（docs/SPEC.md 3章・9章）。
- WSL2 での時間は測定であり、保証ではない。ハイパーバイザが vCPU を止める時間は、ゲストの中からは消せない（時計を読むだけのプログラムが最長 28.5 ms 止められた）。
- 実際の量子装置、第二層、実時間の保証は検証していない。実際の量子装置には一度も接続していない。第二層については何もしていない（その代わりになるものも作っていない）。
- したがって、「実機で1msの閉ループが成り立つ」ことはまだ示せていない。

## すぐ試す

```
make
make test
./fusec check examples/closed_loop.fz
./fusec build examples/closed_loop.fz -o build/closed_loop
./build/closed_loop --ticks 2000 --guard
./fusec scan --lang ja tests/scan/sweep.py      # 既存の Python コードを調べる（Python は要らない）
```

## この版でできること

- 方程式を積分法ごとの更新式に直し、定数を畳み込み、直線的なCコードにする。シナプスの遅延、雑音項、ループ内の乱数に対応。
- 回路を展開・局所最適化して凍結する。ティックごとに変わるのはパラメータスロットの値だけ。回路途中の測定、reset、測定結果を条件とする操作（動的回路）を扱う。最適化の前後が同じであることをコンパイル時に数値で確かめる。
- ループの各文を、仮の遅延モデルの下でスケジュールする。遠隔サイトの結果を待つ間にできる処理を待ち時間の下へ動かし、1ティックが予算に収まるかを判定する。収まらなければコードを生成しない。
- 生成するティック関数は、メモリ確保・システムコール・ロック・関数ポインタを使わない。システムコールが無いことは実行時オプション `--guard` で確かめられる。
- 既存の環境とつながる：Qiskit の qasm3 出力を読む／OpenQASM 3 と CUDA-Q カーネルとして書き出す／古典側だけをライブラリにして Python から駆動し、量子側は手元の手段に任せる／記録した測定列を流し込んで古典側を再生する。
- 参照用のシミュレータが2つ付く：状態ベクトル（26量子ビットまで）と行列積状態（もつれの小さい回路なら数十〜数百量子ビット）。
- 可搬な数学関数でビルドすると、別のコンパイラ・別のCPUアーキテクチャ・WebAssembly で、最終状態がビット単位で一致する。例外は、状態に NaN が入る場合と、非正規化数を0にする既定の設定で pow の結果が非正規化数の境目に来る場合と、機械ごとに C を生成した場合（定数だけの数学関数の呼び出しを、fusec を動かす機械の libm で畳み込むため）である（docs/SPEC.md 4.6）。
- 他の古典サイト（GPU 群など）への出力を、読み手の数や状態がティックに影響しない形で配る（fanout ポート）。
- 既存の Python コードを読み、ループの中の往復・転送・計測漏れを報告する（`fusec scan`。0.3.0 で追加）。

## fusec scan（0.3.0 で加えた単機能の部品）

融合コンパイラ全体を使わなくても、これだけで役に立つように作ってある。

- 入力：Qiskit、CUDA-Q、Brian2、CuPy、PyTorch を使う既存の `.py`。ファイルでもディレクトリでもよい。
- すること：1種類の問題だけを探す。ループが繰り返すホスト往復（R）、ループの中のホストと GPU のあいだの複写（T）、計測区間がその数値として読まれるはずの処理を含んでいないこと（M）。規則は 17 個。
- しないこと：ファイルの実行、import、書き換え、通信。Python も各ライブラリも要らない。ネットワークから切り離した環境でそのまま動く。
- 往復は「まとめられるもの」と「まとめられないもの」に分けて報告する。反復どうしが結果に依存していなければ R1（1回の投入にできる）、結果が次の入力を決めていれば R1F（閉ループ。書き方では消えない）。閉ループを一律に無駄とは言わない。
- 水準は 確定／要確認／参考 の3つ。名前からの推定や、中身を追えない呼び出しについての仮定に頼った検出は「確定」にしない。何を仮定したかは報告に書く。
- 静的な解析で、1ファイルの中しか見ない。見逃しも誤検出もある。「検出なし」は「問題なし」の証拠にならない（docs/SCAN.md 6章）。開発に使っていないコードで測った適合率は 98%、再現率は 53% だった（docs/SCAN.md 9章）。
- 「計測漏れ」は、時間の計測区間の漏れ（投入だけを測っている、GPU を同期せずに止めている、反復ごとの準備が区間の外にある、など）の意味で実装した。量子測定の書き忘れは対象にしていない。

報告されたパターンが実際に時間を変えることは、作成環境で測ってある（bench/scan_measure.py。量子側はどれも CPU 上のシミュレータ）。

- 40 点の掃引：1点ごとに回路の変換と投入を行う書き方 3,620 ms、変換を1回にして1点ごとに投入 36 ms、1回の投入にまとめると 13〜18 ms。
- 22量子ビットの回路1回：投入と結果の取得を両方含めて測ると 43.5 ms、投入の直後に止めると 0.14 ms（M1）、シミュレータ自身が報告する時間は 37.4 ms（M6）。
- 2量子ビットの閉ループ：ループから見た1ステップは 810 µs、同じ実行をシミュレータが報告する時間は 263 µs。
- CUDA-Q の同じ掃引：1点ごとに呼ぶと 10.8 ms、値のリストを渡して1回で呼ぶと 5.6 ms。

これらは 2 vCPU の仮想マシン1台（環境A）での値である。GPU に関する規則（T1、T2、M2）は、0.3.1 で環境Eの GPU で測った（bench/scan_measure_gpu.py。CuPy は WSL2 の中、PyTorch は Windows）。

- 報告された形は、多くの場合に勧める形より遅かった。1,048,576 要素の配列を毎反復ホストへ複写する形は、ループの中で複写しない形と比べて、CuPy で 7.44 倍、PyTorch で 5.92 倍の時間がかかった。
- ただし、いつもではない。1,024 要素の総和を毎反復取り出す形は PyTorch で 0.97 倍、1,024 要素の配列を 100 反復ごとに複写する形は CuPy で 0.89 倍だった（勧める形より速いか、同じ程度）。1 に近い比は実行ごとに変わり、CuPy の部分を測り直すと 1.05 倍だった（docs/VERIFICATION.md 10.1節）。
- 同期せずに止めた時計は、4096 次の行列積で 0.17 ms を示した（同期すると 17.0 ms。CuPy）。

## 3つの観点に対して、この版が持っているもの

依頼にあった評価の観点ごとに、対応する中身を書く。

「置き換えではなく接続・融合」：

- Qiskit・CUDA-Q・Brian2 を作り直してはいない。Brian2 の方程式記法と OpenQASM 3 をそのまま入力にし、凍結した回路を OpenQASM 3 と CUDA-Q カーネルで書き出し、Qiskit のシミュレータを量子側として駆動できる（docs/USAGE.md 8・9章）。0.3.1 で、CUDA-Q のシミュレータを量子側にする接続例も加えた。書き出した回路は Qiskit と CUDA-Q の両方で実際に実行して分布を照合した（Qiskit で読み直したのは静的回路だけである。条件付きの操作を含む書き出しは qiskit.qasm3.loads が読まないことが 0.3.1 で分かった。docs/CHANGES.md）。

「Python が遅い、ではなく、異なる領域のあいだの往復」：

- 同じ閉ループ（9量子ビットの回路を3ショット → 第1層を駆動 → ネットワークを1ステップ → 次の角度）を2通りに書いて、同じ機械で測った（bench/baseline_python.py。どちらも量子側は状態ベクトルシミュレータ）。環境A（0.2.0 のときの測定）では：
  - Brian2 + Qiskit を Python でつなぐ（量子側の呼び出しを network_operation にする、普通に速い書き方）：1ティック中央値 1.4〜1.7 ms
  - 同じものを毎ティック `run(dt)` で回す書き方：1ティック中央値 127〜455 ms
  - 融合した1プログラム：1ティック中央値 13〜16 µs（99パーセンタイル 26〜41 µs）
- 環境E（0.3.1）でやり直すと（CPU を固定しない場合と、隔離した vCPU に固定した場合）：network_operation の書き方が中央値 657〜756 µs、毎ティック `run(dt)` が 40.6〜46.7 ms、融合した1プログラムが 7.59〜9.14 µs だった。中央値の比は 83〜87 倍と 5,108〜5,354 倍である（docs/VERIFICATION.md 6.4）。
- つまり Python でつないだ形は、量子装置の時間を足す前に 1 ms の大部分（環境A では全部）を使う。融合した形は予算の98%以上を残す。
- 内訳の実測（速い方の書き方、環境A で1ティック 1.67 ms の回）：量子側の呼び出し全体が 1.28 ms で、そのうちシミュレータ自身が報告する計算時間は 0.23 ms。ネットワークの1ステップと接続部分が 0.39 ms。残りの約 1 ms は、Python とシミュレータの境目（パラメータの束縛、ジョブの生成、結果の変換）で使われている。環境Eの 756 µs の回では、量子側の呼び出しが 576 µs（そのうち Aer 自身が報告する時間が 81 µs）、ネットワークの1ステップと接続部分が 181 µs だった。
- 電力：環境Eで CPU パッケージと GPU ボードの電力を記録したが、背景の電力の変動の方が大きく、融合したティックのエネルギーは切り分けられなかった。1ティックあたりのエネルギーの値は出していない（docs/VERIFICATION.md 6.4）。CPU 時間は上のスクリプトが出す。
- この比較スクリプト自身を `fusec scan` に読ませると、量子側の呼び出しを「Brian2 が毎ステップ呼ぶ関数の中の実行で、引数が前の結果に依存している（R1F）」と報告する。つまり、どの Python コードのどの行が上の 1 ms を使っているかを、コードを動かさずに指せる。

「特定の構成専用で終わらないか」：

- 融合IR（docs/IR.md）にはニューロンもシナプスも現れない。バッファ、ブロック、凍結回路、タスク列だけである。ニューロンを含まない例を3つ同梱した：変分最適化（vqe_spsa）、位相の追従制御（phase_lock）、動的回路による訂正とティックをまたぐ補償の学習（syndrome_feedback）。どれも同じコンパイラ・同じ実行環境・同じ検証手段で動く。
- IR だけを読む独立の実行器（tools/fzir_run.py）が、コンパイル済みプログラムとビット単位で一致する。IR が完全で、生成コードに IR 以外の情報が入っていないことの確認になっている。
- 現時点で入力言語は1つ（.fz）だけである。別の入力言語からこの IR を作る部分は同梱していない。

## できないこと、していないこと

- 「遅延をゼロにする」ことはできない。遠隔サイトの実行時間とリンクの時間は物理的に残り、遅延モデルの項として扱う。
- OS やハイパーバイザがループのコアを奪うことは、コードでは防げない。隔離していない確認用の仮想マシンでは、中央値は十数マイクロ秒でも、数千〜数万ティックに数回、数百 µs〜1 ms 超のティックがあった。0.3.1 で vCPU を隔離して SCHED_FIFO を使った WSL2 でも、時計を読むだけのプログラムが、静かなときに最長 425 µs、負荷をかけると最長 28.5 ms、実行を奪われた。必要な環境条件は docs/ENVIRONMENTS.md にある。
- 実時間の保証は示していない。環境Eは Hyper-V の上の WSL2 で、この PC では示すこともできない。
- 実際の量子装置には一度も接続していない。量子側はすべてシミュレータか記録の再生である。
- 量子装置のそばでこのループを動かすこと自体（そこへ入る権限と接続）は、このパッケージでは解決しない。
- 第二層は含まない。0.3.1 でも、第二層については何もしていない。
- GPU 向けのコードは生成しない（0.3.1 でも同じ）。GPU は 0.3.1 で検証に使った：GPU 上のシミュレータとの突き合わせ、fanout ポートを GPU 側で読む読み手、接続例、scan の GPU の規則の実測（docs/VERIFICATION.md 10章）。GPU 1台（環境E）だけで、複数の GPU は試していない。
- 回路を特定の装置に合わせる処理は無い。意図して入れていない。
- Brian2・Qiskit・CUDA-Q の全機能は実装していない。対応範囲と未実装の一覧は docs/SPEC.md の3章と9章。
- `fusec scan` は報告するだけで、コードを書き換えない。複数ファイルをまたぐ解析はしない。どれだけ遅くなっているかは言わない（測らなければ分からない）。

## 確認した結果（要約）

### 0.3.2（環境E）

- テスト一式：113 項目のうち 112 項目に合格、失敗 1、skip 0。失敗した1項目は境界の監査で、マニフェストを作り直す前に走らせたため（作り直したあとの監査は 21 項目すべて合格）。0.3.1 の 95 項目に、0.3.2 で直した不具合の回帰の項目（tests/regress032_*.sh）を加えた。
- 0.3.1 との出力の比較：0.3.1 の確認と同じ 19 モデル × 6 通り（emit、emit_lib、emit_lib_portable、ir、ir_json、check）の出力 114 個が、版数の文字列を除いてすべて同一。`export` はこの比較に入っていない（変わるのは OpenQASM 3 の条件の行と、使えない回路名のエラーで、回帰の項目で確かめた）。
- ファズ：make fuzz より小さい設定で、600 個の変異 × 9 コマンドで異常終了もサニタイザの報告も無かった（受理 51、拒否 539、予算超過 10。受理された 20 個はサニタイザつきでビルドして実行し、報告なし）。scan は 54 ファイルからの 1,500 個の変異で、異常終了・サニタイザの報告・止まりは無かった。
- 境界の監査：21 合格・0 失敗
- 0.3.2 の修正の詳細と、直していないものは docs/VERIFICATION.md 13章。Windows でのパスの修正は Windows の実機では走らせていない。

### 0.3.1（環境E）

環境Eは、Windows 11 の PC（Intel Core i7-13700F、NVIDIA GeForce RTX 3060 12 GB）の上の WSL2（Ubuntu 24.04、gcc 13.3、clang 18.1.3、glibc 2.39）である。MSVC と PyTorch は Windows 側で使った（docs/ENVIRONMENTS.md 2章）。

- テスト一式 95 項目：合格 95、失敗 0、skip 0。0.3.0 の 92 項目に、`fusec ir` の回帰の項目と、可搬な数学関数の2項目を加えた。0.3.0 もこの PC で 92 項目すべてに合格した。
- 0.3.0 と 0.3.1 で、コンパイラの出力（19 モデル × 6 通り）114 個のうち 113 個が、版数の文字列を除いて同一。違うのは、直した inc_site の `ir` だけ（docs/VERIFICATION.md 5章）。
- ファズ：make fuzz（最終版と同じコードで）は、4,000 個の変異 × 9 コマンドで異常終了もサニタイザの報告も無かった（受理 386、拒否 3,583、予算超過 31）。受理された 100 個はサニタイザつきでビルドして実行し、すべて問題なかった。scan のファズは 54 ファイルからの 3,000 個の変異で、異常終了・サニタイザの報告・止まったまま戻らないことは無かった（検出あり 971、なし 1,976、読めないとして断ったもの 53）
- 境界の監査：21 合格・0 失敗
- GPU（docs/VERIFICATION.md 10章）：
  - 書き出したカーネル 16 個（うち動的 8 個）を CUDA-Q の nvidia ターゲット（GPU）で実行し、厳密な分布と一致した。GPU があると CUDA-Q はこの実行先を既定にするので、make test の突き合わせもここで走る。倍精度の指定と qpp-cpu でも一致した。tensornet 系の実行先では、CUDA-Q がもつれた量子ビットの reset を |0⟩ への射影（正規化しなおすもの）として扱うので、動的回路の一部の試行で一致しない（fusec を通さない手書きのカーネルでも同じ）。
  - Qiskit との突き合わせを、Aer の GPU 版で GPU 上で行った。確率の差の最大は 2.89e-15（倍精度）。
  - fusec 自身の変換検証の上限を超える回路（静的 15〜27 量子ビット、動的 11〜16 量子ビット）で、最適化の前後が一致することを CUDA-Q（GPU、倍精度）で確かめた。
  - fanout ポートを、GPU で計算する読み手 0・1・3 個で読んだ（読み手を止めた場合・殺した場合を含む）。書き手のチェックサムはどれも同じで、不整合な複写は 0。
  - ライブラリ形式のモデル2本を、CUDA-Q（GPU と CPU）と GPU 上の Aer で駆動し、補償の学習と最適化の降下が起きた。
- 可搬な数学関数（docs/VERIFICATION.md 12章）：関数ごとに 100,663,296 入力で、x86-64 の gcc・clang・MSVC（最適化の水準と命令セットを変えたもの）、AArch64（エミュレーション）、wasm32 が同じビット列を返した。例外は NaN の符号と、非正規化数を0にする設定での pow の境目である（docs/SPEC.md 4.6）。正確な値との誤差には 0.3.0 の文書の記述より大きいもの（pow など）があったので、文書を直した。
- Windows ネイティブ（docs/VERIFICATION.md 11章）：MSVC では fusec をそのままビルドできない（src/circ.c が複素数型を、src/scan.c が dirent.h を使う）。一部を代わりの部品（tests/windows/compat）に置き換えて作った fusec.exe の scan と、回路を含まないモデルに対するコマンドの出力は、行末を除いて Linux と同一。Linux で生成したライブラリ形式の C を cl で DLL にすると、チェックサムが一致した。
- scan（docs/VERIFICATION.md 9.8・9.9）：例題 30 本・期待 75 件が行単位で一致。開発に使っていない公開コードで、適合率 98%、再現率 53%。Python 3.12〜3.14 の文法の例題を作る中で、誤った報告・見逃しなどの問題を 8 種類（F1〜F8）見つけた（直していない。docs/SCAN.md 6章）。

### 時間（0.3.1、環境E）

測定のときだけ WSL2 の設定を変え、vCPU 8 と 9 を Linux の起動パラメータで隔離した（CPU のティックと時計のプローブは 9 で測り、ゲストの中で同じコアの相方である 8 は空けた。GPU の往復・scan の規則・Aer の測定は vCPU 8〜9 に、CUDA-Q の接続の測定は vCPU 8 に固定した）。生成プログラムは `--guard`（ループ中のシステムコールなし）と mlockall を使った。「SCHED_FIFO」は `--rt 80` のことである。WSL2 は Hyper-V の上で動き、ハイパーバイザはいつでも vCPU を止められる。測定は構成ごとに1回で、実行ごとのばらつきは分かっていない。以下は「この PC ではこうだった」という記録であって、保証ではない（docs/VERIFICATION.md 6.4、docs/ENVIRONMENTS.md 5.2）。

- closed_loop（9量子ビット、状態ベクトルシミュレータ込み、3ショット）、隔離した vCPU、SCHED_FIFO：5,000,000 ティックで中央値 8.57 µs、p99.9 26.2 µs、最長 522 µs、1 ms 超過 0 回。0.3.0 までの値（中央値 8〜13 µs。環境Dでは100万ティックで超過 0 回）と同じ程度である。
- 隔離した vCPU で SCHED_FIFO なし：1,000,000 ティックのうち 1 回、1 ms を超えた（1,173 µs）。
- 負荷（隔離していない vCPU 群で CPU・メモリ・ディスクの負荷、GPU で行列積の繰り返し）をかけた場合：隔離した vCPU・SCHED_FIFO では 1,000,000 ティックで最長 468 µs、超過 0 回。負荷と同じ隔離していない vCPU で SCHED_FIFO なしでは、1,000,000 ティックで 2,009 回超え、最長 1.28 秒。
- 最長のティックは環境から来ている。時計を読むだけのプログラム（bench/rt_probe.c）は、隔離した vCPU・SCHED_FIFO でも、静かなときに最長 425 µs、負荷をかけると最長 28.5 ms、実行を奪われた。
- 1 ms 周期で、遠隔分をビジーウェイトで模擬した実行（1ティックのモデル値 450 µs）：静かなとき 60,000 ティック、負荷時 30,000 ティックで、周期に遅れたティック 0 回。ただし静かなときの最も遅いティックは 998 µs で、余裕はほとんど無い。
- GPU との1往復（Python から。bench/gpu_roundtrip.py）：CuPy（WSL2）で、空のカーネルの起動と同期が中央値 29.6 µs、8 バイトの往復が中央値 103 µs・最大 718 µs。PyTorch（Windows）では中央値 10.0 µs と 27.2 µs。毎ティック GPU に問い合わせると、1 ms の予算の大きな部分を使う（docs/ENVIRONMENTS.md 4.5）。
- Python から量子側のシミュレータを毎ティック呼ぶ形（ライブラリ形式と接続例）は、1ティック約 2.9 ms〜1.24 s で、1 ms からは遠い。

### 0.3.0 のときの結果（環境A：作成環境）

- テスト 92 項目すべて合格（無い道具に依存する項目は自動的に skip になる）。うち 9 項目が scan のもの。
- Brian2 と同じネットワーク（遅延つきシナプス、可塑性、不応期、lastspike を含む）を 4,000 ステップ走らせ、スパイク 858 個が完全に一致、状態変数の相対誤差 1.2e-14 以下。
- Qiskit と乱数回路で出力確率の差 3e-15 以下（静的 240 比較、動的 60 比較、書き出しの往復 15 回路）。
- CUDA-Q（CPU シミュレータ）で、書き出したカーネル 16 個（うち動的 8 個）の実行結果が厳密な分布と一致（統計的検定）。
- IR 実行器とコンパイル済みプログラム：例8本と雑音のテストで、毎ティックのスロット値と最終状態がビット単位で一致。
- 可搬な数学関数：x86-64 の gcc・clang、AArch64（エミュレーション）、wasm32 で、例8本の最終状態が同一。
- 壊した入力 4,000 個 × 6 コマンドでコンパイラの異常終了なし（サニタイザ有効。0.3.0 で再実行）。受理されたうち 100 個は生成コードもサニタイザの下で実行して異常なし。この6コマンドにはテキストの `ir` が入っておらず、0.3.1 で直した誤りはこの確認では見つからなかった。
- ループ中のシステムコールなし（seccomp と strace の両方で確認）。作成環境の全実行でループ中のページフォールト 0 回。
- 80量子ビット×4層の例を、行列積状態シミュレータで捨てた重み 0（厳密）のまま 1ティック中央値 68〜240 µs で実行（実行の長さによって変わる）。
- fanout ポート：読み手3プロセスが合計1,000万回以上読む間、不整合な複写 0、書き手の状態は不変。
- 境界の監査 21 項目合格（scan についての 3 項目を含む）。
- 0.2.0 と 0.3.0 で、コンパイラの出力（19 モデル × 6 通り）が版数の文字列を除いて同一。
- scan：例題 27 本・期待 62 件が行単位で一致。公開リポジトリ 9 個の 4,121 ファイルと、作成環境に入っている 19,397 ファイルを読ませて異常終了・サニタイザの報告・メモリリーク 0。量子にも GPU にも関係しない 5,723 ファイルでの検出 0 件。壊した入力 16,000 個で異常なし。実行中のシステムコールにネットワーク・書き込み・プロセス起動なし。AArch64（エミュレーション）でも同じ報告。

### 0.3.0 のときの結果（環境D）

環境D（利用者のデスクトップPC上の Linux 仮想マシン。Core i7-13700F のうち4コア、gcc 11.4、glibc 2.35）でも実行した。

- テスト 83 項目合格、8 項目 skip（clang、AArch64 用の道具、wasm の道具、Brian2、Qiskit、CUDA-Q がその機械に無いため）、失敗 0。境界の監査 21 項目合格。
- scan の報告（同梱の Python ファイル 47 個すべて）が、作成環境の報告と1バイトも違わない。壊した入力 2,000 個で異常なし。
- 可搬な数学関数の基準チェックサム（例8本）が、作成環境の値と一致。
- コアを1つ固定した 1,000,000 ティック（9量子ビットの閉ループ、状態ベクトルシミュレータ込み、ガードつき）：中央値 8.2 µs、99.9パーセンタイル 23.5 µs、最大 165 µs。1 ms 超過 0 回。（0.2.0 のときの測定。生成コードは変わっていないので測り直していない。）
- GPU はその仮想マシンから見えなかったので、環境Dでは GPU に関する確認はしていない。GPU の確認は 0.3.1 で環境Eで行った。

詳細と、検証していない項目は docs/VERIFICATION.md（検証していないことは8章）。

## 中身

- `src/` コンパイラ本体（C11、約11,200行。うち scan が約3,400行）
- `runtime/` 生成プログラムが使うヘッダ、実行ハーネス、バックエンド5種、ポート3種（約3,200行）
- `tools/` 監査スクリプト、IR 実行器、ライブラリ形式・wasm・記録ファイル・fanout を扱う Python
- `bridges/` Qiskit と CUDA-Q のシミュレータを量子側にする接続例（どちらも GPU 上のシミュレータでも動く）
- `examples/` 例題10本
- `tests/` テスト、突き合わせスクリプト、ファジング、scan の例題（tests/scan/）、GPU を使う確認（tests/gpu/）、可搬な数学関数の大規模な確認（tests/math/）、Windows での確認（tests/windows/）
- `bench/` Python で書いた同じループとの比較、scan が報告するパターンの実測（CPU と GPU）、GPU との1往復の時間、環境が CPU を奪う時間の測定
- `docs/` 文書
- `MANIFEST.sha256` 全ファイルのハッシュ（`make audit` が照合する）

## 文書

- docs/SPEC.md 仕様（入力言語、意味論、回路の処理、スケジューラ、融合IR、生成コード、制限）
- docs/USAGE.md 使い方
- docs/SCAN.md 既存の Python コードの調査（規則、報告の読み方、判定の仕方、限界、報告の扱い）
- docs/ENVIRONMENTS.md 適応環境と、制約ごとの扱い、1 ms ループに必要な条件
- docs/BOUNDARY.md 第一層の境界、取り除いたもの、監査、第二層との接合面
- docs/IR.md 融合IRの書式
- docs/VERIFICATION.md 検証記録と、検証していないこと
- docs/CHANGES.md 版ごとの変更

## 輸出管理上の扱いについて

このパッケージの該非の判定は、文書にもコードにも含まれていない。0.3.0 は 0.2.0 に `fusec scan` を加えたもので、内容が違った。0.3.1 も、0.3.0 の誤り1件を直し、検証用のスクリプトと接続例を加えたもので、内容が違う。外部への提供や持ち出しの前に、0.3.2 を対象として確認をやり直すこと（docs/BOUNDARY.md 9章）。

`fusec scan` を外に出せないコードに使った場合、その報告（ファイル名、行番号、呼び出しの名前が載る）は元のコードと同じ扱いにすること。外部のサービスや AI に貼り付けてはいけない（docs/BOUNDARY.md 10章）。
