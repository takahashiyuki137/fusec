# 使い方

版: 0.3.1

## 1. ビルド

```
make            # コンパイラ ./fusec を作る（C11 コンパイラ（gcc か clang）と make と POSIX 環境で足りる）
make test       # テスト一式（tests/run_tests.sh）
make audit      # 境界の監査（tools/audit.sh）
```

`FUSEC_HOME` を展開先のディレクトリに設定しておくと、どこからでも `fusec build` が runtime/ を見つけられる。設定しない場合は実行ファイルと同じ場所の runtime/ を使う。

コンパイラは C11 で任意の機能である複素数型と、POSIX のディレクトリ関数（dirent.h）を使う。Windows の cl ではそのままではビルドできない。0.3.1 で試した結果と、代わりの部品（tests/windows/compat）は docs/VERIFICATION.md 11章にある。

## 2. コマンド

```
fusec check  model.fz      解析とスケジューリング。報告を出す
fusec ir     model.fz      融合IRの一覧（--json で機械可読の形。docs/IR.md）
fusec emit   model.fz      生成したCを出力（-o FILE）
fusec build  model.fz      生成してコンパイル（-o FILE、既定は ./モデル名）
fusec probs  model.fz      1つの回路の結果分布を厳密に計算（--circuit 名前 --inputs a,b,...）
fusec export model.fz      1つの回路を他のツール向けに書き出す（--circuit 名前 --format qasm3|cudaq）
fusec scan   file.py ...   既存の Python コードを読み、ループの中の往復・転送・計測漏れを報告する（15章、docs/SCAN.md）
```

主なオプション：

- `--lib`：プログラムではなくライブラリ形式で生成する（9章）
- `--target native|wasm32`：wasm32 は `--lib --math portable` を含む（clang と wasm-ld が要る）
- `--backend sim|mps|null|shm|replay`（既定 sim）
- `--ports loopback|fanout`（既定 loopback）
- `--math libm|portable`（既定 libm）
- `--cc`、`--cflags`：Cコンパイラとフラグ（既定 `-O2`）
- `--no-opt`：回路を書いたとおりのまま保つ
- `--allow-over-budget`：予算・期限を超えても生成する

終了コード：0 成功、1 モデルの誤り、2 予算または期限の超過。

`fusec ir` を loop ブロックの無いファイル（include で読ませる側のファイルなど）に使うと、定数と回路だけを一覧し、`no loop block: nothing to schedule or generate` と出して終了コード 0 で終わる（0.3.0 はここで異常終了した）。`fusec ir --json` と `fusec emit` は、このファイルをエラーにする。

## 3. 最初の実行

```
make
./fusec check examples/closed_loop.fz        # 構成、回路、1ティックのスケジュール、予算判定
./fusec build examples/closed_loop.fz -o closed_loop
./closed_loop --ticks 5000 --guard           # 5000ティック。ループがシステムコールを呼べば止まる
./closed_loop --ticks 300 --trace out.csv    # record したベクトルをCSVに
```

同梱の例（数値はすべて仮の値）：

- examples/minimal.fz：最小の閉ループ
- examples/closed_loop.fz：4層のスパイキングネットワークと9量子ビットの回路。可塑性つき
- examples/pair_readout.fz：隣り合うビットの関係（不一致の割合、ZZ相関）を読み出しに使う
- examples/two_sites.fz：2つの遠隔サイトへ同時に投げ、待ち時間を重ねる
- examples/deep_layers.fz：生成構文で層数を定数1つにしたもの。遅延と雑音項つき
- examples/scale80.fz：80量子ビット×4層。`--backend mps` か `--backend null` でビルドする
- examples/vqe_spsa.fz：ニューロンなし。確率的勾配による変分最適化（1ティックに回路4回）
- examples/phase_lock.fz：ニューロンなし。状態を持つ制御器がドリフトする位相を追う
- examples/syndrome_feedback.fz：ニューロンなし。動的回路（測定・reset・条件付き操作）による誤りの訂正と、ティックをまたぐ補償の学習
- examples/over_budget.fz：予算超過がコンパイル時に検出される例

## 4. モデルを書く

書式は docs/SPEC.md の3章。進め方の目安：

1. `neurons`・`synapses`・`state` で古典側の状態を書く。Brian2 のモデルがあるなら方程式はほぼそのまま移せる（相違は SPEC 4.4）。
2. `circuit` を書く。Qiskit の回路があるなら `qiskit.qasm3.dumps(qc)` の出力をファイルに保存し、`circuit qc from "file.qasm";` で読める。
3. `loop` に1ティックの手順を書く。測定結果から古典側へ、古典側から次の角度へ。
4. `latency` と `budget` に仮の数値を入れ、`fusec check` でスケジュールを見る。
5. `fusec build` して実行する。

層数や量子ビット数を変えながら試すときは、生成構文（SPEC 3.8）で定数1つにまとめておくとよい。

## 5. 生成プログラムの実行

```
./prog [オプション]
  --ticks N         ティック数（既定 1000）
  --seed S          乱数の種（既定 1）
  --cpu C           CPU C に固定する
  --rt PRIO         SCHED_FIFO を要求する（権限が要る）
  --period-us P     P マイクロ秒ごとに1ティックを開始する（ビジーウェイト）
  --emulate         遅延モデル上の遠隔時間をビジーウェイトで再現する
  --guard           ループがシステムコールを1つでも呼んだらプロセスを止める
  --stress          すべてのニューロンを毎ティック発火させ、最長経路を測る
  --trace FILE      record したベクトルをCSVで書き出す
  --record FILE     sample 文ごとに、送ったスロット値と受け取ったショットを書き出す（fzrec、7章）
  --describe        このプログラムの回路・sample 文・ポートの一覧を出して終わる
  --no-ftz          非正規化数を残す（既定は0に丸める）
  --opt KEY=VALUE   バックエンドまたはポートのオプション
  --serve PATH      shm 版プログラムの相手（遠隔サイト役）として動く
  --stop PATH       PATH のサーバを終了させる
```

報告の読み方：

- `backend`・`ports`・`math`：リンクされた実装。mps は使った最大の結合次元と捨てた重み、replay は再生したブロック数、fanout は送受信の回数をここに出す。
- `tick time`：ティック関数1回の実測時間の分布。リンクしたバックエンドの処理時間を含む（sim・mps ならシミュレーションの時間。実機の時間ではない）。
- `modelled tick`：遅延モデルから計算した1ティックの時間。`--emulate` を付けたときだけ、遠隔分が実測に含まれる。
- `budget`：実測のティック時間が予算を超えた回数。
- `period`：`--period-us` を指定したとき、開始時刻に間に合わなかった回数。
- `hot loop`：`--guard` で最後まで走れば、ループ中にシステムコールが無かったことになる。
- `interference`：ループ中のページフォールトとコンテキストスイッチの回数。0 でない involuntary switches は、OSやハイパーバイザに実行を奪われたことを示す。
- `state checksum`：最終状態のハッシュ。同じ種・同じティック数なら同じ値になる。`--math portable` でビルドしていれば、確かめた構成（x86-64 の gcc・clang・MSVC、AArch64（エミュレーション）、wasm32）のあいだで同じ値になる。例外が3つある（docs/SPEC.md 4.6）。状態に NaN が入ると、x86-64 と AArch64 で値が違う（NaN の符号が違うため）。非正規化数を0にする既定の設定では、pow の結果が 2^-1022 の境目に来ると x86-64 と AArch64 で値が違う（`--no-ftz` なら一致する）。定数だけの数学関数の呼び出しは fusec を動かす機械の libm で畳み込まれるので、機械をまたいで比べるときは1台で生成した C を各機械でコンパイルする。

終了コード：0 正常、3 バックエンドの初期化失敗、4 guard を設置できない、5 guard により停止（ループ内でシステムコールがあった）。

### 5.1 sim バックエンドのオプション

- `--opt sample-mode=joint`（既定）ビット列を同時分布からサンプルする。
- `--opt sample-mode=marginal` 各ビットを周辺分布から独立にサンプルする。ビットごとの統計は同じで、ビット間の相関だけが消える。動的回路を含むモデルでは使えない。
- `--opt readout-flip=p` 測定ビットを確率 p で反転する。
- `--opt depol1=p` rz・p・id 以外の1量子ビットゲートの後に、確率 p で X・Y・Z のいずれかを等確率で作用させる。
- `--opt depol2=p` cx の後に、確率 p で15種の2量子ビット Pauli のいずれかを等確率で作用させる。

雑音のオプションは実験用の一般的な確率的 Pauli 模型で、特定の装置を表すものではない。

### 5.2 mps バックエンドのオプション

- `--opt chi=N` 結合次元の上限（1〜256、既定 32）。
- `--opt readout-flip=p`

報告の `backend` 行を必ず見ること。`largest discarded weight 0 - exact` なら全ティックが厳密に計算されている。0 でない値が出たら結果は近似で、`chi` を上げる必要がある。メモリは 量子ビット数 × 2 × chi² × 16 バイト（80量子ビット・chi=32 で約2.6 MB）。

### 5.3 null・replay・fanout のオプション

- null：`--opt p=0.5` 各ビットが1になる確率。
- replay：`--opt file=PATH`（必須。環境変数 `FZ_REPLAY` でもよい）、`--opt check-slots=1`
- fanout ポート：`--opt path=FILE`（既定 /dev/shm/fz_ports）

## 6. ホストの演算コストを実測して遅延モデルに入れる

`cost op` の既定値 1 ns は仮の値である。走らせる機械で次のようにして置き換える。

```
./fusec build model.fz -o prog --backend null --allow-over-budget
./prog --stress --ticks 20000 --cpu 1
```

`stress mode` の行に「measured p99.9 gives X ns per operation」と出る。その値（余裕を見て少し大きく）を `cost op = X*ns;` に書き、`fusec check` をやり直す。

`--stress` は全ニューロンが毎ティック発火する場合を走らせるので、静的な最悪ケースの演算数に対応する経路の実測になる。発火が強制されるので、この実行の結果は力学的には意味を持たない。

## 7. 記録と再生

```
./prog --ticks 300 --record run.fzrec                       # どのバックエンドでもよい
./fusec build model.fz -o prog_replay --backend replay
./prog_replay --ticks 300 --opt file=run.fzrec --opt check-slots=1 --guard
```

2回目の実行は量子側なしで、1回目と同じ最終状態になる。`check-slots=1` を付けると、古典側が計算したスロット値が記録と1ビットも違わないことを毎回確かめ、違った回数を `backend` 行に出す。

記録ファイル（テキスト）：

```
fzrec 1
model 名前
ticks N
seed S
samples 個数
sample <番号> circuit <回路番号> shots <数> nc <古典ビット数> nslots <スロット数>
S <ティック> <sample番号> <スロット値（C99 の16進浮動小数点）...>
B <ティック> <sample番号> <ショット0のビット列> <ショット1のビット列> ...
checksum <最終状態のハッシュ>
```

ビット列は c[nc-1] … c[0] の順（Qiskit の表示と同じ）。再生に必要なのは B 行だけである。

別の場所で取った測定結果を流し込む：測定列を B 行として書けば、コンパイル済みの古典側がそれを入力として走る。tools/fzrec.py の `write_record` が、ティックごとのビット列のリストからファイルを作る。必要なショット数とビット数は `./prog --describe` で分かる。

```
import fzrec
fzrec.write_record('external.fzrec', shots_per_tick, {0: 0})   # shots_per_tick[k] = そのティックのビット列のリスト
```

用途：記録した測定列でスパイク列が再現するかの確認、同じ測定列に対する古典側の変種どうしの比較、測定の対応関係を崩した対照条件の作成。

制約：入力ポートの値は記録されない。外部からの入力（fanout など）を使った実行は、同じ入力を与え直さない限り再生で再現しない。

## 8. 既存の環境とつなぐ

### 8.1 Qiskit

- 入力：`circuit qc from "file.qasm";` で `qiskit.qasm3.dumps` の出力を読む。
- 出力：`./fusec export model.fz --circuit qc --format qasm3 > qc.qasm`。静的回路は `qiskit.qasm3.loads` で読める（qiskit-qasm3-import が要る）。入力は `input float[64] 名前_番号;` という平坦なスカラーになる。条件付きの操作を含む回路も読める（0.3.2 から。条件は `if (c[k])`／`if (!c[k])` と書く。0.3.1 までの `if (c[k] == v)` は qiskit.qasm3.loads が受け付けなかった）。
- 実行：9章のライブラリ形式と bridges/qiskit_sampler.py で、古典側はコンパイル済みのまま、量子側を Qiskit のシミュレータにする。`Sampler(m, seed=7, device='GPU')` で、qiskit-aer の GPU 版があれば GPU 上で実行する（既定は 'CPU'。GPU を使えないときは作る時点で RuntimeError になる）。

### 8.2 CUDA-Q

`./fusec export model.fz --circuit qc --format cudaq > qc_kernel.py`

Python の `@cudaq.kernel` が1つ入ったモジュールになる。1回の呼び出しが1ショットで、古典ビットのリスト `[c0, c1, ...]` を返す。

```
import cudaq, qc_kernel
shots = cudaq.run(qc_kernel.qc, params, shots_count=1000)
```

カーネルはファイルに置く必要がある（CUDA-Q がソースを読むため）。動的回路（測定・reset・条件）もそのまま書き出される。GPU があると CUDA-Q の既定の実行先は nvidia（GPU、単精度）になる。0.3.1 で、nvidia（単精度・倍精度）と qpp-cpu で分布が厳密な値と合うことを確かめた（docs/VERIFICATION.md 10章）。

回路名は、そのままカーネルの Python の関数名になる。Python の予約語（lambda、if など）や、カーネルの中で呼ぶ関数の名前（ry、x、h、reset、mz、bool など）を回路名にすると、書き出したファイルを import できないか、CUDA-Q がカーネルをコンパイルできない。そのときも `fusec check` と `fusec export` は終了コード 0 を返す（0.3.1 で分かった問題で、直していない）。回路名はそれらと重ならないものにする。

ライブラリ形式のモデルの量子側を CUDA-Q にする接続例が bridges/cudaq_sampler.py にある（0.3.1）。使い方は Qiskit の接続例（9章）と同じだが、書き出したカーネルの引数は回路の入力で、ライブラリが渡すのはスロット値なので、元の `.fz` と fusec も要る（`fusec ir --json` の一次式からパラメータを求め、スロット値と 1e-9 rad 以内で一致することを呼び出しごとに確かめる）。受け付ける実行先は qpp-cpu と nvidia だけ。上の名前の問題がある回路は、理由を示して拒否する。

```
python3 bridges/cudaq_sampler.py model.so model.fz --target nvidia --ticks 120
```

### 8.3 書き出される回路について

どちらの形式でも、書き出されるのは論理回路だけである。受け取った側がそれを特定の機械で動かすために行う処理は、受け取った側のものであり、このパッケージには含まれない（docs/BOUNDARY.md）。

## 9. ライブラリ形式：ホストがループと量子側を持つ

```
./fusec build model.fz --lib -o model.so
```

古典側（方程式の更新、シナプス、読み出しの集計、次のスロット値の計算）だけが入った共有ライブラリになる。ループと量子側はホストが持つ。API は SPEC 8.6。

Python から（tools/fz_host.py。ctypes だけを使う）：

```
import fz_host
m = fz_host.Model('./model.so')
m.init(seed=1)
for k in range(200):
    m.tick(k, sampler)        # sampler(k, sample番号, 回路, スロット値, ショット数) -> ビット列のリスト
print(m.buffer('G4.v')[:], hex(m.checksum()))
```

`sampler` は普通の Python 関数で、量子側が現れるのはここだけである。シミュレータでも、記録の再生（`fzrec.replay_sampler`）でも、手元にあるジョブ投入のコードでもよい。`m.circuits` に各回路の論理操作列が入っている。`m.buffer(名前)` は状態バッファそのもので、読み書きできる（入力ポートへの書き込み、出力ポートの読み出しもこれで行う）。

Qiskit のシミュレータを量子側にする例：

```
import fz_host, qiskit_sampler            # bridges/ にある
m = fz_host.Model('./model.so')
sampler = qiskit_sampler.Sampler(m, seed=7)   # qiskit-aer があればそれを、無ければ Statevector を使う
m.init(1)
for k in range(100):
    m.tick(k, sampler)
```

この形では1ティックの時間は Python と量子側の呼び出しで決まる（環境Aで、例によって 1〜9 ms）。0.3.1 の環境Eでは、この形と Aer（CPU）で syndrome_feedback が1ティック約 2.8〜2.9 ms、vqe_spsa が約 2.9〜3.5 ms だった。量子側を GPU 上の Aer にすると、この大きさの回路ではかえって遅かった（228〜233 ms と 8.5〜9.2 ms）。CUDA-Q の接続例（8.2節）では、別の測り方で 45 ms〜1.24 s だった（docs/VERIFICATION.md 6.4節・10章）。実時間のための形ではなく、既存の Python の流れを保ったまま古典側だけをコンパイル済みにするための形である。

### 9.1 wasm32

```
./fusec build model.fz --target wasm32 -o model.wasm      # clang と wasm-ld が要る
```

何も import しないモジュールになる（Cライブラリも数学ライブラリも使わない）。export は `fz_h_*` と memory。tools/fz_wasm.py が wasmtime から同じ使い方で動かす。算術は可搬な数学関数なので、`--math portable` でビルドしたネイティブ版とビット単位で同じ結果になる（例外は5章の `state checksum` の項）。0.3.1 では Windows の wasmtime でも同じチェックサムになった。

## 10. 他の古典サイトへ遅延なしで配る（fanout ポート）

```
./fusec build model.fz --ports fanout -o prog
./prog --ticks 100000 --opt path=/dev/shm/my_ports --guard
```

出力ポートは共有メモリ上のブロックに書かれる。読み手は何プロセスいてもよく、書き手はそれを知らない。読み手の側は runtime/fz_fanout.h を取り込んで `fzf_read` を呼ぶ（C / C++。GPU プログラムのホスト側コードにも入れられる）。

```
#include "fz_fanout.h"
/* ファイルを読み取り専用で mmap し、ヘッダからポートの offset を得たあと */
uint64_t tick;
if (fzf_read(block, buf, bytes, 8, &tick)) { /* buf は整合した最新値、tick はその通番 */ }
```

入力ポートは逆向きで、相手側が `fzf_write` で書き、ティックループが最新値を読む。Python からは tools/fz_fanout.py（試験・診断用）。

性質と限界は SPEC 8.5。要点：書き手の手間は読み手の数や状態に依存しない。そのかわり「最新値」の意味論であり、読み手が遅ければティックを飛ばす。機械をまたぐ転送は含まない（そのノード上で読み、クラスタの手段で転送するプロセスを別に用意する。そのプロセスは第一層の外）。

0.3.1 で、読んだ値を GPU（CuPy）で計算する読み手を Python で動かした（tests/gpu/fanout_gpu_reader.py）。C / C++ で書いた GPU 側の読み手は試していない。書き手が書き込みの途中で止められた（SIGKILL など）ファイルを次の実行でそのまま使うと、読み手が書き込み途中の複写を整合と判断することがある（SPEC 8.5。直していない）。書き手が異常終了したあとは、ファイルを消してから実行する。

## 11. 別プロセスの遠隔サイト役とつなぐ（shm バックエンド）

```
./fusec build model.fz -o prog_sim
./fusec build model.fz -o prog_shm --backend shm
./prog_sim --serve /dev/shm/fz_demo --cpu 0 &
FZ_SHM=/dev/shm/fz_demo ./prog_shm --ticks 20000 --cpu 1 --guard
./prog_sim --stop /dev/shm/fz_demo
```

2つのプロセスは共有メモリ上の郵便箱で通信し、初期化後はどちらもシステムコールを使わない（カウンタをポーリングする）。同じ種なら、1プロセスで sim を使った場合と同じ最終状態になる。両者がそれぞれ1コアを占有するので、2コア以上が必要。

## 12. バックエンドやポートを自分で書く

`runtime/fz_abi.h` の関数を実装したCファイルを用意し、生成したCと一緒にコンパイルする。

```
./fusec emit model.fz -o model.c
cc -std=c11 -O2 -ffp-contract=off -fno-math-errno -Iruntime model.c my_backend.c runtime/ports_loopback.c -o prog -lm
```

守ること：

- `const int fz_backend_abi_version = FZ_ABI_VERSION;` を定義する（ハーネスが起動時に照合する）。
- `fz_backend_init` でバッファをすべて確保し、ページに触れておく。
- `fz_backend_submit` と `fz_backend_collect` の中で、メモリ確保・システムコール・ロックを使わない。使うと `--guard` で止まる。
- `collect` は結果が来るまで戻らない（ポーリングで待つ）。
- 回路の構造は `init` で受け取った操作列から変わらない。ティックごとに来るのはスロット値だけ。
- `flags` に `FZ_CIRC_DYNAMIC` が立っている回路は、ショットの中で測定・reset・条件付き操作を順に実行する必要がある。対応しないバックエンドは `init` で失敗を返すこと。

`runtime/backend_null.c` が最も短い実装例、`runtime/backend_shm.c` が別プロセスへ送る実装例、`runtime/backend_replay.c` がファイルから返す実装例である。

受け取る操作列は論理的なものである。それを特定の機械に合わせる部分を書くなら、そのファイルは第一層ではない（docs/BOUNDARY.md）。このパッケージには入れず、別の場所で管理すること。

## 13. 検証と監査

```
make test                                    # 一式（無いツールに依存する項目は skip と表示される）
make audit                                   # 境界の監査
python3 tests/crosscheck/brian_check.py      # Brian2 と同じモデルを走らせて軌跡を比較（--config all で3構成）
python3 tests/crosscheck/qiskit_check.py     # 乱数回路で Qiskit と確率を比較（静的・動的・書き出し。--device GPU で Aer を GPU で）
python3 tests/crosscheck/cudaq_check.py      # 書き出したカーネルを CUDA-Q で実行して分布を比較（--target で実行先を指定）
python3 tests/crosscheck/cudaq_wide.py       # 10〜20量子ビットの静的回路で、CUDA-Q の状態を fusec probs・Qiskit と比較
python3 tests/fuzz.py --n 4000 --run 100     # 壊した入力でコンパイラ（9コマンド）と生成コードが落ちないことを確認
python3 tests/fuzz_scan.py --n 3000          # 壊した Python ファイルで scan が落ちないことを確認
sh tests/scan/check.sh                       # scan の例題30本を、行ごとの期待と照合
python3 tests/math/same_bits.py              # 可搬な数学関数が、ここで作れる構成のあいだで同じビットか（--n で入力数）
python3 tests/math/accuracy.py               # 可搬な数学関数の、正確な値との誤差（mpmath が要る）
python3 bench/baseline_python.py             # 同じループを Brian2 + Qiskit で書いた場合との1ティックの比較
python3 bench/scan_measure.py                # scan が報告するパターンが実際にどれだけ時間を変えるかの実測
python3 bench/scan_measure_gpu.py --cpus 2   # 同じことを GPU の規則（T1、T2、M2）について。CuPy と PyTorch
python3 bench/gpu_roundtrip.py --cpu 2       # ホストと GPU のあいだの1往復の時間（CuPy、PyTorch）
cc -std=c11 -O2 -o build/rt_probe bench/rt_probe.c
./build/rt_probe --cpu 2 --seconds 30        # 時計を読むだけのループが、環境にどれだけ実行を奪われるか
```

IR 実行器との照合は docs/IR.md の7章。

GPU を使う確認（tests/gpu/）と Windows での確認（tests/windows/run_windows.ps1）は make test から呼ばない。GPU のある機械、Windows の機械で手で実行する（docs/VERIFICATION.md 10章・11章）。

- tests/gpu/translation_check.py：fusec 自身の変換検証の上限を超える回路で、最適化の前後を CUDA-Q（nvidia、倍精度）で比べる。
- tests/gpu/mps_accuracy.py：行列積状態バックエンドが重みを捨てたときの誤差を、厳密な状態と比べる。
- tests/gpu/fanout_gpu_check.py：fanout ポートを GPU（CuPy）で計算する読み手が読んでも、書き手の結果が変わらず、不整合な複写が無いこと。必要なもの（CuPy など）が無ければ、理由を示して終了コード 2 で止まる。
- tests/gpu/bridge_cudaq_check.py：CUDA-Q を量子側にした接続例で、補償の学習と最適化の降下が起きること。

CUDA-Q の tensornet と tensornet-mps を `--target` に指定すると、cudaq_check.py が動的回路の試行で FAIL することがある（既定の種 11 では試行 7）。これらの実行先は、他の量子ビットともつれた量子ビットの reset を、正規化した射影として扱うからである。fusec を通さない手書きのカーネルでも同じで、fusec の誤りではない。これらの実行先では `--static-only` を使う。

bench/gpu_roundtrip.py と bench/rt_probe.c は fusec を使わず、機械そのものを測る。どちらも静かな機械で、CPU を固定して実行すること。測った値は docs/VERIFICATION.md 6.4節にある。

自分のモデルを Brian2 と比べるときは、tests/crosscheck/brian_check.py と brian_ref.fz の組を雛形にするとよい。入力をティック番号の決定的な関数にし、`--no-ftz` と `--backend null` で実行して `--trace` の出力を比べる。

## 14. よくあるエラー

- `length mismatch`：長さの違うベクトルを同じ式に入れた。添字（`v[i % 4]` など）で長さを合わせる。
- `cannot infer the length of ...`：let の右辺が添字付きの参照だけでできている。`state 名前[長さ] = 0;` を宣言して代入する。
- `gate angles must be affine in the circuit inputs`：角度が入力の一次式でない。非線形の変換はループ側で行い、結果を回路に渡す。
- `physical qubits ($n) are not accepted`：回路は論理量子ビットで書く。`qubit[n] q;` を宣言して `q[k]` を使う。
- `'target' blocks were removed in fusec 0.2`：target ブロックを消す。`circuit 名前 on サイト名` はそのまま使える。
- `nested 'if' is not supported`：条件は古典ビット1個。2ビットの AND が要るときは、作業用の量子ビットに片方のビットを写し、もう片方を条件にした cx を使う（examples/syndrome_feedback.fz）。
- `only method 'euler' (Euler-Maruyama) integrates it`：雑音項 `xi` を含む式は `method: euler;` にする。
- `has no bit-reproducible implementation`：`--math portable` で使えない関数（asin など）を実行時に使っている。
- `is not linear in ...`：exponential_euler を使えない式。`method: euler;` にする。
- `'@' ...`：`@` は生成構文 `for ... { }` の本体の中でだけ使える。
- `the schedule violates the budget or a deadline`：`fusec check` でどのタスクが時間を使っているかを見る。

## 15. 既存の Python コードを調べる（fusec scan）

`.fz` を書く前に、いま動いている Python のコードのどこで時間を使っているか、どこが書き方で直せてどこが直せないかを見るための機能。コンパイラのほかの部分とは独立で、Python も各ライブラリも要らない。ファイルは読むだけで、実行しない。

```
./fusec scan my_experiment.py
./fusec scan --lang ja --level check src/
./fusec scan --json src/ > findings.json
```

出力の例（tests/scan/sweep.py）：

```
tests/scan/sweep.py:16: R2 [確定] 準備の処理を反復のたびにやり直している
    `transpile(...)`、行 15 の for ループの中。引数は毎回同じ
tests/scan/sweep.py:17: R1 [確定] 反復ごとに1回ずつ実行を投入しているが、反復どうしは結果に依存していない
    `sim.run(...)` を、行 15 の for ループが繰り返し実行する
```

読み方の要点：

- R1 と R2〜R4 は、Python のままで直せるもの（まとめて投入する、準備をループの外へ出す）。
- R1F は、結果が次の入力を決める閉ループ。書き方では消えない往復で、`.fz` に書き直す候補である。
- T は GPU とのあいだの複写、M は計測区間の問題。M が出ているコードで測った時間は、そのままでは1ステップの時間として使えない。
- 水準は 確定／要確認／参考 の3つ。「要確認」には、何を仮定したかが2行目に書いてある。
- 検出が無いことは、問題が無いことを意味しない。解析は静的で、1ファイルの中しか見ない。
- 0.3.1 で、開発に使っていない公開コードで測った。報告の適合率は 98%、再現率は 53% だった（候補のパターンに合うループの中での値。正解は AI が付けたもの。docs/SCAN.md 9章）。
- Python 3.12 以降の文法の一部（型パラメータを持つ関数、f 文字列やテンプレート文字列の一部の書き方、match 文など）では、誤った報告や見逃しがある（docs/SCAN.md 6章）。

規則の一覧と例、判定の仕方、限界は docs/SCAN.md にある。外に出せないコードに使った場合の報告の扱いは、同じ文書の8章と docs/BOUNDARY.md の10章。
