# Sourceform Training

自分で歌った短い日本語のフレーズを使って Canon v1 の音色を追加学習し、元の歌声と聴き比べるためのツールです。学習用の録音を 1 件、評価用に別の録音を 1 件用意します。CPU で音色に関わる最終層（MGC 最終投影）の重みとバイアスだけを更新します。

**同梱モデルで歌わせるだけなら、追加学習は不要です。** [Sourceform CLI](https://github.com/tmaeda11235/sourceform-cli) の Windows 版を使ってください。

## 始める前に

- [Canon v1 固定版の利用条件](https://github.com/tmaeda11235/sourceform-cli/blob/e5cd8af412337eff66fb56b0368de21af56adac3/docs/vocals.md#モデルの利用条件)を確認してください。ベースモデルの重みの商用利用、追加学習した成果の商用利用、派生モデルの再配布が認められています。録音・歌声データベース・譜面・歌詞には個別の条件があります。学習、評価、合成音声やモデルの共有について必要な許可と本人の同意を得てください。
- 録音と学習状態はリポジトリの外に保管し、原本は別に残します。モデルと再開データは出所を確認できるものだけを使ってください。
- Ubuntu 22.04 x64（Windows では WSL 2）、Python 3.10 と開発ヘッダー、C/C++ ビルドツール、uv を用意します。環境とモデルの初回取得にはネット接続を使います。以下はこのリポジトリのルートで Bash から実行します。エラーが出たらその時点で止めます。

## 1. 学習環境とベースモデルを準備する

新しい作業先を選びます。**別のシェルで再開するときも、まずこの設定を同じパスで実行**してください。

```bash
export DAW_LOCAL_ROOT="$HOME/sourceform-work"
export DAW_NNSVS_ENV="$DAW_LOCAL_ROOT/venv"
export MPLBACKEND=Agg
base="$DAW_LOCAL_ROOT/voices/base"
data="$DAW_LOCAL_ROOT/takes"
```

初回だけ [セットアップ](setup_canon.sh) を実行します。歌声の設定 2 点と Canon の版を示す `canon_revision.txt` を [CLI の固定版](https://github.com/tmaeda11235/sourceform-cli/tree/e5cd8af412337eff66fb56b0368de21af56adac3/src/voice) から取得し、`src/` に保存します。取得には curl を使います。手元の CLI の設定を使う場合は、第 2 引数にその `src/voice` ディレクトリを指定します。

```bash
mkdir -p "$DAW_LOCAL_ROOT/voices"
bash setup_canon.sh "$DAW_NNSVS_ENV"
uv pip install --python "$DAW_NNSVS_ENV/bin/python" numpy==1.26.4 matplotlib==3.7.5 mlflow-skinny==2.22.2
```

学習ツールの更新後や設定ファイルが見つからない場合は、`bash setup_profiles.sh` で設定だけを更新します。手元の CLI から復元する場合は `bash setup_profiles.sh /path/to/sourceform-cli/src/voice` を実行します。環境・設定・ベースモデルの準備後はオフラインで学習できます。

次に仮想環境を有効にします。再開時にも必要です。

```bash
source "$DAW_NNSVS_ENV/bin/activate"
```

Windows 版に同梱された試奏用ファイルだけでは学習できません。初回は [変換ツール](src/pack_canon.py) で `src/canon_revision.txt` が指定する版の原資料 11 点を取得し、`windows-preview` に照合用の 23 ファイルを生成します。`base` ディレクトリはツールが作成します。

```bash
python -B src/pack_canon.py "$base" "$base/windows-preview" --managed --fetch
```

`graphs/report.json SHA-256` が表示されたら、原資料と変換結果を両方とも残してください。取得済みの原資料から変換だけを行う場合は、`windows-preview` が未作成の状態で `--fetch` を外します。すでに変換が済んでいる場合は次に進みます。照合エラーが出たら保存済みの作業を残し、別の作業先で取得からやり直してください。

## 2. 同じフレーズを 2 回歌う

[2 秒の譜面](fixtures/test_phrase.xml)を使います。先頭から録音し、0.5 秒休み、「あ」（C4）と「い」（D4）を各 0.5 秒歌い、最後の 0.5 秒の休符まで収めます。モノラル WAV で伴奏を入れず、別々に録音します。

```bash
mkdir "$data"
cp fixtures/test_phrase.xml "$data/first.xml"
cp fixtures/test_phrase.xml "$data/second.xml"
echo "$data"
```

表示されたフォルダーに次の名前で録音をコピーします。自分の曲に替える場合は、各録音に対応する歌詞付き単旋律 MusicXML を同じ名前で用意してください。

| 用途 | 録音 | 譜面 |
|---|---|---|
| 学習 | `first.input.wav` | `first.xml` |
| 評価専用 | `second.input.wav` | `second.xml` |

```bash
bash train_voice.sh "$data" init base first second
cat "$data/dataset.json"
```

`first` が `train`、`second` が `test` で、例の歌い出し `at` が 0.5 秒と 1 秒になっていることを確認します。`is shorter than` が出たら譜面の取り違えや末尾の録音不足を直して `init` を再実行します。歌い出しのずれは自動補正されません。すでに一覧を作った後で録音や譜面を変更する場合は、`data` に別の新しいフォルダーを指定し、手順 2 からやり直してください。

```bash
bash train_voice.sh "$data" prepare
cat "$data/report.json"
```

両方の ID があり、どちらにも `rejected` がないことを確認してから進みます。

## 3. 学習して再開する

最初に 1 回更新し、同じフォルダーで累計 2 回まで進めます。最後の数値は学習率です。

```bash
bash train_voice.sh "$data" train 1 0.0001
bash train_voice.sh "$data" train 2 0.0001
cat "$data/status.json"
```

- `state` が `trained`、`epoch` が 2 なら次に進めます。
- 途中で止めたいときは作業フォルダーに空ファイル `pause` を置きます。更新の区切りで残りがあれば `paused` になります。再開時は `pause` を取り除き、同じフォルダーで目標の**累計回数**を指定します。`resume.pt` の状態と学習率を引き継ぎます。
- 再開時の照合に失敗したら元のベース、録音、譜面、特徴配列を確認します。入力を変えた場合は古い学習状態を引き継がず、新しい作業フォルダーを使います。

## 4. 候補を梱包し、評価用の譜面で聴き比べる

```bash
bash train_voice.sh "$data" candidate
bash train_voice.sh "$data" evaluate
cat "$data/evaluation.json"
```

`candidate` に書き出した 23 ファイルを照合し、学習に使わなかった `second` の譜面入力から 48 kHz の WAV を 2 つ作ります。`second_base.wav` が原本、`second_trial.wav` が候補です。録音の再生や自動採点は行いません。音色、発音、音の途切れを聴き比べてください。

評価を繰り返すと同名の WAV と結果が更新されます。これまでの比較結果が必要なら先に別の場所へ控えます。既存の `candidate` は上書きできません。候補の不一致や欠落があれば、既存の候補を作業先の外へ退避し、対応するベースと学習状態に戻して手順 4 をやり直します。候補の隣に出所、版、素材の利用条件と共有できる範囲を記録し、録音や `resume.pt` は候補に含めません。

## 5. Windows 版で同じ譜面を試奏する

Canon v1 同梱版と Microsoft Visual C++ v14 x64 ランタイム（14.44.35211 以上）を用意します。評価を通した `candidate` フォルダーを Windows の空の作業先にコピーし、そこで PowerShell を開きます。

```powershell
$daw = Join-Path $env:LOCALAPPDATA 'Programs\Headless DAW\daw.exe'
& $daw voice --help
& $daw voice runtime status
& $daw voice model list
```

`--candidate DIR` と `voice-runtime-1` が表示されることを確認します。Canon の `revision` が `src/canon_revision.txt` の先頭 7 文字と一致し、`selected` が `true` であることを確認します。同梱モデルの選択を解除した場合は `& $daw voice model install canon synthesis <revision>` の `<revision>` を表示された 7 文字に置き換えて再登録します。

次の例で 2 音の譜面を作ります。既存のファイルがあれば別の空の作業先を使ってください。

```powershell
$score = @'
[project]
bpm = 120
beats_per_bar = 4
order = ["A"]

[tracks.Lead]

[patterns.phrase]
voice = "vocal"
step = 1
notes = ". C4 D4 ."
vocal = { singer = "yoko", lyrics = "あ い" }

[sections.A]
bars = 1
clips = [{ track = "Lead", pattern = "phrase" }]
'@
New-Item -ItemType File -Path .\song.toml -Value $score -ErrorAction Stop | Out-Null
& $daw voice render .\song.toml --track Lead --out .\base.wav
& $daw voice render .\song.toml --track Lead --out .\trial.wav --candidate .\candidate
```

`base.wav` と `trial.wav` を開いて聴き比べます。候補の出力には `candidate_mgc_sha256` が表示されます。候補は今回の合成だけに使われ、`--candidate` を外せば元の歌声に戻ります。照合エラーが出たらコピーした場所と手順 4 の評価結果を確認してください。

## コードの試験とライセンス

手順 1 で有効にした環境で実行します。

```bash
uv pip install --python "$DAW_NNSVS_ENV/bin/python" 'pytest>=8,<9'
python -m pytest -q
```

自作コードは [AGPL-3.0-or-later](LICENSE) です。Copyright (c) 2026 tmaeda11235
