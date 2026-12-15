# 作画と再生の操作

`S` はインストールされた本スキルの絶対パス。シェルの作業場所は作品フォルダ。パスが相対指定ならシェルの現在位置が基準になる。作画用の Python は自分で作成した信頼できるものだけ実行する。スクリプトは通常の Python と同じ権限で実行される。

## 清書を引き継いで塗る例

先に[線画の手順](inking.md)で一筆ずつ描き、最後のバッチで下絵を隠す。**着彩の `art.py` はこの履歴全体を読み込む。** 筆を抜き出して別のキャンバスへ貼ると、交点や切り戻しの履歴が欠ける。

例では既存の「髪線」が線画の最下層。`left` と `right` は毛先で交わる2筆、`root` は根元で両方につながる既存の境界線を表す。3筆の見えている区間で囲まれた面を塗る。実際の履歴の層名、筆ID、原寸座標に置き換える。多くの房をまたぐ地色は[領域の塗り分け](inking.md#塗り分け)を使う。

```python
from drawing import Drawing

art = Drawing.load("ink/last/ink.json")
ink = art["髪線"]
art.stage("ベタ")
hair = art.layer("髪", below=ink, folder="ベタ/髪")
hair.fill_contour(["left", "right", "root"], "#ed95ab")
art.stage("影", weight=2)
shadow = art.layer("髪・投影", below=ink, folder="影/髪", mask_from=hair,
                   mode="multiply", opacity=.32)
shadow.stroke("M110 257 C177 316 190 433 145 536", "#ce6588", 68,
              pressure=[.4, 1, .85, .05])
shadow.mask("M135 289 C166 349 171 404 152 448", 27,
            pressure=[.1, 1, .16], opacity=.8)

art.stage("光", weight=2)
glow = art.layer("髪・反射", below=ink, folder="光/髪", mask_from=hair,
                 mode="normal", opacity=.56)
glow.stroke("M202 290 Q247 269 296 285", "#ffd7bb", 24,
            pressure=[.05, 1, .65, .1])
glow.mask("M253 266 Q258 279 257 298", 9, pressure=[1, .5, .04])
```

- `art.stage(name, weight=1)` は工程名と動画時間の相対配分。工程の実行順とレイヤーの積層順は独立している。PSDのフォルダ名は `folder` で指定する。
- `art.layer("固有名")` は最上段に追加し、`below=既存の下地` はその直下に挿入。普通のレイヤーはすべて下地にできる。`clip=下地` はその下地のクリップ列の一番上に自動配置。クリップした層をさらに下地にしない。
- `ink.set(visible=False)`、`shadow.set(opacity=.4, mode="multiply")`、`hair.move(below=ink)`。移動は下地と配下を一緒に。`move()` で一番上。使用できる26種類のモードと部位別の試し値は[レイヤーブレンド](blending.md)を参照。
- 着彩や仕上げ用の `stroke(パス, 色, 太さ, brush="colored_pencil")` のように[筆先を指定](brushes.md)できる。新しい線画はざらつきGペン、通常の塗りとマスクは丸ブラシが既定。筆圧指定時は経路長に沿って等間隔の倍率を補間する。抜きは `pressure=[.8,1,1,.75,.05]` など。一本の線に一回呼ぶ。`fill(パス, 色)` は影や光などの色面用。偶奇規則で穴も表現できる。`ellipse(中心x, 中心y, 半径x, 半径y, 色)`、`wash(色)` は楕円と全面塗り。
- 各操作の `opacity=0..1` は一筆の濃さ、`blur=数値` はぼかしの σ、`erase=True` はそのレイヤーの透明度を削る。色は `#RRGGBB`、`#RRGGBBAA`、`linear(始点, 終点, 色1, 色2, ...)`、`radial(中心, 半径, 色1, 色2, ...)`。筆圧と不透明度を分ける。
- `blur`、`linear`、`radial`、`soften` は任意。標準の影や艶は単色と筆圧から始める。見本で一部だけ影の縁が溶けていたら、例えば `shadow.soften("M179 475 Q154 516 145 536", 32, sigma=5, pressure=[.15, 1, .5])` でその区間をなぞる。幅と `sigma` は原寸px。強さは `opacity`。同じ層の既存の色と透明度だけが変わり、後続の筆、別の層、マスクには効かない。マスクで作った切れ目の縁には `mask(..., blur=...)` を使える。
- `art = Drawing.load("final/art.json")` からの追記も可能。`art["髪"]` で既存層を取り出す。元の線や塗りを直すなら、レシピの該当の一筆を変更し、後続の塗り分けを再確認する。修正前の履歴は別名で残す。

## フォルダーとマスク

- `folder="ベタ/髪"` を下地に指定すると PSD の中に実際の階層を作る。フォルダーは通過モード。子の `clip=hair` にはフォルダーを指定しない。後から同じフォルダーの層を作るとその中の最上段に入る。層名は作品全体で一意にする。
- [工程別のレイヤーツリー](layers.md)を先に決める。各フォルダは連続して積む。同じ工程に戻って描くときは既存の層を参照し、新しい層が必要なら同じフォルダ内に追加する。
- `mask_from=hair` は現在の下地の不透明な範囲を新しい層の編集可能なマスクに写す。`mask_exclude=[hand]` で手前の層の範囲を抜ける。どちらにも描画済みの下地を渡す。`clip` とは併用しない。
- `layer.mask(path, width, pressure=[...])` でマスクに一筆入れて隠す。`width` を省くと閉じた範囲を隠す。濃度は `opacity`。元の色の筆と別々に編集でき、マスクも一筆ずつ再生される。`reveal=True` はその場所のマスクを白く塗る。`mask_from` の外や `mask_exclude` で抜いた所にも色が戻り得るので、境界付近では削った筆を修正する。
- `linear_burn` は焼き込み（リニア）、`linear_dodge` は覆い焼き（リニア）・加算。色影は通常と乗算を比較する。[塗りの例](painting.md)に従い、明部に地色を残す。

## 影と光の形を検査する

大きな明暗を置いた時点と、仕上げを重ねた時点で出力先を分ける。全体と、髪から額、手から服など影を受ける面が変わる箇所を開く。

```sh
node "$S/scripts/run.mjs" paint-check art.py -o review/paint --max-edge 800
node "$S/scripts/run.mjs" paint-check art.py -o review/hair --crop 120 80 420 360 \
  --shadow-folder 影/髪 --light-folder 光/髪
```

- `review.png` は左上が影、右上が光、左下が線画を隠した版、右下が現在の絵。上段はマスクと不透明度を反映した各下地の濃さを単色で重ねる。色、合成モード、クリップ層での色の変化は下段で見る。下段では「表情」「仕上げ」の加筆も残る。
- 既定のフォルダは `影`、`光`、`線画`。異なる構成なら `info --layers` で確かめ、上記の指定や `--ink-folder` で配下を含めて選ぶ。影だけの段階では光の欄は黒一色になる。`--crop` は原寸で x y 幅 高さ、`--max-edge` は各欄の長辺の上限。
- `report.json` には隠した線画層と、影・光の表示中の下地ごとにマスク元と操作数が残る。集計は切り抜きに関係なく各層全体。`fill` は面、`stroke` は線、`mask_cut` はマスクの削り。`gradient` と `blur` は他の筆にも重複して数え、塗った後のぼかしは `soften` として数える。部位をまたいで同じ形が続いたら、該当層とマスク元を特定して[塗りの工程](painting.md)に戻る。

## 塗りの見本と加筆前後を並べる

1影の直後に `art.stage("加筆")` を入れておくと、`info` の `stages` に加筆を始める直前のイベント件数が出る。例の `320` をその件数に、両方の切り抜き範囲を実際の見本と作品に合わせる。

```sh
node "$S/scripts/run.mjs" info art.py
node "$S/scripts/run.mjs" preview art.py -o review/face-style.png \
  --reference inputs/style.jpg --reference-crop 210 160 600 500 \
  --crop 480 320 960 800 --compare --until 320 --paper '#ffffff' --max-edge 600
```

左から見本、1影、現在の絵。`--compare --until 320` を外すと見本と現在の絵の2枚になる。見本は一番左の一枠に縦横比を保って収める。`--reference-crop` は見本の表示方向で測った原寸の x y 幅 高さ、`--crop` は作品の原寸。同じ縦横比で、目から顎までの距離や前髪の幅がそろうように切り抜く。余白や人物の大きさが異なる全体図だけで判断しない。

`--gray`、`--mirror`、`--paper` は全ての欄に効く。線幅やブレンドの試し塗りにも見本を添えられる。見本が入るのは検査用プレビューのみ。作品のレイヤー、履歴、納品物にこの比較画像を使わない。

## 表示と書き出し

```sh
node "$S/scripts/run.mjs" preview art.py -o review/full.png --max-edge 1000 --paper '#ffffff'
node "$S/scripts/run.mjs" preview art.py -o review/check.png --gray --mirror --max-edge 600
node "$S/scripts/run.mjs" preview art.py -o review/face.png --crop 110 140 400 300 --zoom 2
node "$S/scripts/run.mjs" preview art.py -o review/before.png --compare --hide-folder 光 --hide-folder 影
node "$S/scripts/run.mjs" info art.py
node "$S/scripts/run.mjs" info art.py --layers
node "$S/scripts/run.mjs" stroke-check art.py -o review/order
node "$S/scripts/run.mjs" preview art.py -o review/blends.png --max-edge 600 \
  --try-blend '髪・反射' screen 0.25 --try-blend '髪・反射' linear_light 0.10
node "$S/scripts/run.mjs" export art.py -o final/art
node "$S/scripts/run.mjs" timelapse final/art.json -o final/art.mp4 --fps 30 --seconds 45 --max-edge 1920
```

- 各コマンドは `.py` と履歴 `.json` の両方を読める。出力先は自動作成、同名ファイルは置き換わる。`export` は拡張子を付けない。PNG・PSD・JSON を同じ名前で保存する。PSD は各層のラスターデータを保持する。PSD 上の後編集は JSON には戻らない。
- 最初の清書で [`preview --try-widths 0.8 1 1.25`](line-weight.md#同じ線で候補を比べる) を使うと、自動選択した線の太さだけを指定順に並べられる。`--try-brushes`、`--compare`、`--try-blend` とは別に実行する。
- `--crop` は x y 幅 高さ。`info` の stages は工程開始直前までのイベント件数と工程名。`preview --until 件数` でその瞬間を表示する。`--compare` を足すと左に途中経過（`--until`）や効果を隠した版（`--hide` で層、`--hide-folder` でフォルダとその配下）、右に現在の絵を同じ範囲と倍率で表示する。プレビューの一時的な表示変更は履歴に混ざらない。
- `info --layers` は下から順に層名、フォルダー、モード、不透明度、クリップ先、表示とマスクの有無を返す。`preview --try-blend 層名 モード 不透明度` は左端に現在の状態、右に各試行を指定順で並べる。不透明度は0〜1。各試行は独立し、`--until` や `--hide` があれば全列に適用する。対象とクリップ元は表示しておく。`--compare` とは併用しない。
- 下絵を映さない指定なら `timelapse` に `--hide-guides` を付ける。人物と追加素材の下絵、その表示待ちを動画から省く。元の履歴、PSD、筆の順番は保たれる。
- 動画は冒頭に完成1秒、末尾に完成3秒。透明部は白。各操作を少なくとも1フレームずつ見せる。一筆は長さやベジェ曲線の区間数にかかわらず、始点から終点まで一度に表示する。筆を離すと余りが切れる場合は、切る直前の全体を1フレーム見せてから切り戻す。`--seconds` は本編の目標秒数。全操作が入らないときは本編を自動延長する。余りの時間は工程の `weight` に応じて配分し、各操作の結果をそのまま保持する。

人物単独が標準。`--paper` の色は確認用で保存履歴に加えない。背景資料や追加指示がある場合は、先に人物単独を保存してから[オブジェクトの追加](objects.md)へ進む。

## 動画の見直し

`timelapse` は清書の筆ごとに、後で切り取る部分を履歴から逆算する。余分に引く両端や後続の筆で隠れる区間は、切られるまでオレンジの点線で表示する。同じ筆の中でも、そこから最後まで残る区間は最初から本来の色の実線になる。追加の指定は不要。点線は動画の途中表示だけに使い、通常のプレビュー、PNG、PSD、筆順JSONには加えない。

例えば `join` の1筆目は、毛先より先が点線のまま2筆目を待つ。2筆目を離す直前には両方の余りが点線で見え、離した瞬間に消える。`retrim` で隠れていた部分が戻るときは、その時点から確定した区間だけが実線になる。線の近さから将来の切り取りを推測しない。後続の筆を追加したら最新の履歴から動画を作り直す。

1. 通常は完成画の冒頭表示の後、下絵が一度で現れ、約0.6秒見えてから清書が始まる。清書後に隠れるか確かめる。`--hide-guides` の場合は冒頭から最初の一筆に移る。どちらも下絵を筆数に含めない。
2. 長い輪郭が現れる前後を連続フレームで開く。最初の表示で一筆の全体が揃い、実線と点線が同時に現れるか確認する。輪郭が意図せず複数回に分かれて現れたら、元の計画で同じ流れを別の筆に分けていないか確認する。
3. 各部位で最初と最後の筆を見比べる。顔や服の外周が一度に現れたり、手前の面で奥の線がまとめて消えたりしたら[筆順を検査](inking.md#筆順の確認)して清書から直す。複数の筆をレイヤーごとに一括表示しない。
4. 縫い目、織り目、光の粒などが続くところを見る。クリップの外を延々と走る筆も履歴には記録される。布地の見える範囲ごとに始点と終点を決め、隠れる区間だけの筆はレシピから除く。
5. 線画、ベタ、影、仕上げの切り替わりと最終フレームを確認する。直したら同じレシピから PSD・PNG・JSON を再出力し、新しい JSON から動画を作り直す。最終的な秒数と自動延長の有無を伝える。
