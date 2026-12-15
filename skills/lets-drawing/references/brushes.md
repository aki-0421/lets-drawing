# ブラシを選ぶ

**新しい線画の既定はざらつきGペン（`real_g_pen`）。** 紙目がうっすら残り、入りと払いに強弱がつく。指示や見本に持ち替える理由がなければ、外形も細部もこのペンで始める。

## 指示と絵を見て決める

1. **ユーザーの指定を優先する。** 「全て鉛筆」「前髪だけ色鉛筆」「主線は均一」の範囲を区別する。「この線を維持」なら、既存の筆の形と質感を残す。続きは採用済みの筆を引き継ぐ。
2. **見本の線そのものを観察する。** 原寸で頬や袖の長い弧、毛先、まつげの根元を見る。線の中の紙目、縁の硬さ、太細、向きによる差を読む。地色にも一様にある粒や画像圧縮の乱れは、線の紙目と区別する。ポーズ用の写真や生成ラフの仮線だけで筆を決めない。
3. **必要なところだけ持ち替える。** まず[線幅](line-weight.md)と色を保って比較する。主線の手触りが合っていれば太さや濃さだけを変えてよい。部位ごとに異なる筆を割り当てる必要はない。絵柄に合わせて自分で選び、使用範囲と理由を作品の `state.md` に短く残す。

| 見本や依頼で目立つ特徴 | 最初に試す筆 | 比較するポイント |
|---|---|---|
| 線が細く、少し紙目のあるアニメ調 | `real_g_pen` | 頬の長い線が自然に続き、毛先の払いが読めるか |
| つるっとした漫画線、くっきりしたセル画 | `g_pen`、抑揚が小さければ `kabura_pen` | 大きな輪郭で太さの変化を比べる。均一指定には `round` |
| 明るい繊細な髪、睫毛、細いしわ | `maru_pen`、色味のある薄い線なら `colored_pencil` | 縮小して消えるときは `real_g_pen` の細部幅に戻す |
| ラフを生かした鉛筆線 | `pencil`、外形が薄ければ `soft_pencil` | 薄い内線は `hard_pencil`、一定の芯の細さは `mechanical_pencil` |
| 濃淡と大きな払い、黒いまつげの根元 | `brush_pen`、墨の縁なら `sumi` | 筆先を抜く向きと、隣の線が潰れないかを見る |
| 金具、眼鏡、縫い目、図案 | `fineliner`、端を丸めるなら `round` | 厳密な定幅なら `pressure: null`。角度で太さが変わる平ペンは避ける |
| 紙の繊維や布の擦れが見える | `dry_brush`、`chalk`、`pastel` | 太い範囲に限って試す。2pxほどの主線では粒や溝が線幅を占めやすい |
| 平らな影に手の跡が残る | `flat_brush`、`gouache`、`colored_pencil` | [1影](painting.md#1影の段階で一度止める)の端だけに置く。広い地色を残す |

髪の艶や頬にだけ筆跡がある絵では、その加筆だけを変える。毛束に沿う長短の線は一筆ずつ描き、平行線をまとめて引く `rake` は束の一部分に使う。目の下の数本の斜線は色鉛筆で間隔を描き分ける。規則的な斜線や網点が見本にあるときは、それぞれの模様の筆を選ぶ。画面全体に粒子や立体的な照りを足さない。

## 試し描き

```sh
node "$S/scripts/run.mjs" brushes -o review/brushes.png
node "$S/scripts/run.mjs" brushes --only real_g_pen g_pen pencil soft_pencil --json
node "$S/scripts/run.mjs" preview ink/first/ink.json --hide 清書用下絵 \
  --try-brushes real_g_pen pencil soft_pencil --paper '#ffffff' \
  --crop 210 120 320 310 --zoom 2 -o review/brush-trials.png
```

- `brushes` は名前と用途の一覧。任意の `-o` で各筆の既定筆圧を使った4pxと22pxの見本を出す。`--only` は指定順、`--json` では `default_ink` が既定の目印。
- `--try-brushes` は指定順に、**記録済みの軌跡、幅、筆圧、切り戻しを固定**し、`batch` の線だけを一時的に描き分ける。表情・塗り・色トレスは維持する。既定筆圧の差だけで区別する筆は似た結果になるので一覧も見る。比較用の下絵名と切り抜き範囲は実際の絵に合わせる。
- [`--reference`](operations.md#塗りの見本と加筆前後を並べる) で見本を左端に添えられる。`--try-widths`、`--try-blend`、`--compare` とは別に試す。比較結果は履歴を変えない。採用時は清書計画に戻って実際の筆圧で再実行し、接点、隙間、塗り分けと縮小時の見え方を再確認する。

## 清書での指定

[清書計画](inking.md)の `ink_style.preset` は線幅、`brush` は筆の種類。次は主線をざらつきGペンにし、細部に滑らかな細線、強調に太い払いが必要だった場合の例。

```json
{
  "ink_style": {
    "preset": "anime",
    "brush": "real_g_pen",
    "brushes": {"detail": "maru_pen", "accent": "brush_pen"}
  }
}
```

優先順は各行の `brush`、`defaults.brush`、`ink_style.brushes` の該当役割、`ink_style.brush`、`real_g_pen`。役割は `outline`、`form`、`detail`、`accent`。全行に効く `defaults.brush` を置くと役割別の指定を上書きする。作品全体の指定には `ink_style` を使い、続きの `base` で引き継ぐ。採用した名前は `fit.json` の各筆の `brush` で確認する。

保存済みの履歴で `brush` がない筆は丸ブラシとして再生される。旧作のタッチを維持する追記や、旧計画を描き直すときは `"brush":"round"` を明示する。新規線画の既定が使われるのは、これから記録する筆だけ。

- **筆圧**　省略すると筆ごとの入り抜きが効く。原寸で細い先が消えにくいように既定の筆圧には下限がある。一定の太さを狙うときは丸い筆で `"pressure":null`。清書で `uniform` を選ぶと既定の入り抜きは省かれる。配列を指定すると経路長に沿った幅の倍率になる。接点では切り戻した後の太さも確認する。
- **粒の大きさ**　`grain_scale` は原寸基準の倍率（既定1、0.1〜64）。粒が点々に分かれる細線では小さくし、太い紙目や網点では大きくする。紙目はキャンバスに固定される。`seed` は粒の配置を選ぶ0〜4294967295の整数（既定0）。規則的な網点と斜線の間隔は `grain_scale` で調整する。
- **角度**　`angle` はペン先の長軸、または斜線の向き。画面右が0度、時計回りが正。平ペンをペン先の長軸に沿って動かすと細く、直角に動かすと太くなる。丸い筆は角度で変化しない。

## 塗りと仕上げ

通常の着彩、消しゴム、マスクは丸ブラシから始める。表情の線にも清書の手触りを引き継ぐなら `art.ink_brush("form")` と `art.ink_width("form")` を使う。以下は既存の表情層 `lashes` と仕上げ層 `cheek` に描く例。

```python
lashes.stroke("M124 108 Q146 90 168 102", "#4a3045",
              art.ink_width("form"), brush=art.ink_brush("form"))
cheek.stroke("M138 131 L146 125", "#c97676", 1.8, brush="colored_pencil",
             pressure=[.16, .9, .08], opacity=.65, seed=7)
```

`stroke(..., erase=True)` や幅付きの `mask(..., brush="chalk")` にも同じ筆を使える。面の `fill` やバケツの `Regions.fill` は単色や指定した色のまま残る。鉛筆など連続する筆の紙目は塗り分け用の境界では除外される。実際に開いた線や消した範囲は残る。飛沫、網点、くし筆や二重線を塗り分けの囲みに使わない。

## ブラシ早見表

| 用途 | ブラシ名 |
|---|---|
| ペン入れ | 丸ブラシ `round`、Gペン `g_pen`、ざらつきGペン `real_g_pen`、丸ペン `maru_pen`、カブラペン `kabura_pen`、ミリペン `fineliner`、ボールペン `ballpoint`、筆ペン `brush_pen` |
| 鉛筆・素描 | シャープペンシル `mechanical_pencil`、硬質鉛筆 `hard_pencil`、鉛筆 `pencil`、濃い鉛筆 `soft_pencil`、ラフ鉛筆 `sketch_pencil`、寝かせた鉛筆 `side_pencil`、色鉛筆 `colored_pencil`、木炭 `charcoal` |
| 乾いた画材 | 角木炭 `charcoal_block`、コンテ `conte`、チョーク `chalk`、ソフトパステル `pastel`、オイルパステル `oil_pastel`、クレヨン `crayon`、かすれペン `dry_ink`、ドライブラシ `dry_brush` |
| 製図・マーカー | 万年筆 `fountain_pen`、ゲルペン `gel_pen`、サインペン `felt_tip`、丸芯マーカー `marker`、角芯マーカー `chisel_marker`、蛍光マーカー `highlighter`、平ペン `calligraphy`、ドットペン `pixel` |
| 塗り | 墨筆 `sumi`、平筆 `flat_brush`、毛筆 `bristle`、油彩風 `oil`、ガッシュ `gouache`、透明水彩風 `watercolor`、薄墨 `wash`、ソフト丸筆 `soft_round` |
| 模様・効果 | エアブラシ `airbrush`、スプレー `spray`、点描 `stipple`、網点 `halftone`、斜線 `hatching`、交差斜線 `crosshatch`、二重線 `double_line`、くし筆 `rake` |

筆先の形、紙目、濃さ、毛束による独自の表現。水彩風は顔料のむら、油彩風は筆の溝を表す。水の拡散、下の絵の具との混色、絵の具の厚みはシミュレートしない。線画での選択には [CLIP STUDIO TIPS のペン入れ例](https://tips.clip-studio.com/ja-jp/articles/3837)と[Krita の線画ガイド](https://docs.krita.org/en/tutorials/inking.html)も参考になる。
