# コマ枠と写植を試す

[原稿制作](production.md)で長方形のコマと楕円のフキダシ、四角い地の文を扱うときは [manga_page.py](../scripts/manga_page.py) を使える。ネームで文字の場所を確保し、仕上げでも同じ座標を使う。人物、背景、線画、効果線、トーンは `lets-drawing` で描く。

## 台詞の配置を先に見る

[花屋のネーム](storyboard.md#花屋の最終日のネーム例)の配置例。作品フォルダの `page.py` に置く。これは枠と台詞の位置を見るための版。絵を入れるときは下の「原稿に重ねる」に従う。

```python
import os

from drawing import Drawing
from manga_page import MangaPage

art = Drawing(1200, 1600)
art.layer("原稿用紙").wash("#ffffff")
panels = {
    "p01-c01": (550, 48, 602, 446),
    "p01-c02": (48, 48, 482, 446),
    "p01-c03": (48, 530, 1104, 338),
    "p01-c04": (815, 904, 337, 648),
    "p01-c05": (48, 904, 747, 648),
}
page = MangaPage(art, panels, font=os.environ["MANGA_FONT"], weight=5)
art.stage("コマ枠")
page.frames()
art.stage("フキダシと写植")
page.say("p01-c01", (882, 75, 215, 304), "これ、\nください", size=38, tail=(856, 340))
page.say("p01-c02", (364, 70, 134, 280), "贈り物で", size=38, tail=(335, 312))
page.say("p01-c02", (72, 240, 120, 210), "はいよ", size=38, tail=(218, 370))
page.say("p01-c05", (500, 928, 250, 380), "長い間、\nありがとう", size=38, tail=(775, 1090))
```

作業場所は作品フォルダ。`D` と `M` はそれぞれ導入済みの `lets-drawing` と `lets-manga` の絶対パス。例は作品直下の `.agents/skills/` に導入した場合。使える日本語フォントの実在するパスを選ぶ。

```sh
D="$PWD/.agents/skills/lets-drawing"
M="$PWD/.agents/skills/lets-manga"
export MANGA_FONT="/System/Library/Fonts/ヒラギノ角ゴシック W5.ttc"
PYTHONPATH="$M/scripts" node "$D/scripts/run.mjs" preview page.py -o review/layout.png --max-edge 960
```

- 寸法は原寸px、枠もフキダシも左上を起点に `(x, y, 幅, 高さ)`。コマは読み順で登録し、各コマ内の台詞も読み順で呼ぶ。`weight` は枠線の太さ。`tail` はページ上での尾の先端。吹き出しの外かつコマの内側に置き、話者の顔を覆わないようにする。
- 縦書きは一文字ずつ上から下へ進み、`\n` で次の列を左に作る。各列の先頭をそろえ、最長の列を基準に上下中央に置く。横書きは `vertical=False`。地の文は `caption=True` とし、尾は付けない。無言のコマは `say` を呼ばず、枠だけならフォントも不要。
- `font` にはローカルのアウトラインフォントを指定し、コレクションは `font_index` で書体を選ぶ。縦書きはフォントにある `vert`・`vrt2` の単一字形置換を利用する。句読点と長音の向きを確認する。ルビ、縦中横、複雑な組版は手動で別に配置する。
- 枠の重なり、尾を含むフキダシの面の重なり、コマ外への逸脱、欠字、文字の収まりを検査する。文字があふれたら改行、分割、位置を直す。線の太さによる接触、人物との重なり、話者や読む順はページ画像で確認する。

## 原稿に重ねる

原画には仮の枠や文字を含めない。同じ原寸の一ページを `lets-drawing` で描き、下絵を隠した履歴を保存する。例の `art = Drawing(...)` と用紙の行を `art = Drawing.load("page-art.json")` に置き換える。用紙の白が原画にない場合は元のレシピで最下部に用紙を置く。フキダシの位置を人物に合わせ直し、原画と別名で書き出す。

```sh
PYTHONPATH="$M/scripts" node "$D/scripts/run.mjs" export page.py -o final/p01
node "$D/scripts/run.mjs" preview final/p01.json --compare --hide-folder 写植 --hide-folder フキダシ -o review/before-text.png
```

`frames()` は絵の上にコマ間の白と枠線を重ねる。枠の向こう側にある別のコマの絵までは消えない。越境箇所は元の絵にマスクを付ける。斜めの枠、変形した叫びのフキダシ、枠を越える演出はその形を別層で作る。

文字はフォントの輪郭として履歴に入り、保存後の再生ではフォントが不要になる。PSDでは「写植」と「フキダシ」を独立して表示・移動できる画素層にする。台詞を変えるときは `page.py` と台本を直し、元の履歴から再出力する。再編集用にフォント名と書体番号も記録する。
