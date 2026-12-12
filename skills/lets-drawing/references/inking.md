# ペン入れから下塗りまで

## アタリと線の選択

清書用ラフと同じ縦横比でキャンバスを作る。薄い別層に頭の球・顔の中心線・肩や手・髪の大きな流れを少ない筆で引く。資料と両目・顎の傾き、手と小物の持ち方、飾りがどちら側かを照合する。外周から内側、前後の重なり、指、装飾、顔と進め、アタリは清書後に `guide.set(visible=False)` で隠す。アタリのままの全面切り替えは動画でちらつくので、清書が重なるまで薄く残す。

- 短辺の0.15〜0.25%程度を主線の出発点にする。顎下・髪の重なり・袖下は一段太く、光側・髪の内線・服のしわは細く。先細りにするのは遊び毛やしわの自由端。閉じる線同士は交点まで幅を保つ。
- 曲線に沿って筆圧の山を一つ作る。頬から顎や毛束の長いカーブは折れごとに細切れにせず、少ない制御点で引き直す。暗い赤紫や茶を基準に、目と外周の読みやすさを残す。
- 下描きの線を使う場合は、次の例で候補を見てから採否を決める。自動候補は長さ順。範囲ごとに並べ替え、接続・省く線・線幅を決める。濃いまつ毛の塊、手、小さい装飾は細線化で形を失いやすい。該当候補を除き、まつ毛なら上下の輪郭で閉じた面を描き直す。

```python
from inking import trace, line_map

lines = trace("concept/line.png", art)
line_map("concept/line.png", art, lines, "plan.png", start=0, end=30)
ink = art.layer("清書")
for i, line in enumerate(lines):
    x0, y0, x1, y1 = line.box
    # Select and adjust candidates here after inspecting the plan.
    line.draw(ink, "#502d46", art.width * .002)
```

`trace` は暗線の白地・透明地のみ。線位置をキャンバス座標へ合わせ、`path`、`pressure`、`weight`、`box` を返す。薄い線が消えたら `threshold=205` を少し上げる。元の px 単位で `min_length=4`、単純化の許容幅 `tolerance=.85` を調整。数値を下げると短い線や細部も拾う。ノイズも増えるので目視する。線画単独を白地で開き、顔・交点・小物を200%表示して引き直す。

## 塗り分け

閉じたパスは同じ形を下地に `fill` できる。複雑な線画には `Regions` を使う。背景・髪・肌・服・隙間の内側に代表点を取り、線の修正後は領域番号が変わるため点から取り直す。

```python
from regions import Regions

r = Regions(art, [ink], close=1)
r.map("regions.png", min_area=40)
warnings = []
palette = r.sample("concept/flat.png", warnings=warnings)
print(warnings)
skin = art.layer("肌", below=ink)
# Replace coordinates with interior points on this canvas.
parts = r.parts({"顔": [(300, 320)], "髪": [(260, 170)], "背景": [(5, 5)]})
for i in parts["顔"]:
    r.fill(skin, i, "#ffe4dc")
remaining = [(i, r.box(i), palette[i]) for i in r.ids
             if i not in r.painted and i not in parts["背景"] and r.area(i) > 20]
```

- `r.parts` は同じ部位の複数の代表点を重複しない領域番号にまとめる。番号0は線上。別部位へつながった場合や点が線上の場合は座標付きで止まる。点を置き直すか、領域図で問題を見つけて線を修正してから再実行する。
- `warnings` は一領域に異なる色がまとまって存在する候補の領域番号、座標と面積。見本と重ねて色漏れ、位置ずれ、柄を区別する。目やボタンを後から別層で描く場合などは、その部分を記録し、完成時に確認する。
- 領域図で同色につながった別部品は切れ目を探してペン入れに戻る。意図的な線の抜けは非表示の境界用レイヤーを作り、補助線を引いて `Regions(art, [ink, guide])` に渡す。`close` は微小な隙間を閉じる半径。上げすぎると髪の隙間や指先が潰れる。
- `r.ids` は面積順。`r.sample` は見本をキャンバス寸法に合わせ、領域内の色の中央値を返す。細い部品は線の色を拾いやすい。設定資料の色と照合し、同じ材質のベタは整理する。白目と白い服、前髪と後ろ髪のように影や重なりが異なる部位は別の下地に分ける。
- 全面の背景はまだ描かず、検査色 `--paper '#18d4aa'` と濃色で外周を点検する。袖口、髪と頬、指の間、小物の穴の塗り漏れと、背景であるべき抜けを区別。必要なら `fill` や `erase=True` で修正する。顔の左右の目を別に見てから全体へ戻し、表情と視線を確かめる。
