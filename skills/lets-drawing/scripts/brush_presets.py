"""Original tips. Shapes follow pen width, paper grain uses document pixels."""

import math
from dataclasses import dataclass
from itertools import pairwise

# Only new ink uses this default. Unmarked saved strokes always mean round.
DEFAULT_INK = "real_g_pen"


@dataclass(frozen=True)
class Tip:
    family: str
    label: str
    use: str
    profile: tuple | None = None
    flow: float = 1
    softness: float = 0
    grain: float = 0
    tooth: float = 1
    ratio: float = 1
    angle: float = 0
    tracks: tuple = ()
    pattern: str = ""
    cap: str = "round"

    def pressure(self, width):
        """Round off the shoulders of preset strokes before recording them."""
        if self.profile is None:
            return None
        # Monotone cubic interpolation keeps extrema without kinks at the knots.
        # A subpixel taper can fall between all of Skia's coverage samples.
        # Raise only the light end of the default profile, never user samples.
        minimum = min(max(self.profile), 0.7 / (width * self.ratio))
        knots = [max(value, minimum) for value in self.profile]
        slopes = [b - a for a, b in pairwise(knots)]
        tangent = [slopes[0]]
        for a, b in pairwise(slopes):
            tangent.append(2 * a * b / (a + b) if a * b > 0 else 0)
        tangent.append(slopes[-1])
        values = []
        for i, delta in enumerate(slopes):
            for j in range(6):
                t = j / 6
                value = (
                    knots[i]
                    + t * t * (3 - 2 * t) * delta
                    + t * (1 - t) * ((1 - t) * tangent[i] - t * tangent[i + 1])
                )
                values.append(round(value, 6))
        return [*values, knots[-1]]


# Pressure defaults are sampled along the stroke. Explicit pressure always wins.
SWEEP = (0.16, 0.71, 1, 0.93, 0.54, 0.04)
POINT = (0.48, 0.93, 1, 0.72, 0.32, 0.02)
SKETCH = (0.4, 0.72, 0.92, 0.84, 1, 0.62, 0.3)
BROAD = (0.63, 1, 0.98, 0.82, 0.52)
# Each pair is the left and right edge of one tuft as fractions of the radius.
BRISTLES = (
    (-1, -0.93),
    (-0.82, -0.63),
    (-0.58, -0.23),
    (-0.19, 0.37),
    (0.41, 0.73),
    (0.78, 0.83),
    (0.91, 0.98),
)
DRY = (
    (-0.98, -0.91),
    (-0.86, -0.83),
    (-0.71, -0.52),
    (-0.48, -0.42),
    (-0.36, 0.02),
    (0.15, 0.29),
    (0.34, 0.41),
    (0.56, 0.63),
    (0.78, 0.89),
    (0.95, 1),
)
RAKE = tuple((i / 4 - 0.0625, i / 4 + 0.0625) for i in range(-3, 4))

# fmt: off
PRESETS = {
    "round": Tip("Ink", "丸ブラシ", "均一な輪郭、ベタの補修"),
    "g_pen": Tip("Ink", "Gペン", "顔や体の外形、漫画の主線", (.22, .76, 1, .55, .09), ratio=.92, angle=35),
    "real_g_pen": Tip("Ink", "ざらつきGペン", "強弱と紙目を残す主線", (.16, .6, 1, .81, .39, .06), grain=.28, ratio=.88, angle=38),
    "maru_pen": Tip("Ink", "丸ペン", "細い毛先、下まつげ、細密線", (.12, .43, .63, .53, .28, .02)),
    "kabura_pen": Tip("Ink", "カブラペン", "抑揚を抑えた頬や衣服の輪郭", (.66, .92, 1, .94, .62), ratio=.84, angle=-28),
    "fineliner": Tip("Ink", "ミリペン", "定幅の縫い目、建物、金具", cap="butt"),
    "ballpoint": Tip("Ink", "ボールペン", "薄い走り書き、細かいハッチング", (.68, .83, .76, .9, .74), flow=.88, grain=.32, tooth=.8),
    "brush_pen": Tip("Ink", "筆ペン", "まつげの根元、勢いのある払い", POINT, ratio=.76, angle=-49),

    "mechanical_pencil": Tip("Pencil", "シャープペンシル", "精密な下描き、細い内線", (.64, .8, .84, .78, .57), flow=.87, grain=.42, tooth=.75),
    "hard_pencil": Tip("Pencil", "硬質鉛筆", "補助線、薄いしわ", (.38, .72, .82, .66, .25), flow=.65, softness=.045, grain=.63, tooth=.85),
    "pencil": Tip("Pencil", "鉛筆", "紙の目が見える線画、髪", SKETCH, flow=.96, softness=.065, grain=.72),
    "soft_pencil": Tip("Pencil", "濃い鉛筆", "濃い輪郭、目元、重なり", (.48, .9, 1, .94, .68, .19), softness=.095, grain=.54, tooth=1.25),
    "sketch_pencil": Tip("Pencil", "ラフ鉛筆", "かすれた速い線、布の折れ", (.2, .71, .63, 1, .58, .3, .07), softness=.085, grain=.97, tooth=1.45),
    "side_pencil": Tip("Pencil", "寝かせた鉛筆", "広い影、頬の面", BROAD, flow=.73, softness=.08, grain=.87, tooth=1.4, ratio=.32, angle=-50),
    "colored_pencil": Tip("Pencil", "色鉛筆", "血色、毛先、重色", SWEEP, flow=.8, softness=.07, grain=.76, tooth=1.15, ratio=.72, angle=63),
    "charcoal": Tip("Pencil", "木炭", "暗部の量感、太いラフ", SKETCH, softness=.115, grain=.94, tooth=2.4),

    "charcoal_block": Tip("Dry", "角木炭", "大きな明暗の分割", BROAD, grain=.83, tooth=3.7, ratio=.42, angle=65, cap="flat"),
    "conte": Tip("Dry", "コンテ", "角を生かす素描", (.47, .84, 1, .76, .43), grain=.57, tooth=1.65, ratio=.69, angle=45, cap="flat"),
    "chalk": Tip("Dry", "チョーク", "粉っぽい白線、明色の擦れ", grain=1, tooth=2.1, cap="butt"),
    "pastel": Tip("Dry", "ソフトパステル", "頬や布に淡い色を差す", BROAD, flow=.78, softness=.18, grain=.7, tooth=2.6),
    "oil_pastel": Tip("Dry", "オイルパステル", "不透明な粗い色面", (.8, .98, 1, .95, .74), softness=.025, grain=.37, tooth=2.7, ratio=.79, angle=-63),
    "crayon": Tip("Dry", "クレヨン", "素朴な輪郭、絵本の色面", grain=.86, tooth=2, pattern="wax"),
    "dry_ink": Tip("Dry", "かすれペン", "掠れを交えた漫画線", POINT, grain=.81, tooth=1.3, pattern="wax"),
    "dry_brush": Tip("Dry", "ドライブラシ", "繊維の擦れ、毛先", SWEEP, grain=.82, tooth=1.8, tracks=DRY),

    "fountain_pen": Tip("Pen", "万年筆", "向きで太さが変わる細線", (.54, .89, .94, .79, .38), flow=.93, ratio=.52, angle=-32),
    "gel_pen": Tip("Pen", "ゲルペン", "両端にインクを残す短い照り", (.98, .76, .72, .75, 1)),
    "felt_tip": Tip("Pen", "サインペン", "丸い端の太い輪郭", flow=.97, softness=.062, grain=.12, tooth=1.4),
    "marker": Tip("Pen", "丸芯マーカー", "重ねて色を深める面", flow=.52, softness=.035),
    "chisel_marker": Tip("Pen", "角芯マーカー", "服の折れ、直線的な着彩", flow=.68, ratio=.36, angle=57, cap="flat"),
    "highlighter": Tip("Pen", "蛍光マーカー", "下の色を残す広い明色", flow=.31, ratio=.24, angle=78, cap="flat"),
    "calligraphy": Tip("Pen", "平ペン", "方向で太細をつける飾り線", ratio=.16, angle=-42, cap="flat"),
    "pixel": Tip("Pen", "ドットペン", "アンチエイリアスなしのピクセル線", cap="pixel"),

    "sumi": Tip("Paint", "墨筆", "墨の入りと長い払い", (.28, 1, .89, .61, .43, .18, .01), grain=.18, softness=.042, ratio=.81, angle=48),
    "flat_brush": Tip("Paint", "平筆", "一筆で置くセル影、布の折れ", BROAD, ratio=.55, angle=72, cap="flat"),
    "bristle": Tip("Paint", "毛筆", "毛束、木目、織り目", POINT, tracks=BRISTLES),
    "oil": Tip("Paint", "油彩風", "筆筋を残す厚い面", BROAD, grain=.2, tooth=2, tracks=((-1,-.84),(-.78,.23),(.26,.72),(.8,.98))),
    "gouache": Tip("Paint", "ガッシュ", "紙目を残す不透明な塗り", BROAD, grain=.24, tooth=2.3, ratio=.73, angle=62, cap="flat"),
    "watercolor": Tip("Paint", "透明水彩風", "顔料のむらを残す薄い重色", SKETCH, flow=.58, softness=.075, grain=.68, tooth=1.6, pattern="wash"),
    "wash": Tip("Paint", "薄墨", "広い一段の淡い陰", BROAD, flow=.36, softness=.14, grain=.51, tooth=3.1, pattern="wash"),
    "soft_round": Tip("Paint", "ソフト丸筆", "境目の柔らかい短い加筆", flow=.93, softness=.165),

    "airbrush": Tip("Effects", "エアブラシ", "狭い血色、柔らかな光", flow=.57, softness=.36),
    "spray": Tip("Effects", "スプレー", "飛沫、まばらな粒子", softness=.22, grain=1, tooth=1.35, pattern="spray"),
    "stipple": Tip("Effects", "点描", "不規則な点による陰", grain=1, tooth=2.1, pattern="stipple"),
    "halftone": Tip("Effects", "網点", "漫画調の面や髪の影", pattern="dots"),
    "hatching": Tip("Effects", "斜線", "頬、布の平行な陰", pattern="hatch", angle=-52),
    "crosshatch": Tip("Effects", "交差斜線", "密度を上げたい暗部", pattern="cross", angle=-40),
    "double_line": Tip("Effects", "二重線", "平行な飾り、パイピング", tracks=((-1,-.62),(.62,1))),
    "rake": Tip("Effects", "くし筆", "髪やファーの細い束", SWEEP, tracks=RAKE),
}
# fmt: on


def preset(name):
    if not isinstance(name, str) or name not in PRESETS:
        raise ValueError(f"Unknown brush {name!r}. See the brushes command")
    return PRESETS[name]


def paper_ink(event):
    """Only continuous ink may supply a solid barrier beneath paper grain."""
    if "brush" not in event or event.get("on_mask") or event.get("erase"):
        return False
    tip = preset(event["brush"])
    return tip.grain > 0 and not tip.tracks and tip.pattern in ("", "wax")


def settings(name, seed=0, grain_scale=1, angle=None):
    """Keep old round-pen histories unchanged and omit unused defaults."""
    tip = preset(name)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Brush seed must be an unsigned 32-bit integer")
    if type(grain_scale) not in (float, int) or not 0.1 <= grain_scale <= 64:
        raise ValueError("Use grain_scale between 0.1 and 64")
    if angle is not None and (
        type(angle) not in (float, int) or not math.isfinite(angle)
    ):
        raise ValueError("Brush angle must be finite")
    result = {} if name == "round" else {"brush": name}
    if tip.grain or tip.pattern:
        if seed:
            result["seed"] = seed
        if grain_scale != 1:
            result["grain_scale"] = grain_scale
    if angle is not None and (tip.ratio != 1 or tip.pattern in ("hatch", "cross")):
        result["angle"] = angle % 360
    return result
