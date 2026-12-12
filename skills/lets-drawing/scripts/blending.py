"""PSD layer modes for the Skia raster compositor."""

from functools import cache

import skia

# The extra operations use straight color, with b for backdrop and s for source.
# In particular, Skia Plus would clamp after applying opacity to the source.
_RGB = {
    "linear_burn": "b + s - 1.0",
    "linear_dodge": "b + s",
    "darker_color": "luma(s) < luma(b) ? s : b",
    "lighter_color": "luma(s) > luma(b) ? s : b",
    "vivid_light": "float3(vivid(b.r,s.r), vivid(b.g,s.g), vivid(b.b,s.b))",
    "linear_light": "b + 2.0 * s - 1.0",
    "pin_light": "max(2.0 * s - 1.0, min(b, 2.0 * s))",
    "hard_mix": "float3(hardMix(b.r,s.r), hardMix(b.g,s.g), hardMix(b.b,s.b))",
    "subtract": "b - s",
    "divide": "b / max(s, float3(0.000001))",
}

# Each key also names the corresponding psd_tools.constants.BlendMode.
MODES = {
    "normal": "SrcOver",
    "multiply": "Multiply",
    "screen": "Screen",
    "overlay": "Overlay",
    "soft_light": "SoftLight",
    "hard_light": "HardLight",
    "darken": "Darken",
    "lighten": "Lighten",
    "color_dodge": "ColorDodge",
    "color_burn": "ColorBurn",
    "difference": "Difference",
    "exclusion": "Exclusion",
    "hue": "Hue",
    "saturation": "Saturation",
    "color": "Color",
    "luminosity": "Luminosity",
    **dict.fromkeys(_RGB),
}

_SHADER = """
uniform shader source;
uniform shader backdrop;
uniform float opacity;

float luma(float3 c) {
    return dot(c, float3(0.30, 0.59, 0.11));
}
float vivid(float b, float s) {
    if (s <= 0.0) return 0.0;
    if (s >= 1.0) return 1.0;
    return s < 0.5 ? 1.0 - (1.0-b)/(2.0*s) : b/(2.0*(1.0-s));
}
float hardMix(float b, float s) {
    // Compare in the same 8-bit domain as the PSD, including ties.
    float total = floor(255.0*b + 0.5) + floor(255.0*s + 0.5);
    return (total > 255.0 || (total == 255.0 && b > 0.5)) ? 1.0 : 0.0;
}
half4 main(float2 p) {
    float4 src = source.eval(p);
    float4 dst = backdrop.eval(p);
    float3 s = src.rgb / max(src.a, 0.000001);
    float3 b = dst.rgb / max(dst.a, 0.000001);
    float3 blended = clamp(BLEND_RGB, 0.0, 1.0);
    // Only the overlap changes color. Preserve coverage on transparent edges.
    src *= opacity;
    float overlap = src.a * dst.a;
    return half4(blended * overlap + src.rgb * (1.0 - dst.a) + dst.rgb * (1.0 - src.a),
                 src.a + dst.a - overlap);
}
"""


@cache
def _effect(mode):
    return skia.RuntimeEffect.MakeForShader(_SHADER.replace("BLEND_RGB", _RGB[mode]))


def composite(canvas, image, left, top, box, mode, opacity):
    native = MODES[mode]
    if native is not None:
        paint = skia.Paint(
            Alpha=round(255 * opacity),
            BlendMode=getattr(skia.BlendMode, "k" + native),
        )
        canvas.drawImage(image, left, top, paint=paint)
        return

    builder = skia.RuntimeShaderBuilder(_effect(mode))
    builder.setChild(
        "source", image.makeShader(localMatrix=skia.Matrix.Translate(left, top))
    )
    # Clip stacks have a translated canvas. Snapshot just the damaged rectangle.
    rect = skia.Rect.MakeLTRB(*box)
    device = canvas.getTotalMatrix().mapRect(rect).roundOut()
    snapshot = canvas.getSurface().makeImageSnapshot(device)
    builder.setChild(
        "backdrop", snapshot.makeShader(localMatrix=skia.Matrix.Translate(*box[:2]))
    )
    builder.setUniform("opacity", float(opacity))
    paint = skia.Paint(Shader=builder.makeShader(), BlendMode=skia.BlendMode.kSrc)
    canvas.drawRect(rect, paint)
