import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

S = 1024  # draw size, downsampled later


def rounded_mask(size, radius):
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size - 1, size - 1], radius, fill=255)
    return m


def inferno(v):
    # small inferno-like ramp (black -> purple -> red -> orange -> yellow)
    stops = [(0.0, (0, 0, 4)), (0.25, (87, 16, 110)), (0.5, (188, 55, 84)), (0.75, (249, 142, 9)), (1.0, (252, 255, 164))]
    v = min(max(v, 0.0), 1.0)
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if v <= b:
            t = (v - a) / (b - a)
            return tuple(int(ca[i] + (cb[i] - ca[i]) * t) for i in range(3))
    return stops[-1][1]


def glow(img, radius, strength=1.0):
    g = img.filter(ImageFilter.GaussianBlur(radius))
    if strength != 1.0:
        a = np.asarray(g).astype(np.float32)
        a[..., 3] *= strength
        g = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    out = Image.alpha_composite(g, img)
    return out


# ---------------------------------------------------------------- A: waterfall + antenna
def icon_a():
    bg = Image.new("RGBA", (S, S), (14, 18, 32, 255))
    d = ImageDraw.Draw(bg)
    # waterfall in the lower 55%: rows of noise with a bright signal stripe
    rng = np.random.default_rng(4)
    top = int(S * 0.50)
    h = S - top
    cols = 64
    rows = 36
    cw = S / cols
    rh = h / rows
    for r in range(rows):
        for c in range(cols):
            x = c / cols
            sig = 0.95 * math.exp(-((x - 0.5) / 0.045) ** 2) + 0.55 * math.exp(-((x - 0.22) / 0.03) ** 2) * (r % 9 < 5) \
                + 0.45 * math.exp(-((x - 0.78) / 0.025) ** 2) * ((r // 4) % 2)
            v = 0.12 + 0.18 * rng.random() + sig
            d.rectangle([c * cw, top + r * rh, (c + 1) * cw + 1, top + (r + 1) * rh + 1], fill=inferno(v))
    # fade the waterfall top edge into the background
    fade = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fade)
    for i in range(80):
        fd.line([(0, top + i), (S, top + i)], fill=(14, 18, 32, int(255 * (1 - i / 80))))
    bg = Image.alpha_composite(bg, fade)
    # antenna and waves
    fg = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    g = ImageDraw.Draw(fg)
    cx, cy = S // 2, int(S * 0.33)
    white = (240, 248, 255, 255)
    cyan = (64, 220, 255, 255)
    g.polygon([(cx - 70, int(S * 0.62)), (cx + 70, int(S * 0.62)), (cx + 14, cy + 30), (cx - 14, cy + 30)], fill=white)
    g.ellipse([cx - 46, cy - 46, cx + 46, cy + 46], fill=white)
    for k, r in enumerate((130, 215, 300)):
        w = 46 - k * 6
        for sgn in (-1, 1):
            start, end = (-50, 50) if sgn > 0 else (130, 230)
            g.arc([cx - r, cy - r, cx + r, cy + r], start, end, fill=cyan, width=w)
    fg = glow(fg, 18)
    img = Image.alpha_composite(bg, fg)
    img.putalpha(rounded_mask(S, 190))
    return img


# ---------------------------------------------------------------- B: spectrum peak
def icon_b():
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    bg = Image.new("RGBA", (S, S), (10, 14, 26, 255))
    d = ImageDraw.Draw(bg)
    # subtle grid
    for i in range(1, 8):
        d.line([(i * S / 8, 0), (i * S / 8, S)], fill=(30, 40, 64, 255), width=3)
        d.line([(0, i * S / 8), (S, i * S / 8)], fill=(30, 40, 64, 255), width=3)
    xs = np.linspace(0, 1, 400)
    rng = np.random.default_rng(7)
    noise = np.convolve(rng.random(400), np.ones(6) / 6, mode="same")
    y = 0.80 - 0.05 * noise - 0.62 * np.exp(-((xs - 0.5) / 0.05) ** 2) - 0.22 * np.exp(-((xs - 0.2) / 0.03) ** 2) \
        - 0.16 * np.exp(-((xs - 0.8) / 0.025) ** 2)
    pts = [(int(x * S), int(v * S)) for x, v in zip(xs, y)]
    # gradient fill under the trace
    fill = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(fill)
    poly = pts + [(S, S), (0, S)]
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    grad = Image.new("RGBA", (S, S))
    ga = np.zeros((S, S, 4), np.uint8)
    t = np.linspace(0, 1, S)[:, None]
    ga[..., 0] = (20 + 30 * (1 - t)).astype(np.uint8)
    ga[..., 1] = (120 + 100 * (1 - t)).astype(np.uint8)
    ga[..., 2] = (255 - 60 * t).astype(np.uint8)
    ga[..., 3] = (200 * (1 - t) + 30).astype(np.uint8)
    grad = Image.fromarray(ga)
    fill.paste(grad, (0, 0), mask)
    bg = Image.alpha_composite(bg, fill)
    line = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(line).line(pts, fill=(120, 240, 255, 255), width=22, joint="curve")
    line = glow(line, 22)
    bg = Image.alpha_composite(bg, line)
    # peak marker
    pk = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    pdw = ImageDraw.Draw(pk)
    px, py = int(0.5 * S), int(min(y) * S) - 70
    pdw.polygon([(px - 40, py - 40), (px + 40, py - 40), (px, py + 10)], fill=(255, 196, 64, 255))
    bg = Image.alpha_composite(bg, glow(pk, 10))
    bg.putalpha(rounded_mask(S, 190))
    return bg


# ---------------------------------------------------------------- C: radar scope with plane
def icon_c():
    bg = Image.new("RGBA", (S, S), (6, 20, 14, 255))
    d = ImageDraw.Draw(bg)
    cx = cy = S // 2
    # sweep wedge
    sweep = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sweep)
    for k in range(60):
        a0 = -60 - k
        sd.pieslice([cx - 440, cy - 440, cx + 440, cy + 440], a0 - 1, a0, fill=(40, 255, 120, int(150 * (1 - k / 60))))
    bg = Image.alpha_composite(bg, sweep.filter(ImageFilter.GaussianBlur(4)))
    d = ImageDraw.Draw(bg)
    for r in (140, 280, 420):
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(60, 200, 110, 255), width=12)
    d.line([(cx - 440, cy), (cx + 440, cy)], fill=(40, 140, 80, 255), width=8)
    d.line([(cx, cy - 440), (cx, cy + 440)], fill=(40, 140, 80, 255), width=8)
    # plane silhouette
    pl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    p = ImageDraw.Draw(pl)
    px, py, sc = cx + 150, cy - 170, 1.5
    body = [(0, -90), (14, -70), (14, -10), (100, 30), (100, 48), (14, 30), (10, 80), (40, 100), (40, 112),
            (0, 104), (-40, 112), (-40, 100), (-10, 80), (-14, 30), (-100, 48), (-100, 30), (-14, -10), (-14, -70)]
    ang = math.radians(35)
    pts = []
    for x, y in body:
        xr = x * math.cos(ang) - y * math.sin(ang)
        yr = x * math.sin(ang) + y * math.cos(ang)
        pts.append((px + xr * sc, py + yr * sc))
    p.polygon(pts, fill=(255, 255, 255, 255))
    bg = Image.alpha_composite(bg, glow(pl, 14))
    # blips
    bl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    b = ImageDraw.Draw(bl)
    for bx, by in ((cx - 230, cy + 120), (cx - 90, cy - 300), (cx + 260, cy + 210)):
        b.ellipse([bx - 26, by - 26, bx + 26, by + 26], fill=(120, 255, 160, 255))
    bg = Image.alpha_composite(bg, glow(bl, 12))
    bg.putalpha(rounded_mask(S, 190))
    return bg


icons = {"A": icon_a(), "B": icon_b(), "C": icon_c()}
for k, im in icons.items():
    im.save(f"/tmp/icons/icon_{k}_1024.png")
    sizes = [(16, 16), (20, 20), (24, 24), (32, 32), (40, 40), (48, 48), (64, 64), (128, 128), (256, 256)]
    im.resize((256, 256), Image.LANCZOS).save(f"/tmp/icons/icon_{k}.ico", sizes=sizes)

# preview sheet: each icon at 256 plus desktop-size versions on light and dark backgrounds
W, H = 1500, 560
sheet = Image.new("RGB", (W, H), (245, 245, 247))
dd = ImageDraw.Draw(sheet)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
labels = {"A": "A  Antenna + waterfall", "B": "B  Spectrum peak", "C": "C  Radar + plane"}
for i, (k, im) in enumerate(icons.items()):
    x0 = 40 + i * 490
    dd.text((x0, 20), labels[k], fill=(20, 20, 30), font=font)
    big = im.resize((256, 256), Image.LANCZOS)
    sheet.paste(big, (x0, 80), big)
    # desktop sizes on a dark strip
    dd.rectangle([x0, 360, x0 + 420, 520], fill=(32, 36, 48))
    xx = x0 + 20
    for sz in (64, 48, 32, 16):
        s = im.resize((sz, sz), Image.LANCZOS)
        sheet.paste(s, (xx, 440 - sz // 2), s)
        xx += sz + 30
    dd.text((x0 + 20, 488), "desktop and taskbar sizes", fill=(200, 200, 210), font=small)
sheet.save("/tmp/icons/icon_options.png")
print("ok")
