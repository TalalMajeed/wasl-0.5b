"""Render real terminal output as a macOS-style terminal window image, matching
the OS report's terminal figures. Usage: term.py out.png "window title" file.txt
Lines starting with "$ " are drawn as commands (green)."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

out, title, src = sys.argv[1], sys.argv[2], sys.argv[3]
lines = Path(src).read_text().rstrip("\n").split("\n")
S = 2  # scale
font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 15 * S)
tfont = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 14 * S)
cw = font.getbbox("M")[2]
lh = int(22 * S)
cols = max(70, max(len(l) for l in lines))
W = int(cols * cw + 56 * S)
bar = 36 * S
H = bar + len(lines) * lh + 34 * S
img = Image.new("RGB", (W + 8 * S, H + 8 * S), "white")
d = ImageDraw.Draw(img)
x0, y0 = 4 * S, 4 * S
d.rounded_rectangle([x0, y0, x0 + W, y0 + H], 12 * S, fill=(30, 30, 30), outline=(170, 170, 170), width=S)
d.rounded_rectangle([x0, y0, x0 + W, y0 + bar], 12 * S, fill=(226, 226, 226))
d.rectangle([x0, y0 + bar - 12 * S, x0 + W, y0 + bar], fill=(226, 226, 226))
for i, c in enumerate([(255, 95, 87), (254, 188, 46), (40, 200, 64)]):
    cx = x0 + (20 + i * 22) * S
    d.ellipse([cx - 7 * S, y0 + bar / 2 - 7 * S, cx + 7 * S, y0 + bar / 2 + 7 * S], fill=c)
tw = d.textlength(title, font=tfont)
d.text((x0 + W / 2 - tw / 2, y0 + bar / 2 - 9 * S), title, font=tfont, fill=(60, 60, 60))
y = y0 + bar + 16 * S
for l in lines:
    col = (106, 210, 120) if l.startswith("$ ") else (235, 235, 235)
    if l.lower().startswith(("error", "warning")):
        col = (240, 150, 110)
    d.text((x0 + 28 * S, y), l, font=font, fill=col)
    y += lh
img.save(out)
print(out, img.size)
