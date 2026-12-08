"""
make_banner.py - the picture at the top of the README (docs/banner.png).

    python make_banner.py

It shows one real camera frame (what the CNN sees) from each of the 8 tracks,
with the best race5 lap time from logs/race_tests.txt.
Needs the recorded data (logs/data_<track>_clean/), see README section 5.
"""
import os

from PIL import Image, ImageDraw, ImageFont

# track, frame number to show (picked by hand: a frame where the road is visible), best race5 lap
TRACKS = [
    ("circuit_launch", 120, "14.20 s"),
    ("mini_monaco", 200, "18.90 s"),
    ("mountain_track", 150, "16.65 s"),
    ("roboracingleague_1", 150, "16.00 s"),
    ("warren", 100, "12.85 s"),
    ("warehouse", 100, "11.80 s"),
    ("generated_track", 60, "8.25 s"),
    ("waveshare", 40, "4.85 s"),
]
SCALE = 2          # camera images are 160x120, shown at 320x240
COLS, ROWS = 4, 2
GAP = 6
W, H = 160 * SCALE, 120 * SCALE


def font(size):
    for name in ["arialbd.ttf", "DejaVuSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


banner = Image.new("RGB", (COLS * W + (COLS + 1) * GAP, ROWS * H + (ROWS + 1) * GAP), (20, 20, 24))
draw = ImageDraw.Draw(banner)
for i, (track, frame, lap) in enumerate(TRACKS):
    img = Image.open(f"logs/data_{track}_clean/{frame:06d}.jpg").convert("RGB")
    img = img.resize((W, H), Image.LANCZOS)
    x = GAP + (i % COLS) * (W + GAP)
    y = GAP + (i // COLS) * (H + GAP)
    banner.paste(img, (x, y))
    # dark strip at the bottom with the track name and the lap time
    strip = Image.new("RGBA", (W, 30), (0, 0, 0, 170))
    banner.paste(strip, (x, y + H - 30), strip)
    draw.text((x + 8, y + H - 25), track, fill="white", font=font(15))
    draw.text((x + W - 8, y + H - 25), lap, fill=(120, 230, 140), font=font(15), anchor="ra")

os.makedirs("docs", exist_ok=True)
banner.save("docs/banner.png")
print("saved docs/banner.png", banner.size)
