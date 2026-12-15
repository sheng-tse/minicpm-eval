"""Draw the signs used in the seeing test: the same room with different text on a board.

    uv run scripts/make_signs.py
"""

import tomllib

from PIL import Image, ImageDraw, ImageFont

from minicpm_eval.config import ROOT

FONT = "/System/Library/Fonts/Helvetica.ttc"
SIZES = {"large": 0.11, "medium": 0.055, "small": 0.028}  # letter height as a share of the picture


def main() -> None:
    signs = tomllib.loads((ROOT / "data" / "signs.toml").read_text())["sign"]
    room = Image.open(ROOT / "data" / "images" / "plain_room.jpg").convert("RGB")
    folder = ROOT / "data" / "images" / "signs"
    folder.mkdir(parents=True, exist_ok=True)
    for name, sign in signs.items():
        for version in ("a", "b"):
            for size, share in SIZES.items():
                draw_sign(room.copy(), sign[version], share).save(folder / f"{name}_{version}_{size}.jpg", quality=92)
    print(f"{len(list(folder.glob('*.jpg')))} signs in {folder.relative_to(ROOT)}")


def draw_sign(picture: Image.Image, text: str, share: float) -> Image.Image:
    draw = ImageDraw.Draw(picture)
    width, height = picture.size
    font = ImageFont.truetype(FONT, round(share * height), index=1)
    left, top, right, bottom = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=share * height * 0.4)
    x, y, margin = width / 2, height * 0.4, share * height * 0.7
    half_width, half_height = (right - left) / 2, (bottom - top) / 2
    draw.rounded_rectangle(
        (x - half_width - margin, y - half_height - margin, x + half_width + margin, y + half_height + margin),
        radius=margin / 3, fill=(22, 60, 110),
    )
    draw.multiline_text((x, y), text, font=font, fill="white", anchor="mm", align="center", spacing=share * height * 0.4)
    return picture


if __name__ == "__main__":
    main()
