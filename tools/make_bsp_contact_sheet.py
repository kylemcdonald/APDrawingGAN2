from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", default=8, type=int)
    parser.add_argument("--thumb", default=220, type=int)
    args = parser.parse_args()

    stems = sorted(p.name[: -len("_real_A.png")] for p in args.images_dir.glob("*_real_A.png"))
    if not stems:
        raise SystemExit(f"No *_real_A.png files found in {args.images_dir}")
    count = min(args.count, len(stems))
    chosen = [stems[round(i * (len(stems) - 1) / (count - 1))] for i in range(count)] if count > 1 else stems

    pad = 18
    label_h = 34
    name_h = 28
    cols = [("Input", "real_A"), ("Model output", "fake_B"), ("Target", "real_B")]
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 12)
    header_font = ImageFont.truetype(font_path, 15)

    width = pad + len(cols) * args.thumb + (len(cols) - 1) * pad + pad
    height = pad + label_h + count * (args.thumb + name_h + pad)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    for col, (title, _) in enumerate(cols):
        x = pad + col * (args.thumb + pad)
        bbox = draw.textbbox((0, 0), title, font=header_font)
        draw.text((x + (args.thumb - (bbox[2] - bbox[0])) // 2, pad), title, fill=(20, 20, 20), font=header_font)

    for row, stem in enumerate(chosen):
        y = pad + label_h + row * (args.thumb + name_h + pad)
        label = stem.split("__")[1] if "__" in stem else stem[:28]
        for col, (_, suffix) in enumerate(cols):
            x = pad + col * (args.thumb + pad)
            img = Image.open(args.images_dir / f"{stem}_{suffix}.png").convert("RGB")
            img.thumbnail((args.thumb, args.thumb), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (args.thumb, args.thumb), "white")
            tile.paste(img, ((args.thumb - img.width) // 2, (args.thumb - img.height) // 2))
            sheet.paste(tile, (x, y))
            draw.rectangle((x, y, x + args.thumb - 1, y + args.thumb - 1), outline=(215, 215, 215))
        draw.text((pad, y + args.thumb + 7), label[:54], fill=(70, 70, 70), font=font)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
