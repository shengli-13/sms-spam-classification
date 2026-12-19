"""Create a short silent demo video from real inference outputs and metrics."""
from __future__ import annotations

from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "demo" / "demo.mp4"
WIDTH, HEIGHT = 1920, 1080
FPS = 30
NAVY = (31, 78, 121)
INK = (34, 34, 34)
GRAY = (89, 89, 89)
RED = (192, 57, 43)
GREEN = (46, 125, 50)
ORANGE = (224, 123, 57)
BACKGROUND = (247, 249, 252)
CARD = (255, 255, 255)
FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"


def font(size: int, bold: bool = False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


def center_text(draw, y: int, text: str, text_font, fill=INK):
    draw.text((WIDTH // 2, y), text, font=text_font, fill=fill, anchor="mm")


def wrap_text(draw, text: str, text_font, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=text_font) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def card(draw, box, radius=34, fill=CARD, outline=(221, 228, 238), width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def base_slide(eyebrow: str | None = None):
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, WIDTH, 20], fill=NAVY)
    draw.rectangle([0, HEIGHT - 12, WIDTH, HEIGHT], fill=NAVY)
    if eyebrow:
        draw.text((90, 56), eyebrow, font=font(32, True), fill=NAVY)
    return image, draw


def title_slide():
    image, draw = base_slide()
    center_text(draw, 240, "《深度学习实践》课程大作业", font(40), GRAY)
    center_text(draw, 430, "垃圾短信识别", font(130, True), INK)
    center_text(draw, 590, "字符 n-gram  ×  预训练 Transformer", font(56), NAVY)
    center_text(draw, 700, "UCI SMS Spam Collection v.1  ·  模型演示", font(38), GRAY)
    card(draw, (560, 780, 1360, 900), radius=28, fill=(235, 242, 249), outline=(200, 216, 232))
    center_text(draw, 840, "TextCNN  /  BiGRU-Attention  /  DistilBERT  /  Fusion", font(34, True), NAVY)
    return image


def prediction_slide(eyebrow: str, message: str, label: str, probability: str,
                     svc: str, distilbert: str, label_color):
    image, draw = base_slide(eyebrow)
    draw.text((100, 155), "输入短信", font=font(34, True), fill=GRAY)
    card(draw, (100, 205, 1820, 455), radius=32)
    lines = wrap_text(draw, message, font(50), 1600)
    y = 270 if len(lines) <= 2 else 240
    for line in lines:
        draw.text((150, y), line, font=font(50), fill=INK)
        y += 70
    draw.text((100, 525), "模型判断", font=font(34, True), fill=GRAY)
    center_text(draw, 670, label, font(118, True), label_color)
    center_text(draw, 805, f"p(spam) = {probability}", font(66, True), INK)
    draw.line([(520, 885), (1400, 885)], fill=(220, 227, 236), width=2)
    center_text(draw, 800, "", font(30))
    draw.text((120, 930), f"字符 LinearSVC：{svc}", font=font(38), fill=NAVY)
    draw.text((1030, 930), f"DistilBERT：{distilbert}", font=font(38), fill=ORANGE)
    center_text(draw, 1010, "融合权重 0.65 / 0.35   判定阈值 0.480", font(34), GRAY)
    return image


def metrics_slide():
    image, draw = base_slide("最终融合模型")
    center_text(draw, 240, "0.65 × 字符 TF-IDF LinearSVC  +  0.35 × DistilBERT", font(52, True), INK)
    center_text(draw, 335, "测试集（774 条）", font(38), GRAY)
    cards = [
        ("0.9895", "F1", RED),
        ("99.74%", "Accuracy", NAVY),
        ("100%", "Precision", GREEN),
        ("97.92%", "Recall", ORANGE),
    ]
    x0 = 120
    for idx, (value, name, color) in enumerate(cards):
        x = x0 + idx * 430
        card(draw, (x, 430, x + 380, 720), radius=30, fill=CARD, outline=(220, 228, 238))
        draw.rectangle([x + 36, 470, x + 250, 480], fill=color)
        draw.text((x + 190, 570), value, font=font(66, True), fill=color, anchor="mm")
        draw.text((x + 190, 660), name, font=font(36), fill=GRAY, anchor="mm")
    center_text(draw, 820, "验证集 F1 0.9735    |    测试集 2 条漏报，0 条误报", font(40), GRAY)
    center_text(draw, 925, "所有超参数、阈值与融合权重均在验证集上选择", font(36), GRAY)
    return image


def end_slide():
    image, draw = base_slide()
    center_text(draw, 260, "代码 · 数据 · 实验报告", font(74, True), INK)
    card(draw, (260, 380, 1660, 560), radius=30, fill=(235, 242, 249), outline=(200, 216, 232))
    center_text(draw, 470, "github.com/shengli-13/sms-spam-classification", font(46, True), NAVY)
    center_text(draw, 650, "GitHub Release：v1.0-model", font(40), GRAY)
    center_text(draw, 760, "5,157 条去重短信  ·  70 / 15 / 15 分层划分", font(38), GRAY)
    center_text(draw, 870, "全部模型在本机训练，未使用在线推理 API", font(38), GRAY)
    return image


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    slides = [
        title_slide(),
        prediction_slide(
            "真实推理示例  1 / 2",
            "FREE entry! Call 09061701461 now to claim your £1000 prize.",
            "垃圾短信",
            "0.9982",
            "1.0000",
            "0.9950",
            RED,
        ),
        prediction_slide(
            "真实推理示例  2 / 2",
            "Can you pick me up at 6? I'll be outside the station.",
            "正常短信",
            "0.0053",
            "0.0053",
            "0.0053",
            GREEN,
        ),
        metrics_slide(),
        end_slide(),
    ]
    poster = ROOT / "artifacts" / "figures" / "fig10_demo_poster.png"
    poster.parent.mkdir(parents=True, exist_ok=True)
    slides[3].save(poster)
    durations = [4.0, 4.5, 4.5, 5.0, 4.0]
    transition = 0.35
    generator = imageio_ffmpeg.write_frames(
        str(OUTPUT),
        size=(WIDTH, HEIGHT),
        fps=FPS,
        codec="libx264",
        quality=8,
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
    )
    generator.send(None)
    previous = slides[0]
    for index, (slide, duration) in enumerate(zip(slides, durations)):
        if index == 0:
            hold_frames = int(duration * FPS)
            for _ in range(hold_frames):
                generator.send(previous.tobytes())
        else:
            transition_frames = int(transition * FPS)
            for frame_index in range(transition_frames):
                alpha = (frame_index + 1) / (transition_frames + 1)
                blend = Image.blend(previous, slide, alpha)
                generator.send(blend.tobytes())
            hold_frames = int((duration - transition) * FPS)
            for _ in range(hold_frames):
                generator.send(slide.tobytes())
        previous = slide
    generator.close()
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
