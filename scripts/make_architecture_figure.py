from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


def box(draw, xy, text, fill, outline=(40, 40, 40)):
    x0, y0, x1, y1 = xy
    draw.rounded_rectangle(xy, radius=10, fill=fill, outline=outline, width=2)
    lines = text.split("\n")
    line_h = 18
    total_h = line_h * len(lines)
    y = y0 + (y1 - y0 - total_h) / 2
    for line in lines:
        w = draw.textlength(line)
        draw.text((x0 + (x1 - x0 - w) / 2, y), line, fill=(20, 20, 20))
        y += line_h


def arrow(draw, start, end, color=(45, 45, 45)):
    draw.line([start, end], fill=color, width=3)
    x0, y0 = start
    x1, y1 = end
    if x1 >= x0:
        head = [(x1, y1), (x1 - 12, y1 - 7), (x1 - 12, y1 + 7)]
    else:
        head = [(x1, y1), (x1 + 12, y1 - 7), (x1 + 12, y1 + 7)]
    draw.polygon(head, fill=color)


def main():
    img = Image.new("RGB", (1500, 760), "white")
    draw = ImageDraw.Draw(img)

    draw.text((45, 30), "ToolChain-CRC calibrates the full agent trajectory", fill=(10, 10, 10))
    draw.text(
        (45, 58),
        "The calibrated object is not only the final answer; it is the sequence of retrieval, tool calls, observations, and synthesis.",
        fill=(70, 70, 70),
    )

    y = 145
    boxes = [
        ((45, y, 225, y + 90), "User\nrequest", (219, 236, 255)),
        ((285, y, 465, y + 90), "Retrieve\nevidence", (221, 244, 232)),
        ((525, y, 705, y + 90), "Call tools\nor APIs", (255, 239, 213)),
        ((765, y, 945, y + 90), "Intermediate\nobservations", (245, 230, 255)),
        ((1005, y, 1185, y + 90), "Final\nanswer", (238, 238, 238)),
        ((1245, y, 1455, y + 90), "Accept,\nabstain, or\nescalate", (255, 224, 224)),
    ]
    for xy, text, fill in boxes:
        box(draw, xy, text, fill)

    for i in range(len(boxes) - 1):
        x0 = boxes[i][0][2]
        x1 = boxes[i + 1][0][0]
        yy = y + 45
        arrow(draw, (x0 + 8, yy), (x1 - 8, yy))

    risk_y = 350
    risk_boxes = [
        ((285, risk_y, 465, risk_y + 85), "retrieval\nrisk", (221, 244, 232)),
        ((525, risk_y, 705, risk_y + 85), "tool-use\nrisk", (255, 239, 213)),
        ((765, risk_y, 945, risk_y + 85), "evidence\nrisk", (245, 230, 255)),
        ((1005, risk_y, 1185, risk_y + 85), "synthesis\nrisk", (238, 238, 238)),
    ]
    for xy, text, fill in risk_boxes:
        box(draw, xy, text, fill)

    for xy, _, _ in risk_boxes:
        arrow(draw, ((xy[0] + xy[2]) / 2, y + 100), ((xy[0] + xy[2]) / 2, risk_y - 8), color=(100, 100, 100))

    box(draw, (510, 535, 990, 645), "Trajectory risk\nR = 1 - product_j(1 - R_j)\nplus weighted drift and n_eff diagnostics", (232, 242, 255))
    for xy, _, _ in risk_boxes:
        arrow(draw, ((xy[0] + xy[2]) / 2, risk_y + 95), (750, 527), color=(80, 90, 120))

    box(draw, (1065, 535, 1415, 645), "Anytime alarm\ncontinue only while risk evidence\nstays below the escalation boundary", (255, 245, 220))
    arrow(draw, (998, 590), (1055, 590), color=(80, 90, 120))
    arrow(draw, (1245, 535), (1345, y + 100), color=(145, 70, 70))

    draw.text((55, 700), "Figure: trajectory-level calibration converts each agent run into a single statistical unit while preserving step-level diagnostics.", fill=(60, 60, 60))
    img.save(FIG_DIR / "figure2_toolchain_crc_architecture.png")
    print(FIG_DIR / "figure2_toolchain_crc_architecture.png")


if __name__ == "__main__":
    main()
