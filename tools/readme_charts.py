"""Draws the charts in the README from docs/media/results.json and docs/instinct-results.json.

    python tools/readme_charts.py

Every number was measured. Each chart is written twice, for GitHub's light and dark pages.
"""

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "docs"
MEDIA = HERE / "media"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
THEMES = {
    "light": {
        "ink": "#1f2328",
        "soft": "#59636e",
        "line": "#d8dee4",
        "wall": "#8c959f",
        "blue": "#257de0",
        "orange": "#f47230",
        "aqua": "#00b894",
    },
    "dark": {
        "ink": "#f0f6fc",
        "soft": "#9198a1",
        "line": "#30363d",
        "wall": "#6e7681",
        "blue": "#338ced",
        "orange": "#e76624",
        "aqua": "#00a888",
    },
}


class Chart:
    def __init__(self, w: int, h: int, c: dict, title: str):
        self.w, self.h, self.c, self.title, self.out = w, h, c, title, []

    def add(self, text: str) -> None:
        self.out.append(text)

    def text(self, x, y, words, size=14, ink="soft", at="start", weight=400) -> None:
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{self.c[ink]}" text-anchor="{at}">{words}</text>'
        )

    def line(self, points, colour, width=2.0, dash="") -> None:
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        self.add(
            f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round" '
            f'stroke-linecap="round"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>'
        )

    def key(self, x, y, colour, words, dash="") -> None:
        self.line([(x, y - 5), (x + 22, y - 5)], self.c[colour], 3, dash)
        self.text(x + 30, y, words, ink="ink")

    def save(self, name: str) -> None:
        body = "\n".join(self.out)
        (MEDIA / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" font-family="{FONT}" role="img">'
            f"<title>{self.title}</title>\n{body}\n</svg>\n",
            "utf8",
            newline="\n",
        )


def axes(g: Chart, box, xs, ys, x_name, y_name, xf=str, yf=str):
    """Lines and labels. Returns the functions that turn values into places."""
    left, top, right, bottom = box
    X = lambda v: left + (right - left) * (v - xs[0]) / (xs[-1] - xs[0])
    Y = lambda v: bottom - (bottom - top) * (v - ys[0]) / (ys[-1] - ys[0])
    for v in ys:
        g.line([(left, Y(v)), (right, Y(v))], g.c["line"], 1)
        g.text(left - 10, Y(v) + 5, yf(v), at="end")
    for v in xs:
        g.text(X(v), bottom + 22, xf(v), at="middle")
    g.text((left + right) / 2, bottom + 44, x_name, at="middle")
    g.text(left, top - 16, y_name, ink="ink", weight=600)
    return X, Y


def learning(results: dict, c: dict, theme: str) -> None:
    """How often it arrives, and how long it takes, while it practises."""
    g = Chart(
        880, 400, c, "How often three machines reach the flag, and how fast, against practice"
    )
    who = [
        ("new", "blue", "Dog"),
        ("crawler", "aqua", "Four-legged machine"),
        ("rover", "orange", "Rover"),
    ]
    x = 60
    for (_, colour, name), wide in zip(who, (90, 200, 90), strict=True):
        g.key(x, 24, colour, name)
        x += wide
    M = [0, 5, 10, 15]
    a, b = (60, 80, 410, 330), (510, 80, 860, 330)
    X, Y = axes(
        g, a, M, [0, 5, 10], "Million steps of practice", "Tries that reach the flag, out of 10"
    )
    P, Q = axes(
        g,
        b,
        M,
        [0, 5, 10, 15, 20],
        "Million steps of practice",
        "Average time to get there, in seconds",
    )
    for id, colour, name in who:
        rows = [r for r in results["tests"][id] if r[0] <= 15.1]
        rows = [r for i, r in enumerate(rows) if i + 1 == len(rows) or rows[i + 1][0] - r[0] > 0.5]
        g.line(
            [(X(r[0]), Y(r[1])) for r in rows], c[colour], 7 if id == "new" else 2.5
        )  # two of them overlap
        timed = [(P(r[0]), Q(r[2])) for r in rows if r[2] and r[1] >= 5]
        g.line(timed, c[colour], 2.5)
        for px, py in [(X(r[0]), Y(r[1])) for r in rows] + timed:
            g.add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{c[colour]}"/>')
        dx, dy, at = {"new": (0, -12, "end"), "crawler": (0, 24, "end"), "rover": (12, 4, "start")}[
            id
        ]
        g.text(
            timed[-1][0] + dx, timed[-1][1] + dy, f"{name}, {rows[-1][2]:.1f} s", 13, "ink", at, 600
        )
    g.save(f"learning-{theme}.svg")


def study(c: dict, theme: str) -> None:
    """The study of REPORT.md: a network alone against a network on top of a hand-written trot."""
    entries = json.loads((HERE / "instinct-results.json").read_text("utf8"))["entries"]
    g = Chart(
        880,
        400,
        c,
        "Walking speed against practice for learning alone and for hybrids, five dogs each",
    )
    g.key(60, 24, "blue", "Learning alone")
    g.key(230, 24, "orange", "Hybrid: learning on top of a hand-written trot", "7 5")
    X, Y = axes(
        g, (60, 80, 860, 330), [0, 5, 10, 15, 20], [0, 0.2, 0.4, 0.6], "Million steps of practice",
        "Speed in the walking test, in metres a second", yf=lambda v: f"{v:.1f}",
    )  # fmt: skip
    g.line([(60, Y(0.5)), (860, Y(0.5))], c["soft"], 1.5, "3 4")
    g.text(856, Y(0.5) - 9, "asked speed, 0.5", at="end")
    for method, colour, dash in (("learning", "blue", ""), ("hybrid", "orange", "7 5")):
        curves = [e["curve"] for e in entries.values() if e["method"] == method]
        rows = []
        for tests in zip(*curves, strict=True):
            speeds = [t[2] for t in tests]
            mean = sum(speeds) / len(speeds)
            spread = math.sqrt(sum((s - mean) ** 2 for s in speeds) / (len(speeds) - 1))
            rows.append(
                (tests[0][0] / 1e6, mean, 2.776 * spread / math.sqrt(len(speeds)))
            )  # Student's t, 4 degrees
        low, high = -0.04, 0.66
        band = [(X(x), Y(min(high, m + e))) for x, m, e in rows] + [
            (X(x), Y(max(low, m - e))) for x, m, e in rows[::-1]
        ]
        g.add(
            f'<path d="M{"L".join(f"{x:.1f} {y:.1f}" for x, y in band)}Z" fill="{c[colour]}" opacity=".16"/>'
        )
        g.line([(X(x), Y(m)) for x, m, _ in rows], c[colour], 2.5, dash)
    g.save(f"study-{theme}.svg")


def race(results: dict, c: dict, theme: str) -> None:
    """The course from above, with the paths that were really taken, at true speed."""
    g = Chart(
        880,
        484,
        c,
        "The flag course from above, with the paths three machines really took, at true speed",
    )
    size, left, middle = 118, 130, 222
    X, Y = (lambda x: left + size * x), (lambda y: middle - size * y)
    who = [("dog30", "blue", "Dog"), ("drone", "orange", "Drone"), ("car", "aqua", "Car")]
    loop = 8.0
    for x in range(7):
        g.line([(X(x), 62), (X(x), 440)], c["line"], 1)
        g.text(X(x), 464, f"{x} m", 13, at="middle")
    for kind, x, y, sizes, turn in results["course"]:
        if kind == "pillar":
            g.add(
                f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="{sizes[0] * size:.1f}" fill="{c["wall"]}"/>'
            )
        else:
            w, h = sizes[0] * size, sizes[1] * size
            g.add(
                f'<rect x="{X(x) - w / 2:.1f}" y="{Y(y) - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2" '
                f'fill="{c["wall"]}" transform="rotate({-turn} {X(x):.1f} {Y(y):.1f})"/>'
            )
    fx, fy = X(results["flag"][0]), Y(results["flag"][1])
    g.add(
        f'<circle cx="{fx}" cy="{fy}" r="{0.4 * size}" fill="none" stroke="{c["ink"]}" stroke-width="1.5" stroke-dasharray="4 4"/>'
    )
    g.add(
        f'<path d="M{fx} {fy}v-34l22 8-22 8" fill="{c["ink"]}" stroke="{c["ink"]}" stroke-width="2"/>'
    )
    g.text(X(0), middle - 26, "Start", ink="ink", at="middle")
    x = 60
    for id, colour, name in who:
        path, seconds = results["paths"][id], results["path_seconds"][id]
        points = [(X(p[0]), Y(p[1])) for p in path]
        g.key(x, 26, colour, f"{name}, {seconds:.1f} s")
        x += 150
        g.line(points, c[colour], 2.5)
        moves = ";".join(f"{px:.1f} {py:.1f}" for px, py in points)
        times = ";".join(
            f"{i / (len(points) - 1) * seconds / loop:.4f}" for i in range(len(points))
        )
        g.add(
            f'<circle r="9" fill="{c[colour]}" stroke="{c["ink"]}" stroke-width="2" '
            f'transform="translate({points[-1][0]:.1f} {points[-1][1]:.1f})">'
            f'<animateTransform attributeName="transform" type="translate" dur="{loop}s" repeatCount="indefinite" '
            f'values="{moves};{moves.rsplit(";", 1)[1]}" keyTimes="{times};1"/></circle>'
        )
    g.save(f"race-{theme}.svg")


def box(g: Chart, x, y, w, h, name, *lines, colour="wall") -> None:
    g.add(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{g.c[colour]}" fill-opacity="0.1" '
        f'stroke="{g.c[colour]}" stroke-width="1.5"/>'
    )
    top = y + h / 2 - 9 * len(lines) + 5
    g.text(x + w / 2, top, name, 16, "ink", "middle", 600)
    for i, words in enumerate(lines):
        g.text(x + w / 2, top + 21 + 18 * i, words, 13, "soft", "middle")


def arrow(g: Chart, points, colour="wall", begin=None, both=False) -> None:
    """A line with a head. With `begin`, a dot also travels along it, once every 4 seconds."""
    colour = g.c[colour]
    g.line(points, colour, 2)
    for (ax, ay), (bx, by) in [points[-2:]] + ([points[1::-1]] if both else []):
        dx, dy = (bx > ax) - (bx < ax), (by > ay) - (by < ay)
        a, b = (
            (bx - 9 * dx - 5 * dy, by - 9 * dy - 5 * dx),
            (bx - 9 * dx + 5 * dy, by - 9 * dy + 5 * dx),
        )
        g.add(f'<path d="M{a[0]} {a[1]}L{bx} {by}L{b[0]} {b[1]}Z" fill="{colour}"/>')
    if begin is not None:
        d = "M" + "L".join(f"{x} {y}" for x, y in points)
        end = begin + 0.2
        g.add(
            f'<circle r="6" fill="{colour}" opacity="0"><animateMotion dur="4s" repeatCount="indefinite" path="{d}" '
            f'calcMode="linear" keyPoints="0;0;1;1" keyTimes="0;{begin};{end:.2f};1"/>'
            f'<animate attributeName="opacity" dur="4s" repeatCount="indefinite" calcMode="discrete" '
            f'values="0;1;0" keyTimes="0;{max(begin, 0.001)};{end:.2f}"/></circle>'
        )


def loop(c: dict, theme: str) -> None:
    """What happens in every step, and how the brain gets better."""
    g = Chart(
        880,
        372,
        c,
        "Feel, decide, move, physics, again and again. The points it earns improve the brain",
    )
    steps = [
        ("Feel", "tilt, joints, distances,", "where the flag is"),
        ("Decide", "a small neural network"),
        ("Move", "one order for each motor"),
        ("Physics", "MuJoCo works out", "what happens"),
    ]
    for i, words in enumerate(steps):
        box(g, 20 + 220 * i, 74, 180, 92, *words, colour="blue")
    for i in range(3):
        arrow(g, [(200 + 220 * i, 120), (238 + 220 * i, 120)], "blue", 0.2 * i)
    arrow(g, [(770, 74), (770, 34), (110, 34), (110, 72)], "blue", 0.6)
    g.text(440, 24, "50 times a second", 14, "ink", "middle", 600)
    box(
        g,
        220,
        262,
        220,
        92,
        "Learn",
        "PPO shifts the network",
        "towards what earned more",
        colour="orange",
    )
    arrow(g, [(770, 166), (770, 308), (442, 308)], "orange", 0.6)
    arrow(g, [(330, 262), (330, 168)], "orange", 0.8)
    g.text(606, 298, "points for getting closer", 13, "soft", "middle")
    g.text(606, 328, "points lost for failing", 13, "soft", "middle")
    g.text(344, 220, "a slightly better brain", 13)
    g.save(f"loop-{theme}.svg")


def parts(c: dict, theme: str) -> None:
    """What the app is made of."""
    g = Chart(
        880,
        352,
        c,
        "The parts of the app: page, local server, live robot, training, tests, machines, export",
    )
    box(g, 12, 132, 170, 84, "Page", "React and Three.js", colour="blue")
    box(g, 246, 132, 180, 84, "Local server", "FastAPI, only on this PC", colour="blue")
    box(g, 246, 256, 180, 84, "Export", "a Python project, or", "a pack for a robot", colour="aqua")
    box(g, 490, 12, 180, 84, "One robot, live", "MuJoCo on the processor", colour="blue")
    box(
        g,
        490,
        132,
        180,
        84,
        "Training",
        "mjlab and RSL-RL on",
        "the graphics card",
        colour="orange",
    )
    box(g, 490, 256, 180, 84, "Tests", "fixed starts,", "torture test", colour="orange")
    box(g, 710, 12, 158, 84, "Machines", "built in, or a URDF", "or MuJoCo file", colour="aqua")
    arrow(g, [(184, 174), (244, 174)], both=True)
    arrow(g, [(426, 160), (488, 160)])
    arrow(g, [(456, 160), (456, 54), (488, 54)])
    arrow(g, [(710, 54), (672, 54)])
    arrow(g, [(789, 96), (789, 174), (672, 174)])
    arrow(g, [(580, 216), (580, 254)])
    g.text(592, 240, "saved brains", 13)
    arrow(g, [(490, 298), (456, 298), (456, 194), (428, 194)])
    arrow(g, [(336, 216), (336, 254)])
    g.save(f"parts-{theme}.svg")


if __name__ == "__main__":
    results = json.loads((MEDIA / "results.json").read_text("utf8"))
    for theme, colours in THEMES.items():
        learning(results, colours, theme)
        study(colours, theme)
        race(results, colours, theme)
        loop(colours, theme)
        parts(colours, theme)
