from math import exp, sin
from pathlib import Path


def point(i, j):
    x, y = (i - 36) / 16, (j - 23) / 14
    z = (
        118 * exp(-1.7 * ((x + 0.55) ** 2 + (y + 0.13) ** 2))
        + 74 * exp(-2.5 * ((x - 0.92) ** 2 + (y - 0.15) ** 2))
        + 10 * sin(x * 3 + y * 2)
    )
    return (95 + 5.45 * i + 1.85 * j, 148 + 2.35 * j - 0.5 * i - z)


def xy(p):
    return "%.1f,%.1f" % p


svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="55 0 545 275"><defs><pattern id="dot" width="14" height="14" patternUnits="userSpaceOnUse"><circle cx="7" cy="7" r=".8" fill="#c2c9d8"/></pattern></defs><rect x="70" y="10" width="515" height="250" fill="url(#dot)"/>'
]
for j in range(46):
    a = [point(i, j) for i in range(73)]
    b = [point(i, j + 1) for i in range(73)]
    svg.append(
        '<path stroke="#244bde" stroke-width=".79" fill="#faf9f5" d="M'
        + " ".join(map(xy, a + b[::-1]))
        + "Z"
        + "".join("M" + xy(x) + "L" + xy(y) for x, y in zip(a, b))
        + '"/>'
    )
for i, j in [(27, 21), (51, 25), (39, 35)]:
    x, y = point(i, j)
    svg.append(
        f'<path stroke="#eb552e" stroke-dasharray="3 3" d="M{x} {y}v-32"/><circle cx="{x}" cy="{y}" r="5" fill="#ed542c" stroke="#faf9f5" stroke-width="1.6"/>'
    )
Path("site/terrain.svg").write_text("".join(svg) + "</svg>")
