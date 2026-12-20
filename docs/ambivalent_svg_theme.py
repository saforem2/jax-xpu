# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Ambivalent light/dark colors for the jax-xpu doc SVGs.

Adapted from torchtitan/experiments/ezpz/utils/eval_svg_theme.py (same house style:
ambivalent mplstyle + Iosevka25, dark-mode remapping via @media prefers-color-scheme).
"""

import re
from html import escape
from pathlib import Path

# Give node counts distinct lightness within each model family. The same
# line and marker encodings apply in both themes.
EVAL_COLORS = {
    "#64b5f6": ("#0074df", "#8bcaff"),
    "#0d47a1": ("#173267", "#6991fa"),
    "#81c784": ("#00842d", "#a2e675"),
    "#1b5e20": ("#154425", "#39ab79"),
    "#008f7c": ("#006c70", "#6fdfd5"),
    "#78909c": ("#666666", "#999999"),
    "#8e24aa": ("#615284", "#b1a4e3"),
    "#ec407a": ("#8946be", "#dba4f7"),
    "#6f17ff": ("#6f17ff", "#b388ff"),
    "#fe3399": ("#fe3399", "#ff69b5"),
    "#ff5723": ("#ff5723", "#ffab63"),
    "#808080": ("#777777", "#999999"),
}

TRAINING_COLORS = {
    **{light: (light, dark) for light, dark in EVAL_COLORS.values()},
    "#78909c": ("#666666", "#999999"),
    "#43a047": ("#23736c", "#6fdfd5"),
    "#595959": ("#595959", "#cccccc"),
    "#737373": ("#737373", "#999999"),
}

# Kitty ANSI 4, 1, and 2, respectively. Dark OKLCH colors are in sRGB.
PILOT_COLORS = {
    "#4c78a8": ("#0068fe", "#00b3e3"),
    "#f58518": ("#ff1744", "#fc1a70"),
    "#54a24b": ("#00b300", "#43bf58"),
    "#202124": ("#000000", "#ffffff"),
    "#838383": ("#000000", "#ffffff"),
    "#666666": ("#666666", "#999999"),
    "#b7bec8": ("#b7bec8", "#555555"),
    "#ffffff": ("#ffffff", "#1c1c1c"),
}


def theme_svg(
    path: Path, colors: dict[str, tuple[str, str]], title: str, description: str
) -> None:
    """Add a transparent canvas, accessible metadata, and dark-mode SVG styles.

    The canvas rect is left in the markup with fill="none" so the page
    background shows through in both light and dark mode; the media query no
    longer paints a backdrop.
    """
    colors = {"#838383": ("#4d5069", "#cccccc"), **colors}
    svg = path.read_text()
    svg = re.sub(
        r"#[0-9a-fA-F]{6}\b",
        lambda match: colors.get(match[0].lower(), (match[0],))[0],
        svg,
    )
    rules = []
    for light, dark in dict(colors.values()).items():
        for attr in ("stroke", "fill"):
            rules.append(
                f' [{attr}="{light}"], [style*="{attr}: {light}"] '
                f"{{ {attr}: {dark} !important; }}"
            )
    background = '<rect id="eval-canvas" width="100%" height="100%" fill="none"/>'
    style = "\n".join(rules)
    metadata = (
        f'<title id="eval-title">{escape(title)}</title>\n'
        f'<desc id="eval-description">{escape(description)}</desc>\n'
        '<style type="text/css">\n'
        '@media (prefers-color-scheme: dark) {\n'
        f"{style}\n"
        "}\n</style>"
    )
    svg = re.sub(
        r"(<svg\b[^>]*)(>)",
        lambda m: (
            f'{m[1]} role="img" aria-labelledby="eval-title eval-description">'
            f"\n{metadata}\n{background}"
        ),
        svg,
        count=1,
    )
    path.write_text(svg)
