"""A 5x7 bitmap font, drawn as solid quads.

The caption only needs digits, a colon and an "x", so the font is a dict of
strings rather than a texture atlas: one quad per lit pixel, no font files and
no extra samplers. At 5 px tall it stays crisp at any window size.
"""

GLYPH_WIDTH = 5
GLYPH_HEIGHT = 7
GLYPH_SPACING = 1            # columns between glyphs, in font pixels

GLYPHS = {
    "0": ("01110",
          "10001",
          "10011",
          "10101",
          "11001",
          "10001",
          "01110"),
    "1": ("00100",
          "01100",
          "00100",
          "00100",
          "00100",
          "00100",
          "01110"),
    "2": ("01110",
          "10001",
          "00001",
          "00010",
          "00100",
          "01000",
          "11111"),
    "3": ("11111",
          "00010",
          "00100",
          "00010",
          "00001",
          "10001",
          "01110"),
    "4": ("00010",
          "00110",
          "01010",
          "10010",
          "11111",
          "00010",
          "00010"),
    "5": ("11111",
          "10000",
          "11110",
          "00001",
          "00001",
          "10001",
          "01110"),
    "6": ("00110",
          "01000",
          "10000",
          "11110",
          "10001",
          "10001",
          "01110"),
    "7": ("11111",
          "00001",
          "00010",
          "00100",
          "01000",
          "01000",
          "01000"),
    "8": ("01110",
          "10001",
          "10001",
          "01110",
          "10001",
          "10001",
          "01110"),
    "9": ("01110",
          "10001",
          "10001",
          "01111",
          "00001",
          "00010",
          "01100"),
    ":": ("00000",
          "00100",
          "00100",
          "00000",
          "00100",
          "00100",
          "00000"),
    "x": ("00000",
          "00000",
          "10001",
          "01010",
          "00100",
          "01010",
          "10001"),
    " ": ("00000",
          "00000",
          "00000",
          "00000",
          "00000",
          "00000",
          "00000"),
}


def text_width(text, scale):
    if not text:
        return 0
    return (len(text) * (GLYPH_WIDTH + GLYPH_SPACING) - GLYPH_SPACING) * scale


def text_height(scale):
    return GLYPH_HEIGHT * scale


def iter_quads(text, left, bottom, scale):
    """Yield one (x0, y0, x1, y1) rect per lit pixel, in pixels.

    y grows upward, so the caller can place `bottom` directly above a margin.
    """
    advance = (GLYPH_WIDTH + GLYPH_SPACING) * scale

    for index, character in enumerate(text):
        rows = GLYPHS.get(character)
        if rows is None:
            continue

        glyph_left = left + index * advance
        for row_index, row in enumerate(rows):
            row_bottom = bottom + (GLYPH_HEIGHT - 1 - row_index) * scale
            for column, bit in enumerate(row):
                if bit == "1":
                    x0 = glyph_left + column * scale
                    yield x0, row_bottom, x0 + scale, row_bottom + scale
