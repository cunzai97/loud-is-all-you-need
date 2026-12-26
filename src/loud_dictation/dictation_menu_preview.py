"""One-line private menu previews; never alters clipboard contents."""

import unicodedata as ud


def preview(text, budget=60):
    # Replace line breaks and UI/bidi/control escapes with neutral whitespace.
    text = " ".join(
        "".join(
            " " if c.isspace() or ud.category(c).startswith("C") else c for c in text
        ).split()
    )
    if not text:
        return "空白"

    def width(c):
        if ud.category(c).startswith("M"):
            return 0
        # Reserve enough room on East Asian displays, including ambiguous widths.
        return 2 if ud.east_asian_width(c) in ("W", "F", "A") else 1

    def w(s):
        return sum(map(width, s))

    if w(text) <= budget:
        return text
    # Keep combining marks attached to the same base when taking either end.
    units = []
    for c in text:
        if units and not width(c):
            units[-1] += c
        else:
            units.append(c)
    ellipsis = "…"
    avail = max(0, budget - w(ellipsis))

    def take(items, cap):
        chosen = []
        used = 0
        for item in items:
            size = w(item)
            if used + size > cap:
                break
            chosen.append(item)
            used += size
        return chosen

    front = take(units, (avail + 1) // 2)
    back = take(reversed(units), avail // 2)
    return "".join(front).rstrip() + ellipsis + "".join(reversed(back)).lstrip()
