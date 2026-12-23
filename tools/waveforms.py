"""Refresh the embedded amplitude bars after replacing any public pair."""
import json
import re
from pathlib import Path
from pauses import read_wav

docs = Path(__file__).resolve().parents[1] / "docs"


def peaks(path):
    x, _ = read_wav(path)
    width = len(x) / 160
    peak = max(map(abs, x))
    return [round(96 * (max(map(abs, x[int(i*width):int((i+1)*width)])) / peak)**.55)
            for i in range(160)]


if __name__ == "__main__":
    pairs = [[peaks(docs / "audio" / f"{i}-{name}.wav") for name in ("source", "moved")]
             for i in (1, 2, 3)]
    page = docs / "index.html"
    html, count = re.subn(r"^const peaks=.*;$", "const peaks=" + json.dumps(
        pairs, separators=(",", ":")) + ";", page.read_text(encoding="utf-8"), flags=re.M)
    if count != 1:
        raise ValueError("expected one peaks declaration")
    page.write_text(html, encoding="utf-8")
