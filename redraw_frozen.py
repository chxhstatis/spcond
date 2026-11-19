"""Render an SVG from the frozen tutorial window table embedded in the result JSON, without spcond, raw inputs or RNG."""
import argparse
from html import escape
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('table', type=Path)
args = parser.parse_args()
d = json.loads(args.table.read_text(encoding='utf-8'))
wins = d['multi']['windows']
width, h = 720, 130 + len(wins) * 34
acat = d['multi']['acat']
print(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{h}" viewBox="0 0 {width} {h}">')
print('<title>Window-local neighbourhood ratio for a fixed public cluster pair</title>')
print(f'<rect width="{width}" height="{h}" fill="white"/><g font-family="sans-serif" fill="#222">')
print(f'<text x="18" y="30" font-size="20">{escape(d["accession"])}: cluster {d["pair"][0]} → {d["pair"][1]}</text>')
print(f'<text x="18" y="52" font-size="14">Central {d["multi"]["n"]:,} cells; dots are observed ratios, not conditional effect estimates.</text>')
print('<text x="18" y="80">Window</text><text x="154" y="80">0</text><text x="500" y="80">Ratio</text><text x="605" y="80">N3c p</text>')
scale = 315 / max(1.0, *(x['ratio'] for x in wins if x['ratio'] is not None))
x0 = 160
print(f'<line x1="{x0+scale:.2f}" x2="{x0+scale:.2f}" y1="84" y2="{h-33}" stroke="#aaa" stroke-dasharray="4"/>')
for i, w in enumerate(wins, 1):
    y = 73 + i * 34
    ratio = w['ratio']
    if ratio is not None:
        print(f'<line x1="{x0}" x2="{x0+scale*ratio:.2f}" y1="{y-5}" y2="{y-5}" stroke="#aac4c9"/><circle cx="{x0+scale*ratio:.2f}" cy="{y-5}" r="5" fill="#126979"/>')
    text = 'NA' if ratio is None else f'{ratio:.4f}'
    p = 'NA' if w['p'] is None else f'{w["p"]:.3f}'
    print(f'<text x="18" y="{y}">{i} (n={w["n"]:,})</text><text x="500" y="{y}">{text}</text><text x="605" y="{y}">{p}</text>')
print(f'<text x="18" y="{h-10}" font-size="13">Dashed line: ratio = 1. ACAT p = {acat:.6f}. One section; windows are not patients.</text></g></svg>')
