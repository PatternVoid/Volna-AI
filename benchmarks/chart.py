"""Rebuild the English / Russian bar chart from the published Mac results."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent


def render(data):
    baseline, _, flow = data["runs"]
    assert (data["suite"], baseline["mode"], flow["mode"]) == ("standard", "greedy", "flow")
    assert data["hardware"]["chip"] == "Apple M4 Max" and data["model"] == "LFM3-1.7B-QAD-Q4_0"
    assert flow["responses"] == baseline["responses"] == flow["matches"]
    ratio = flow["tps"] / baseline["tps"]
    out = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="316" viewBox="0 0 1120 316">
<title>Original versus Flow on M4 Max • LFM3-1.7B • decode throughput</title>
<defs>
  <linearGradient id="flow"><stop stop-color="#5264ff"/><stop offset=".52" stop-color="#20bbff"/><stop offset="1" stop-color="#48f1d8"/></linearGradient>
  <linearGradient id="bg" x2="1" y2=".3"><stop stop-color="#060f21"/><stop offset="1" stop-color="#11163e"/></linearGradient>
</defs>
<rect width="1120" height="316" fill="url(#bg)" rx="22"/>
<g font-family="Arial,Helvetica,sans-serif" fill="#f7fbff">
<text x="36" y="47" font-size="18" fill="#90b1df" letter-spacing="2" font-weight="bold">M4 MAX   /   LFM3-1.7B</text>
<text x="36" y="152" fill="#53efdb" font-size="84" font-weight="bold" letter-spacing="-4">'''+f'{ratio:.2f}×</text>',
        '<text x="40" y="192" font-size="24" font-weight="bold">Decode speed</text>',
        f'<text x="40" y="237" font-size="20" fill="#bed3ef">{flow["matches"]} / {flow["responses"]} exact replies</text>',
        f'<text x="40" y="270" font-size="20" fill="#bed3ef">{flow["wall_ms"]:.0f} ms per reply</text>',
        '<path d="M324 35V281" stroke="#324669"/>',
        '<rect x="370" y="33" width="15" height="15" rx="4" fill="#8095bb"/>',
        '<text x="397" y="48" font-size="20">Original</text>',
        '<rect x="507" y="33" width="15" height="15" rx="4" fill="#43eedb"/>',
        '<text x="534" y="48" font-size="20">Flow</text>',
        '<text x="1070" y="48" fill="#abc4ed" font-size="19" text-anchor="end">Tokens per second</text>']
    for i, (name, field) in enumerate([("English", "en_tps"), ("Russian", "ru_tps"), ("Overall", "tps")]):
        y = 87 + 78*i
        out.append(f'<text x="370" y="{y+21}" font-size="21" font-weight="bold">{name}</text>')
        for j, (mode, paint) in enumerate([(baseline, "#8095bb"), (flow, "url(#flow)")]):
            v = mode[field]
            width = 494*v/370
            assert 0 <= width <= 494
            line = y + j*26
            out.append(f'<rect x="473" y="{line-9}" width="{width:.1f}" height="17" rx="6" fill="{paint}"/>')
            color = "#52f4df" if j else "#bccce4"
            out.append(f'<text x="1070" y="{line+7}" font-weight="bold" text-anchor="end" fill="{color}" font-size="21">{v:.1f}</text>')
    return "\n".join(out + ["</g></svg>", ""])


if __name__ == "__main__":
    data = json.loads((HERE/"m4-max/text-original/share.json").read_text())
    (HERE.parent/"assets/decode.svg").write_text(render(data))
