"""Draw two independent Android SKIN traces. Keep each run's actual time axis."""
import csv
from html import escape
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def plot(ru=False):
    def lang(en, rus):
        return rus if ru else en

    def number(n):
        v = f"{n:.1f}"
        return v.replace(".", ",") if ru else v

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 476" width="1100" height="476" role="img">',
           '<title>' + lang('Samsung SKIN sensor during two separate Volna tests',
                             'Датчик корпуса Samsung в двух отдельных тестах Volna') + '</title>',
           '<rect width="1100" height="476" rx="22" fill="#081426"/>',
           '<g font-family="Arial, sans-serif" fill="#f7faff">']
    mint, amber, pale = "#72f6cc", "#ffbb78", "#afc2d8"

    def text(x, y, s, size=15, color=pale, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')

    def dot(x, y, color, r):
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>')

    text(38, 38, "VOLNA LAB    /    SAMSUNG SM-G986B    /    EXYNOS 990", 15, mint, 700)
    text(38, 82, lang("Phone surface temperature", "Температура корпуса телефона"), 32, "#ffffff", 700)
    text(1060, 79, "ANDROID SKIN    /    °C", 16, pale, 700, "end")
    for i, (tag, color, span) in enumerate([("agent", mint, 180), ("paired", amber, 330)]):
        with (HERE / (tag + "-sensors.csv")).open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        x0 = 75 + 535*i
        w = 435

        def point(row):
            return x0 + float(row["seconds"])*w/span, 354-(float(row["skinC"])-36)*31

        if i == 0:
            title = lang("4 short commands", "4 короткие команды")
            subtitle = lang("30 s idle after each response", "После каждого ответа 30 с отдыха")
        else:
            title = lang("4 batches tested twice, then prose", "4 пакета команд по два раза и текст")
            subtitle = lang("Cooling between pairs. Stopped during prose.", "Паузы между парами. Остановка на тексте.")
        text(x0, 126, title, 21, color, 700)
        text(x0, 151, subtitle)
        for degree in (36, 38, 40, 42):
            y = 354-(degree-36)*31
            text(x0-13, y+5, str(degree), 14, pale, 400, "end")
            out.append(f'<path d="M{x0} {y}h{w}" stroke="#2b4057"/>')
        for tick in range(0, span+1, 30 if not i else 60):
            text(x0+w*tick/span, 382, str(tick), 14, pale, 400, "middle")
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in map(point, rows))
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" points="{pts}"/>')
        for row in rows:
            if i or " · RU" in row["stage"] or " · EN" in row["stage"]:
                dot(*point(row),color, 2.7 if i else 4.8)
        last = rows[-1]
        x, y = point(last)
        dot(x, y, color, 5)
        text(x+4, y-(16 if i else 34), number(float(last["skinC"]))+" °C", 17, color, 700, "end")
    text(550, 414, lang("Elapsed seconds in each recording", "Секунды от начала каждого замера"), 16, "#edf5fc", 700, "middle")
    text(550, 451, lang("Separate runs on USB power. Initial temperature and sampling intervals differ.",
                        "Два запуска с питанием по USB. Стартовая температура и частота опроса различались."), 16, pale, 400, "middle")
    return "\n".join(out+["</g></svg>",""])


if __name__ == "__main__":
    print(plot("--ru" in sys.argv), end="")
