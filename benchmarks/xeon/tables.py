"""Format the public CPU tables from their own paired measurements."""
from . import overview as x

RUSSIAN = dict(prose="Текст", python="Python", math="Математика", json="JSON",
               table="Таблицы", calls="Вызовы функций")


def lab(data):
    rows = ["| Task | Stock | Stock + Volna | Ratio | Heretic | Heretic + Volna | Ratio | Pairs per weight set |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, name in x.LAB.items():
        cells = [name]
        for variant in x.WEIGHTS:
            group = data[variant][key]
            cells += [f'{group[s]["decode_tps"]:.2f}' for s in x.SIDES] + [f'{group["speedup"]:.2f}×']
        cells.append(str(group["pairs"]))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def writing(groups, lang):
    ru = lang == "ru"
    rows = [("| Задача | Original, ток/с | Volna, ток/с | Ускорение | До остановки, мс | Совпало | Прошли проверку |"
             if ru else "| Task | Original tok/s | Volna tok/s | Ratio | Time to stop (ms) | Exact | Passed |"),
            "|:---|---:|---:|---:|---:|---:|---:|"]
    for key, label in (RUSSIAN if ru else x.TASKS).items():
        g = groups[key]
        a, b = g["original"], g["volna"]
        ratio = f'{g["speedup"]:.2f}×' if g["speedup"] else "—"
        valid = "—" if b["valid"] is None else f'{b["valid"]}/{g["pairs"]}'
        line = (f'| {label} | {a["decode_tps"]:.1f} | {b["decode_tps"]:.1f} | {ratio} | '
                f'{a["wall_ms"]:.0f} → {b["wall_ms"]:.0f} | {g["matches"]}/{g["pairs"]} | {valid} |')
        rows.append(line.replace(".", ",") if ru else line)
    return "\n".join(rows)


def verify(root):
    cpu = root/"benchmarks"/"xeon"
    data = x.lab_reports()
    for page in (cpu/"README.md", cpu.parent/"README.md"):
        if lab(data) not in page.read_text(encoding="utf-8"):
            raise ValueError(f"CPU lab table mismatch in {page}")
    matched = 0
    for variant in x.WEIGHTS:
        results = x.matrix_report(variant)
        stable, differences = x.repeat_counts(variant)
        if stable != {"original": 12, "volna": 12} or len(differences) != sum(
                g["pairs"] - g["matches"] for groups in results.values() for g in groups.values()):
            raise ValueError("Prose replay differs from the reported release measurements")
        for lang, page in (("en", root/"README.md"), ("ru", root/"docs"/"README.ru.md")):
            if writing(results[lang], lang) not in page.read_text(encoding="utf-8"):
                raise ValueError(f"CPU {lang} table mismatch for {variant} weights")
            matched += sum(g["matches"] for g in results[lang].values())
    print(f"Verified Linux tables for 112 lab pairs and 104 bilingual pairs ({matched} exact).")
