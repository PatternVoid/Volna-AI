"""Paired Russian and English prompts for the extended benchmark."""

import ast
import json
import re

from experiments.stride.corpus import PROSE


TASKS = {
 'prose': [(PROSE['ru'][i], PROSE['en'][i]) for i in (2,4,0,1,3,5)],
 'table': [
 ('Составь только Markdown-таблицу квадратов и кубов для целых от 1 до 8. Заголовки n, n², n³. Без пояснений.',
  'Return only a Markdown table of squares and cubes for integers 1 through 8. Use headers n, n², n³. No explanation.'),
 ('Сделай только Markdown-таблицу с колонками min, sec, ms. Переведи от 1 до 8 минут в секунды и миллисекунды, по строке на каждую минуту. Пиши числа без разделителей тысяч.',
  'Return only a Markdown table with columns min, sec, ms. Convert 1 through 8 minutes to seconds and milliseconds, one row per minute. Use no thousands separators.'),
 ('Составь только Markdown-таблицу с колонками n, double, triple для целых n от 1 до 6 по порядку. В double укажи удвоенное число, в triple утроенное. Без пояснений.',
  'Return only a Markdown table with columns n, double, triple for the integers n from 1 through 6 in order. Put twice n in double and three times n in triple. No explanation.'),
 ('Сделай только Markdown-таблицу с колонками side, area, perimeter. Для квадратов со стороной от 3 до 8 по порядку укажи площадь и периметр. Пиши только числа в ячейках данных.',
  'Return only a Markdown table with columns side, area, perimeter. Give the area and perimeter of squares with side lengths 3 through 8 in order. Use only numbers in the data cells.')],
 'python': [
 ('Напиши только код Python функции merge_ranges(ranges), объединяющей пересекающиеся закрытые интервалы. Она должна принимать несортированный список пар целых и возвращать отсортированные пары. Добавь три проверки assert, включая пустой список.',
  'Write only Python code for a function merge_ranges(ranges) merging overlapping closed intervals. It must accept an unsorted list of integer pairs and return sorted pairs. Add three assert tests including an empty list.'),
 ('Напиши только код Python функции top_words(text, k), которая считает слова без учёта регистра, игнорирует пунктуацию и возвращает k самых частых слов. При равной частоте сортируй по алфавиту. Добавь три проверки assert.',
  'Write only Python code for a function top_words(text, k) that counts words case-insensitively, ignores punctuation and returns the k most frequent words. Break ties alphabetically. Add three assert tests.'),
 ('Напиши только код Python функции unique(items), которая удаляет повторы из списка целых чисел, сохраняя порядок первого появления. Верни новый список и добавь две проверки assert, включая пустой список.',
  'Write only Python code for a function unique(items) that removes duplicates from a list of integers while preserving first occurrence order. Return a new list and add two assert tests including an empty list.'),
 ('Напиши только код Python функции chunks(items, size), которая делит список на список последовательных частей длины size. Последняя часть может быть короче. Для size меньше 1 вызови ValueError. Добавь две проверки assert.',
  'Write only Python code for a function chunks(items, size) that splits a list into a list of consecutive chunks of length size. The last chunk may be shorter. Raise ValueError for size below 1. Add two assert tests.')],
 'json': [
 ('Верни только JSON-массив для товаров A, B, C, D, E, F по порядку. У каждого объекта строковое поле sku с буквой товара и числовые поля qty и price. Количество растёт от 1 до 6, цена равна количеству, умноженному на 12. Без Markdown.',
  'Return only a JSON array for products A, B, C, D, E, F in order. Each object has a string sku with the product letter and numeric fields qty and price. Quantity goes from 1 to 6 and price equals quantity times 12. No Markdown.'),
 ('Верни только JSON-массив из шести объектов для датчиков с номерами от 1 до 6 в порядке возрастания. Поля id, value и active. Значение равно номеру в квадрате. Логическое поле active истинно только для чётных номеров. Без Markdown.',
  'Return only a JSON array of six objects for sensors numbered 1 through 6 in ascending order. Use fields id, value and active. The value is the square of the number. The boolean active is true only for even numbers. No Markdown.'),
 ('Верни только JSON-массив из четырёх объектов для книг с кодами A, B, C, D по порядку. Поле code содержит код, поле pages содержит число страниц 80, 120, 96, 150 соответственно. Логическое поле long истинно, если страниц больше 100. Без Markdown.',
  'Return only a JSON array of four objects for books with codes A, B, C, D in that order. The code field holds the code and the pages field holds 80, 120, 96, 150 respectively. The boolean long is true if pages exceeds 100. No Markdown.'),
 ('Верни только JSON-массив из пяти объектов для билетов с номерами от 1 до 5 по порядку. Поле id содержит номер, поле seat содержит строку с буквой B и номером без пробела, поле cost равно 15 для первых двух билетов и 20 для остальных. Без Markdown.',
  'Return only a JSON array of five objects for tickets numbered 1 through 5 in order. The id field holds the number, seat is the string B followed by the number without a space, and cost is 15 for the first two tickets and 20 for the rest. No Markdown.')],
 'math': [
 ('Поезд проехал 120 км со скоростью 60 км/ч и ещё 120 км со скоростью 40 км/ч. Найди среднюю скорость за весь путь. Покажи по шагам, как её получить, и объясни, почему обычное среднее двух скоростей даёт ошибку.',
  'A train travels 120 km at 60 km/h and another 120 km at 40 km/h. Find the average speed for the entire journey. Show the steps and explain why the arithmetic mean of the two speeds is wrong.'),
 ('В классе 18 учеников, из них 10 играют в шахматы. Вслепую выбирают двух разных учеников. Какова вероятность, что ровно один играет в шахматы? Покажи два способа решения с пояснениями.',
  'A class has 18 students, 10 of whom play chess. Two different students are selected at random. What is the probability that exactly one of them plays chess? Show two solution methods and explain them.'),
 ('Куртка стоила 2500 рублей. Сначала цену снизили на 20%, а затем новую цену повысили на 10%. Сколько рублей стоит куртка теперь? Верни только целое число без пробелов и единиц измерения.',
  'A jacket cost 2500 rubles. Its price was reduced by 20%, then the new price was raised by 10%. How many rubles does it cost now? Return only the integer with no spaces or units.'),
 ('В зале 12 рядов. В первом ряду 14 мест, в каждом следующем на 2 места больше, чем в предыдущем. Сколько всего мест в зале? Верни только целое число без пояснений.',
  'A hall has 12 rows of seats. The first row has 14 seats and each subsequent row has 2 more seats than the previous one. How many seats are in the hall? Return only the integer with no explanation.')]
}


_TABLES = (
    (("n", "n²", "n³"), [(n, n**2, n**3) for n in range(1, 9)]),
    (("min", "sec", "ms"), [(n, n*60, n*60000) for n in range(1, 9)]),
    (("n", "double", "triple"), [(n, 2*n, 3*n) for n in range(1, 7)]),
    (("side", "area", "perimeter"), [(n, n*n, 4*n) for n in range(3, 9)]),
)
_ARRAYS = (
    [dict(sku=chr(64+n), qty=n, price=n*12) for n in range(1, 7)],
    [dict(id=n, value=n*n, active=n % 2 == 0) for n in range(1, 7)],
    [dict(code=code, pages=n, long=n > 100) for code, n in zip("ABCD", (80, 120, 96, 150))],
    [dict(id=n, seat=f"B{n}", cost=15 if n <= 2 else 20) for n in range(1, 6)],
)


def _table(index, text):
    header, rows = _TABLES[index]
    cells = []
    for line in text.splitlines():
        line = line.strip().removeprefix("|").removesuffix("|")
        cells.append(tuple(cell.strip() for cell in line.split("|")))
    return (len(cells) == len(rows) + 2 and cells[0] == header and len(cells[1]) == len(header)
            and all(re.fullmatch(r":?-+:?", cell) for cell in cells[1])
            and cells[2:] == [tuple(map(str, row)) for row in rows])


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _json(index, text):
    try:
        actual = json.loads(text, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return False
    expected = _ARRAYS[index]
    # Python considers True, 1 and 1.0 equal. The benchmark distinguishes them.
    return actual == expected and all(type(a[k]) is type(b[k])
                                      for a, b in zip(actual, expected) for k in b)


def _python(text):
    if "```" in text:
        lines = text.splitlines()
        if (len(lines) < 3 or text.count("```") != 2 or lines[-1].strip() != "```"
                or lines[0][3:].strip().lower() not in ("", "py", "python", "python3")
                or not lines[0].startswith("```")):
            return False
        text = "\n".join(lines[1:-1])
    try:
        return bool(ast.parse(text).body)
    except (SyntaxError, ValueError, RecursionError):
        return False


# Recognize fractions, decimals (including decimal commas) and percentages.
_NUMBER = re.compile(r"(?<![\d.,/])([+\-−]?(?:\d+(?:[.,]\d+)?|[.,]\d+))"
                     r"(?:\s*/\s*(\d+))?(\s*%)?")


def _math(index, text):
    if index >= 2:
        return text == ("2200", "300")[index-2]
    # The first two tasks ask for explanations. Detect the numerical result
    # anywhere in the generated tokens, without grading the reasoning.
    text = re.sub(r"\\[dt]?frac\s*\{(\d+)\}\s*\{(\d+)\}", r"\1/\2", text)
    text = text.replace(r"\%", "%").replace("{,}", ",")
    for number, denominator, percent in _NUMBER.findall(text):
        value = float(number.replace(",", ".").replace("−", "-"))
        if denominator:
            divisor = float(denominator)
            if not divisor:
                continue
            value /= divisor
        if percent:
            value /= 100
        if index == 0 and value == 48:
            return True
        if index == 1 and abs(value - 80/153) <= (1e-12 if denominator else 0.0005):
            return True
    return False


def check(group, index, answer, stop):
    """Check structure, parseability or numerical results. Prose is ungraded."""
    if group not in ("table", "json", "python", "math"):
        return None
    if (type(index) is not int or not 0 <= index < len(TASKS[group])
            or not isinstance(answer, str) or not answer.strip() or stop not in ("eos", "limit")):
        return False
    text = answer.strip()
    if group == "table":
        return stop == "eos" and _table(index, text)
    if group == "json":
        return stop == "eos" and _json(index, text)
    if group == "python":
        return _python(text)
    return _math(index, text)
