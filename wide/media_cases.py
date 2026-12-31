"""Original input-only fixtures for local LFM3 vision and audio measurements."""
from hashlib import sha256
from math import isqrt
from pathlib import Path
from struct import pack
import subprocess
from tempfile import TemporaryDirectory
import wave
import zlib


W, H = 448, 320
INK, PAPER = "172C4B", "FFFFFF"
# Five bits per row. Fixed lettering keeps the charts independent of fonts,
# display resolution and a graphics context.
FONT = {
    "0": "0e11131519110e", "1": "040c040404040e", "2": "0e11010204081f", "3": "1e01010e01011e",
    "4": "02060a121f0202", "5": "1f10101e01011e", "6": "0e10101e11110e", "7": "1f010204080808",
    "8": "0e11110e11110e", "9": "0e11110f01010e", "A": "0e11111f111111", "B": "1e11111e11111e",
    "C": "0f10101010100f", "D": "1e11111111111e", "E": "1f10101e10101f", "F": "1f10101e101010",
    "G": "0f10101311110f", "H": "1111111f111111", "I": "0e04040404040e", "K": "11121418141211",
    "L": "1010101010101f", "M": "111b1515111111", "N": "11111915131111", "O": "0e11111111110e",
    "P": "1e11111e101010", "R": "1e11111e141211", "S": "0f10100e01011e", "T": "1f040404040404",
    "U": "1111111111110e", "V": "11111111110a04", "W": "1111111515150a", " ": "00000000000000",
}


class Chart:
    def __init__(self, title):
        self.pixels = bytearray(b"\xff" * (W * H * 3))
        self.text(W//2, 29, title, 3)

    def rect(self, x, y, w, h, color):
        line = bytes.fromhex(color) * w
        for row in range(y, y+h):
            pos = (row*W+x)*3
            self.pixels[pos:pos+len(line)] = line

    def text(self, x, y, label, size, color=INK):
        left = x - (6*len(label)-1)*size//2
        for char in label:
            for row, bits in enumerate(bytes.fromhex(FONT[char])):
                for col in range(5):
                    if bits & (16 >> col):
                        self.rect(left+col*size, y-7*size//2+row*size, size, size, color)
            left += 6*size

    def disk(self, x, y, radius, color):
        for dy in range(-radius, radius+1):
            dx = isqrt(radius*radius-dy*dy)
            self.rect(x-dx, y+dy, 2*dx+1, 1, color)

    def png(self):
        def chunk(kind, data):
            return pack(">I", len(data)) + kind + data + pack(">I", zlib.crc32(kind + data))
        stride = W*3
        rows = b"".join(b"\0" + self.pixels[i:i+stride] for i in range(0, len(self.pixels), stride))
        header = pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def stock():
    chart = Chart("CRATES PER DEPOT")
    for n in range(0, 25, 6):
        y = 268-7*n
        chart.rect(48, y, 386, 2, "D2DEEB")
        chart.text(25, y, str(n), 2, "526580")
    for i, (name, n, color) in enumerate([("NORTH", 24, "3167CC"), ("EAST", 10, "009278"),
                                         ("SOUTH", 18, "E17C23"), ("WEST", 14, "8050AF")]):
        x = 96+96*i
        chart.rect(x-30, 268-7*n, 60, 7*n, color)
        chart.text(x, 247-7*n, str(n), 3)
        chart.text(x, 292, name, 2)
    return chart.png()


def readings():
    chart = Chart("SENSOR READINGS")
    for i, row in enumerate([[6, 11, 8, 4], [7, 12, 2, 5], [9, 3, 8, 1]]):
        for j, n in enumerate(row):
            x, y = 77+98*j, 98+80*i
            color = ["E4F5F3", "A6E2DA", "147D86", "124873"][(n-1)//3]
            chart.rect(x-46, y-37, 92, 74, color)
            chart.text(x, y, str(n), 4, INK if n <= 6 else PAPER)
    return chart.png()


def routes():
    chart = Chart("TRAVEL TIME IN MINUTES")
    nodes = {"A": (48, 176), "B": (224, 84), "C": (224, 268), "D": (400, 176)}
    for start, end, minutes in [("A", "B", 4), ("B", "D", 7), ("A", "C", 8), ("C", "D", 2), ("A", "D", 13)]:
        x, y = nodes[start]
        X, Y = nodes[end]
        for dx in range(X-x):
            chart.rect(x+dx, y+(Y-y)*dx//(X-x)-2, 1, 5, "647899")
        mid = ((x+X)//2, (y+Y)//2)
        chart.disk(*mid, 23, "FFE4A8")
        chart.text(*mid, str(minutes), 3)
    for name, point in nodes.items():
        chart.disk(*point, 32, "2253A2")
        chart.text(*point, name, 4, PAPER)
    return chart.png()


def _check_audio(wav):
    with wave.open(str(wav)) as audio:
        frames = audio.getnframes()
        if ((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000)
                or not 16000 <= frames <= 60*16000 or not any(audio.readframes(frames))):
            raise RuntimeError("macOS say did not produce usable speech. Check access to the Samantha voice.")


def speech(root):
    script = ("Morning update. Move six crates from the north depot to the east depot before noon. "
              "Then send four crates from the south depot to the west depot by three this afternoon. "
              "Please confirm both transfers.")
    output = root / ("memo-" + sha256(script.encode()).hexdigest()[:12] + ".wav")
    if output.exists():
        _check_audio(output)
    else:
        with TemporaryDirectory(dir=root) as temp:
            source, wav = Path(temp) / "memo.aiff", Path(temp) / "memo.wav"
            subprocess.run(["/usr/bin/say", "-v", "Samantha", "-r", "170", "-o", source, script], check=True, timeout=45)
            subprocess.run(["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", source, wav],
                           check=True, timeout=45)
            _check_audio(wav)
            wav.rename(output)
    return str(output)


def cases(directory: Path, omni: bool) -> list[dict]:
    """Materialize one set of stimuli to reuse across every decoding mode."""
    root = directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    items = []
    for name, draw, prompt in [
        ("stock", stock, "Describe this chart in about 60 words. Rank all depots with their counts, compare the "
                         "largest and smallest, and show how to calculate the total."),
        ("readings", readings, "Write Python to store this grid as a nested list in visual order. Print the row sums "
                               "and the largest column sum. Include the numerical results in comments."),
        ("routes", routes, "Compare all three routes from A to D with at most one stop. Show each calculation, "
                           "then explain which route is fastest and how much time it saves over each alternative."),
    ]:
        data = draw()
        path = root / (name + "-" + sha256(data).hexdigest()[:12] + ".png")
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Changed chart in fixture directory: {path.name}")
        else:
            with path.open("xb") as out:
                out.write(data)
        items.append(dict(id=name, prompt=prompt, media=[str(path)]))
    if omni:
        memo = speech(root)
        items.append(dict(id="memo", media=[memo], prompt="Transcribe the spoken update, then summarize it in "
                          "two action items with quantities, destinations and deadlines."))
        items.append(dict(id="transfers", media=[items[0]["media"][0], memo],
                          prompt="Use the chart as starting inventory and apply the spoken transfers. Show the "
                                 "arithmetic for every depot and explain how the rankings and total change."))
    return items
