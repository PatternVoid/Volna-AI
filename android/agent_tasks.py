"""One offline tool call at a time. The model only sees the schema and input."""
from pathlib import Path
import re
import hashlib
import json
import sys

source, assets = map(Path,sys.argv[1:])
sys.path.insert(0, str(source))
from wide.app import parse_request

data = []
for name, description, fields, rows in (
    ("truck_eta", "Return a vehicle's ETA at the depot.", ("truck", "depot"), [
        ("RU", "Проверь время прибытия грузовика A92 на склад BR43.", ("A92","BR43")),
        ("EN", "Get the arrival time for truck V32 at depot NE19.", ("V32","NE19"))]),
    ("check_stock", "Check stock by product, site and batch.", ("product","site","batch"), [
        ("EN", "Check stock of product T62 at site ST40 for batch GKJ83.", ("T62","ST40","GKJ83")),
        ("RU", "Проверь наличие товара P73 на складе OX41 из партии UTR25.", ("P73","OX41","UTR25"))])
):
    schema = dict(name=name, description=description, parameters=dict(type="object",
        properties={k: {"type":"string"} for k in fields}, required=list(fields), additionalProperties=False))
    for lang, text, ids in rows:
        if "," in text or tuple(re.findall(r"\b[A-Z]+[0-9]+\b", text)) != ids:
            raise ValueError("Expected one input record with ordered identifiers")
        question, _, _ = parse_request(dict(tool=schema,text=text))
        canonical = "|".join([name]+sorted(f"{k}={v}" for k,v in zip(fields,ids)))
        data.append(dict(key=f"single_{lang.lower()}_{name}",lang=lang,prompt=question,tool=True,
                         reference=hashlib.sha256(canonical.encode("utf8")).hexdigest()))
(assets/"agent.json").write_text(json.dumps([data[i] for i in (0,2,3,1)],ensure_ascii=False,indent=2))
