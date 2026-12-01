#!/usr/bin/env python3
"""Turn one returned DA_INVIARE.md into the two CSV files the scorer reads.

    pixi run python checks/e4_v3_from_md.py <returned file.md> <code, e.g. R1> [output folder, default e4_v3/raccolte]

Writes e4_v3/raccolte/<code>.csv and e4_v3/raccolte/<code>_libere.csv; refuses to overwrite them.
Prints the scenarios left empty and any answer that looks malformed, so they can be checked by eye.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

VER = Path(__file__).resolve().parent.parent
OUT = VER / "e4_v3/raccolte"
SCENARIOS = [f"B{n:02d}" for n in range(1, 21)]
FREE = ["L1", "L2", "L3"]
FIELDS = ["dataset", "algoritmi", "misure", "cutoff", "divisione", "test_pct", "validazione_pct", "valutazione", "negativi",
          "filtri", "feedback", "ripetizioni", "tempo_massimo_secondi"]


def sections(text: str):
    """{id: body} for every '### A01'... heading."""
    parts = re.split(r"^###\s+(B\d{2}|L\d)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def sentence(body: str) -> str:
    """The text in the answer box; if the fences were removed, the text after the label."""
    after = body.split("**La tua frase, in inglese:**", 1)[-1]
    after = after.split("**Cosa intendevi:**", 1)[0]
    fenced = re.search(r"```[a-z]*\n(.*?)```", after, flags=re.S)
    raw = fenced.group(1) if fenced else after
    raw = re.sub(r"^\s*>\s?", "", raw, flags=re.M).replace("```text", "").replace("```", "")
    return " ".join(raw.split()).strip(" -")


def form(body: str):
    block = body.split("**Cosa intendevi:**", 1)[-1] if "**Cosa intendevi:**" in body else ""
    values = {}
    for line in block.splitlines():
        match = re.match(r"\s*-\s*([a-z_]+)\s*:\s*(.*)$", line)
        if match and match.group(1) in FIELDS:
            values[match.group(1)] = match.group(2).strip().strip("`").strip()
    return values


def main(argv) -> int:
    if len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    source, code = Path(argv[0]), argv[1]
    out = Path(argv[2]) if len(argv) == 3 else OUT
    if not re.fullmatch(r"(?:R|DEV)\d{0,2}", code):
        raise SystemExit("the code must look like R1, R2, ...")
    found = sections(source.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    main_csv, free_csv = out / f"{code}.csv", out / f"{code}_libere.csv"
    if main_csv.exists() or free_csv.exists():
        raise SystemExit(f"{main_csv.name} or {free_csv.name} already exists: not overwritten")
    empty, odd = [], []
    with main_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scenario", "autore", "frase"])
        for sid in SCENARIOS + FREE:
            text = sentence(found.get(sid, ""))
            writer.writerow([sid, code, text])
            if not text:
                empty.append(sid)
            elif len(text.split()) < 5 or re.search(r"[àèéìòù]|\b(?:il|lo|gli|dati|confronta)\b", text, re.I):
                odd.append(sid)
    with free_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "autore"] + FIELDS)
        for lid in FREE:
            values = form(found.get(lid, ""))
            writer.writerow([lid, code] + [values.get(field, "") for field in FIELDS])
    missing = [sid for sid in SCENARIOS + FREE if sid not in found]
    print(f"{code}: written {main_csv.name}, {free_csv.name}")
    print("  sections not found:", missing or "none")
    print("  empty answers:", empty or "none")
    print("  to check by eye (very short or not English?):", odd or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
