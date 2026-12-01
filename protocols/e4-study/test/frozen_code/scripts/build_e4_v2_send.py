#!/usr/bin/env python3
"""Write e4_v2/DA_INVIARE.md: the single file sent to each writer (instructions, scenarios, space for the answers).

    pixi run python checks/build_e4_v2_send.py

Scenarios come from checks/build_e4_v2_kit.py, the same table as the expected specifications.
The returned file is converted with checks/e4_v2_from_md.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_e4_v2_kit import ORDER, OUT, S  # noqa: E402

FIELDS = ["dataset", "algoritmi", "misure", "cutoff", "divisione", "test_pct", "validazione_pct", "valutazione", "negativi",
          "filtri", "feedback", "ripetizioni", "tempo_massimo_secondi"]
ANSWER = "**La tua frase, in inglese:**\n\n```text\n\n```\n"

HEAD = """# Scrivere richieste per un assistente di esperimenti

**Il tuo codice:** ____ *(lo scrive chi ti manda il file; non mettere il tuo nome)*

Grazie per l'aiuto. Ti chiediamo circa **40 minuti**.

## Cosa devi fare

Ognuno dei 24 scenari qui sotto descrive un esperimento su sistemi di raccomandazione (algoritmi che suggeriscono film).
Per ogni scenario scrivi **in inglese** la richiesta che faresti a un assistente per fargli eseguire quell'esperimento,
come se lo scrivessi in una chat.

## Regole

1. **Usa le tue parole**, nello stile che useresti davvero: frasi lunghe o corte, ordine libero, abbreviazioni e maiuscole come ti vengono.
2. **Metti tutte le informazioni dello scenario e nient'altro.** Non aggiungere dettagli che lo scenario non dice.
3. Dove c'è scritto **non dire** o **non dare**, lascia fuori quell'informazione.
4. **Lavora da solo**, senza confrontarti con altri.
5. Se uno scenario non ti è chiaro, scrivilo come lo hai capito: non chiedere chiarimenti.
6. Se sbagli a scrivere, lascia pure la frase com'è.
7. Non serve conoscere gli algoritmi: i nomi (ItemKNN, EASE, BPR...) vanno solo riportati.

## Come rispondere

Sotto ogni scenario c'è un riquadro: scrivi la frase **tra le due righe con i tre apici** (```` ``` ````), senza toccarle.
Una frase sola per scenario; può andare a capo.

Per esempio, un riquadro compilato si presenta così (il contenuto qui è solo un segnaposto):

```text
Your request goes here, in your own words.
```

Alla fine trovi **3 richieste libere**: esperimenti che chiederesti tu, su MovieLens 100k o MovieLens 1M. Per ognuna,
oltre alla frase, compila il breve elenco "Cosa intendevi" (spiegato là).

Quando hai finito, rimanda le risposte in **un unico file markdown (`.md`)**: questo stesso file, compilato, senza
cambiarne il nome. Non copiare le risposte in Word, PDF o nel testo di un'email, e non dividerle in più file.

---

## Scenari
"""

FREE = """---

## Richieste libere

Scrivi 3 esperimenti che chiederesti tu, su **MovieLens 100k** o **MovieLens 1M**, con le informazioni che preferisci.
Sotto ogni frase compila "Cosa intendevi": **solo per le cose che hai scritto nella frase**. Lascia vuoto il resto.
Valori ammessi:

| campo | cosa scrivere |
|---|---|
| dataset | `ml-100k` oppure `ml-1m` |
| algoritmi | nomi separati da `;` (es. `ItemKNN;EASE`) |
| misure | nomi separati da `;` (es. `nDCG;Recall`) |
| cutoff | numeri separati da `;` (es. `10;20`, per "sui primi 10 e 20 risultati") |
| divisione | `temporale_per_utente`, `casuale`, `leave_one_out_ultima`, `leave_one_out_casuale`, `cold_start_utenti`, `cold_start_item` |
| test_pct | percentuale dei dati di prova (es. `20`); vuoto per leave-one-out |
| validazione_pct | percentuale di validazione, se l'hai chiesta |
| valutazione | `tutti_gli_item` (classifica su tutto il catalogo) oppure `negativi_campionati` |
| negativi | quanti item negativi campionati, se l'hai detto |
| filtri | `kcore=N`, `utenti_min=N`, `item_min=N`, `voto_min=N`, separati da `;` |
| feedback | `esplicito` oppure `implicito` |
| ripetizioni | numero di seed diversi |
| tempo_massimo_secondi | tempo massimo in secondi |
"""


def main() -> int:
    parts = [HEAD]
    for sid in ORDER:
        parts.append(f"### {sid}\n\n" + "\n".join(f"- {line}" for line in S[sid][0]) + "\n\n" + ANSWER)
    parts.append(FREE)
    for lid in ("L1", "L2", "L3"):
        parts.append(f"### {lid}\n\n{ANSWER}\n**Cosa intendevi:**\n\n" + "\n".join(f"- {f}: " for f in FIELDS) + "\n")
    parts.append("---\n\nFine. Grazie! Rimanda questo file, compilato, come unico file `.md` a chi te l'ha inviato.\n")
    (OUT / "DA_INVIARE.md").write_text("\n".join(parts), encoding="utf-8")
    print("written", OUT / "DA_INVIARE.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
