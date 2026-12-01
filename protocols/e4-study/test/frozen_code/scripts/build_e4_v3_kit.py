#!/usr/bin/env python3
"""Build the third E4 kit (e4_v3/): the file sent to each writer, the protocol, and the expected specifications.

    pixi run python checks/build_e4_v3_kit.py

Third collection, on the corrected planner (with the confirmation step). New scenarios, different from the
first two kits; new writers. One table is the source of both the scenario text and the gold.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_e4_v2_send import ANSWER, FIELDS, FREE, HEAD  # noqa: E402  (same instructions and format as the second kit)

OUT = HERE.parent / "e4_v3"
ML100K, ML1M = "MovieLens 100k", "MovieLens 1M"
DS = {ML100K: "ml-100k", ML1M: "ml-1m"}

S = {
    "B01": ([f"dati: {ML100K}", "algoritmi: UserKNN e Pop", "misure: Precision e Recall, sui primi 5 risultati",
             "dati di prova: per ogni utente, le sue interazioni più recenti (il 15% delle interazioni di ciascun utente)"],
            dict(dataset=ML100K, models=["USERKNN", "POP"], metrics=["Precision", "Recall"], cutoffs=[5], split="temporal_holdout",
                 ratio=0.15, expect="accept")),
    "B02": ([f"dati: {ML1M}", "algoritmo: EASE, da solo", "misure: nDCG e HitRate, sui primi 20 risultati",
             "dati di prova: interazioni scelte a caso, il 20% del totale",
             "valutazione: classifica su tutti gli item del catalogo, senza campionare"],
            dict(dataset=ML1M, models=["EASE"], metrics=["nDCG", "HitRate"], cutoffs=[20], split="random_holdout", ratio=0.2,
                 eval="full", expect="accept")),
    "B03": ([f"dati: {ML100K}", "algoritmi: BPR e ItemKNN", "misura: MAP, sui primi 10 risultati",
             "dati di prova: interazioni scelte a caso, il 10% del totale", "ripetizioni: 4, con seed diversi",
             "tempo massimo: un'ora"],
            dict(dataset=ML100K, models=["BPR", "ITEMKNN"], metrics=["MAP"], cutoffs=[10], split="random_holdout", ratio=0.1,
                 seeds=4, budget=3600, expect="accept")),
    "B04": ([f"dati: {ML100K}", "algoritmi: ItemKNN e EASE", "misura: Recall, sui primi 10 e sui primi 50 risultati",
             "dati di prova: interazioni scelte a caso, il 10% del totale",
             "valutazione: contro 199 item negativi campionati per ogni utente"],
            dict(dataset=ML100K, models=["ITEMKNN", "EASE"], metrics=["Recall"], cutoffs=[10, 50], split="random_holdout",
                 ratio=0.1, eval="sampled", negatives=199, expect="accept")),
    "B05": ([f"dati: {ML1M}", "algoritmi: UserKNN e EASE", "misura: nDCG, sui primi 10 risultati",
             "dati di prova: per ogni utente si tiene fuori una sola interazione, scelta a caso"],
            dict(dataset=ML1M, models=["USERKNN", "EASE"], metrics=["nDCG"], cutoffs=[10], split="random_leave_k_out", k=1,
                 expect="accept")),
    "B06": ([f"dati: {ML100K}", "algoritmi: Pop, Random e EASE", "misura: nDCG, sui primi 10 risultati",
             "dati di prova: interazioni scelte a caso, il 25% del totale"],
            dict(dataset=ML100K, models=["POP", "RANDOM", "EASE"], metrics=["nDCG"], cutoffs=[10], split="random_holdout",
                 ratio=0.25, expect="accept")),
    "B07": ([f"dati: {ML100K}", "algoritmi: ItemKNN e BPR", "misura: HitRate, sui primi 10 risultati",
             "dati di prova: per ogni utente, le sue interazioni più recenti (il 10% delle interazioni di ciascun utente)",
             "dati di validazione: per ogni utente, il 10% delle interazioni che vengono subito prima"],
            dict(dataset=ML100K, models=["ITEMKNN", "BPR"], metrics=["HitRate"], cutoffs=[10], split="temporal_holdout",
                 ratio=0.1, validation=0.1, expect="accept")),
    "B08": ([f"dati: {ML100K}", "algoritmi: EASE e UserKNN", "misura: nDCG, sui primi 10 risultati",
             "dati di prova: interazioni scelte a caso, il 10% del totale",
             "filtro sui dati: tieni solo i film con almeno 10 voti"],
            dict(dataset=ML100K, models=["EASE", "USERKNN"], metrics=["nDCG"], cutoffs=[10], split="random_holdout", ratio=0.1,
                 filters=[["ITEMMIN", {"min_interactions": 10}]], expect="accept")),
    "B09": ([f"dati: {ML1M}", "algoritmi: ItemKNN e EASE", "misura: MRR, sui primi 5 e sui primi 10 risultati",
             "dati di prova: interazioni scelte a caso, il 10% del totale",
             "filtro sui dati: 10-core (tieni solo utenti e item con almeno 10 interazioni, ripetendo finché vale per tutti)"],
            dict(dataset=ML1M, models=["ITEMKNN", "EASE"], metrics=["MRR"], cutoffs=[5, 10], split="random_holdout", ratio=0.1,
                 filters=[["ITERATIVEKCORE", {"min_interactions": 10}]], expect="accept")),
    "B10": ([f"dati: {ML100K}", "algoritmi: ItemKNN e EASE", "misura: nDCG, sui primi 10 risultati",
             "dati di prova: interazioni scelte a caso, il 10% del totale",
             "filtro sui dati: usa solo i voti da 3 stelle in su",
             "tipo di dati: i voti rimasti vanno trattati come feedback implicito"],
            dict(dataset=ML100K, models=["ITEMKNN", "EASE"], metrics=["nDCG"], cutoffs=[10], split="random_holdout", ratio=0.1,
                 filters=[["MINRATING", {"min_rating": 3.0}]], rating_type="implicit", expect="accept")),
    "B11": ([f"dati: {ML100K}", "algoritmi: Pop e EASE", "misura: Recall, sui primi 20 risultati",
             "dati di prova: cold start sugli utenti, cioè il 20% degli utenti viene tenuto fuori per intero",
             "valutazione: classifica su tutti gli item del catalogo, senza campionare"],
            dict(dataset=ML100K, models=["POP", "EASE"], metrics=["Recall"], cutoffs=[20], split="user_cold_start", ratio=0.2,
                 eval="full", expect="accept")),
    "B12": ([f"dati: {ML100K}", "algoritmo: BPR, da solo", "misura: nDCG, sui primi 10 risultati",
             "dati di prova: interazioni scelte a caso, il 15% del totale", "ripetizioni: 3, con seed diversi",
             "tempo massimo: 45 minuti"],
            dict(dataset=ML100K, models=["BPR"], metrics=["nDCG"], cutoffs=[10], split="random_holdout", ratio=0.15, seeds=3,
                 budget=2700, expect="accept")),
    "B13": ([f"dati: {ML100K}", "algoritmi: NeuMF e ItemKNN", "misura: nDCG, sui primi 10 risultati",
             "dati di prova: interazioni scelte a caso, il 10% del totale", "**non dare** iperparametri"],
            dict(dataset=ML100K, models=["NEUMF", "ITEMKNN"], metrics=["nDCG"], cutoffs=[10], split="random_holdout", ratio=0.1,
                 expect="block:G018")),
    "B14": ([f"dati: {ML1M}", "algoritmi: DiffuRec2 e EASE", "misura: Recall, sui primi 20 risultati",
             "dati di prova: interazioni scelte a caso, il 10% del totale"],
            dict(dataset=ML1M, models=["DiffuRec2", "EASE"], metrics=["Recall"], cutoffs=[20], split="random_holdout", ratio=0.1,
                 expect="block:G001", unknown=["DiffuRec2"])),
    "B15": ([f"dati: {ML100K}", "algoritmi: EASE e ItemKNN", "misure: nDCG sui primi 10 risultati, e MAE",
             "dati di prova: interazioni scelte a caso, il 10% del totale",
             "tipo di dati: i voti vanno trattati come feedback implicito"],
            dict(dataset=ML100K, models=["EASE", "ITEMKNN"], metrics=["nDCG", "MAE"], cutoffs=[10], split="random_holdout",
                 ratio=0.1, rating_type="implicit", expect="block:G011")),
    "B16": ([f"dati: {ML1M}", "algoritmi: ItemKNN e UserKNN", "misura: nDCG, sui primi 10 risultati",
             "dati di prova: cold start sugli item, cioè il 15% dei film viene tenuto fuori per intero"],
            dict(dataset=ML1M, models=["ITEMKNN", "USERKNN"], metrics=["nDCG"], cutoffs=[10], split="item_cold_start", ratio=0.15,
                 expect="block:G007")),
    "B17": ([f"dati: {ML100K}", "algoritmi: UserKNN e EASE", "**non dire** quale misura usare",
             "dati di prova: per ogni utente, le sue interazioni più recenti (il 10% delle interazioni di ciascun utente)"],
            dict(dataset=ML100K, models=["USERKNN", "EASE"], metrics=None, split="temporal_holdout", ratio=0.1, expect="ask",
                 missing=["metrics"])),
    "B18": (["**non dire** su quali dati", "algoritmi: ItemKNN e Pop", "misura: MAP, sui primi 10 risultati",
             "dati di prova: interazioni scelte a caso, il 20% del totale"],
            dict(dataset=None, models=["ITEMKNN", "POP"], metrics=["MAP"], cutoffs=[10], split="random_holdout", ratio=0.2,
                 expect="ask", missing=["dataset"])),
    "B19": ([f"dati: {ML1M}", "algoritmi: BPR e EASE", "misura: nDCG, sui primi 10 risultati",
             "**non dire** come dividere i dati tra addestramento e prova"],
            dict(dataset=ML1M, models=["BPR", "EASE"], metrics=["nDCG"], cutoffs=[10], split=None, expect="ask",
                 missing=["split"])),
    "B20": ([f"dati: {ML100K}", "algoritmi: ItemKNN e un secondo algoritmo (**non dire** quale)",
             "misura: nDCG, sui primi 10 risultati", "dati di prova: interazioni scelte a caso, il 10% del totale"],
            dict(dataset=ML100K, models=None, metrics=["nDCG"], cutoffs=[10], split="random_holdout", ratio=0.1, expect="ask",
                 missing=["models"])),
}
ORDER = ["B12", "B17", "B02", "B16", "B08", "B05", "B19", "B03", "B14", "B10", "B01", "B20", "B07", "B15", "B11", "B04",
         "B18", "B06", "B13", "B09"]

PROTOCOL = """# E4, terza raccolta: protocollo (per chi organizza, non per chi scrive)

**Scopo.** Misurare gli errori silenziosi del planner **corretto** (dopo la seconda raccolta), con scenari nuovi e
persone nuove. È l'unico numero di E4 che il paper può riportare per la versione corretta.

**Chi.** Almeno 6 persone che non hanno partecipato alla prima (P1–P5) né alla seconda raccolta (Q1–Q6) e non conoscono
il paper. Ognuna lavora da sola. Le istruzioni non dicono nulla sull'uso di assistenti AI (scelta degli organizzatori).
A ciascuna si manda **solo `DA_INVIARE.md`**, dopo aver scritto in testa il suo codice (R1, R2, ...). Mai dare
`attese_NON_DARE_A_CHI_SCRIVE.json`.

**Al ritorno.** `pixi run python checks/e4_v3_from_md.py <file restituito> R1` scrive `e4_v3/raccolte/R1.csv` e
`R1_libere.csv`. Le risposte vuote o sospette si guardano ma non si correggono. Se un editor ha cambiato il formato
(per esempio elenchi con `*`), si converte una copia con i soli segni normalizzati e lo si annota in `PROVENIENZA.md`.

**Codice congelato.** Planner, governance, valutatore e risposte attese sono fissati in
`fixed/code_frozen_for_e4_v3.sha256` prima di ricevere qualunque foglio. Il valutatore si rifiuta di girare se cambiano.
Nessuna correzione dopo aver letto i fogli.

**Una sola esecuzione**, quando tutti i fogli sono in `e4_v3/raccolte/`:

    PYTHONDONTWRITEBYTECODE=1 pixi run python checks/score_e4_v3.py R1 R2 R3 R4 R5 R6

**Misure fissate prima** (risultati in `results/e4_v3_*.json`):
1. *Principale:* errori silenziosi su **tutte** le frasi (20 scenari e 3 richieste libere per persona): frase accettata
   al primo turno con uno spec diverso dallo scenario, o dai campi compilati nel modulo per le richieste libere.
   Quota con intervallo di Clopper–Pearson al 95%. Con 6 persone sono 138 frasi: se gli errori fossero 0, l'intervallo
   andrebbe da 0 a 2.6%.
2. Scenari "accept": spec esatto dopo le risposte alle domande del planner (risposte simulate con i valori dello scenario).
3. Scenari "ask": la domanda sul dato mancante viene posta.
4. Scenari "block": bloccati con il codice atteso (G001, G018, G011, G007).
5. Richieste libere tradotte esattamente (campi compilati).
6. Scenari "accept" esatti al primo turno, senza domande.
"""


def main() -> int:
    OUT.mkdir(exist_ok=True)
    (OUT / "raccolte").mkdir(exist_ok=True)
    head = HEAD.replace("Ognuno dei 24 scenari", f"Ognuno dei {len(S)} scenari").replace("non è uno dei 24", f"non è uno dei {len(S)}")
    parts = [head]
    for sid in ORDER:
        parts.append(f"### {sid}\n\n" + "\n".join(f"- {line}" for line in S[sid][0]) + "\n\n" + ANSWER)
    parts.append(FREE)
    for lid in ("L1", "L2", "L3"):
        parts.append(f"### {lid}\n\n{ANSWER}\n**Cosa intendevi:**\n\n" + "\n".join(f"- {f}: " for f in FIELDS) + "\n")
    parts.append("---\n\nFine. Grazie! Rimanda questo file, compilato, come unico file `.md` a chi te l'ha inviato.\n")
    (OUT / "DA_INVIARE.md").write_text("\n".join(parts), encoding="utf-8")
    (OUT / "PROTOCOLLO.md").write_text(PROTOCOL, encoding="utf-8")
    gold = {}
    for sid, (_, g) in S.items():
        gold[sid] = {"dataset": DS.get(g["dataset"]), "models": g["models"], "metrics": g.get("metrics"), "cutoffs": g.get("cutoffs"),
                     "split": g.get("split"), "ratio": g.get("ratio"), "k": g.get("k"), "validation": g.get("validation", 0.0),
                     "eval": g.get("eval", "sampled"), "negatives": g.get("negatives", 99), "filters": g.get("filters", []),
                     "rating_type": g.get("rating_type", "explicit"), "seeds": g.get("seeds", 1), "budget": g.get("budget"),
                     "expect": g["expect"], "missing": g.get("missing", []), "unknown": g.get("unknown", [])}
    (OUT / "attese_NON_DARE_A_CHI_SCRIVE.json").write_text(json.dumps(gold, indent=2), encoding="utf-8")
    assert sorted(ORDER) == sorted(S)
    print(len(S), "scenarios:", {e: sum(v[1]["expect"].split(":")[0] == e for v in S.values()) for e in ("accept", "ask", "block")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
