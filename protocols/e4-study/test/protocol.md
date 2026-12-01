# E4, terza raccolta: protocollo (per chi organizza, non per chi scrive)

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
