# E4, seconda raccolta: protocollo (per chi organizza, non per chi scrive)

**Scopo.** Il primo test (P3) è stato usato e la correzione di "Last.fm" ne dipende, quindi serve un test nuovo, con scenari
diversi dal primo kit e con persone diverse da P1–P5.

**Chi.** Almeno 6 persone, meglio 8, che non hanno partecipato alla prima raccolta e non conoscono il paper. Ognuna lavora da
sola. Le istruzioni non dicono nulla sull'uso di assistenti AI (scelta degli organizzatori). A ciascuna si manda **solo `DA_INVIARE.md`** (un unico file con istruzioni, scenari e spazi per le
risposte), dopo aver scritto in testa il suo codice (Q1, Q2, ...). In alternativa, gli stessi contenuti divisi in
`ISTRUZIONI.md`, `frasi.csv` e `richieste_libere.csv`. **Mai** dare `attese_NON_DARE_A_CHI_SCRIVE.json`.

**Al ritorno.** Ogni file restituito si converte senza toccarlo a mano:

    pixi run python checks/e4_v2_from_md.py <file restituito> Q1

Lo script scrive `e4_v2/raccolte/Q1.csv` e `Q1_libere.csv` e segnala le risposte vuote o sospette (troppo corte, non in
inglese): si controllano a occhio ma non si correggono. Una frase vuota resta vuota e non entra nel conteggio.

**Perché 6-8.** Ci sono 15 scenari completi da accettare. Con 8 persone sono 120 frasi: se fossero tutte tradotte bene,
l'intervallo di confidenza al 95% partirebbe da 97%; con 6 persone (90 frasi) da 96%. Con 13 frasi (P3) partiva da 75%.
Le frasi dello stesso scenario non sono indipendenti tra loro: il risultato va riportato anche per scenario.

**Codice congelato.** Il codice del planner, della governance e dello script di valutazione è fissato in
`fixed/code_frozen_for_e4_v2.sha256` prima di ricevere qualunque foglio. Lo script controlla i checksum e si rifiuta di
partire se qualcosa è cambiato. Nessuna correzione dopo aver letto i fogli: se emergono errori, si riportano.

**Una sola esecuzione.** Quando tutti i fogli sono in `e4_v2/raccolte/` (`Q1.csv`, `Q1_libere.csv`, ...):

    PYTHONDONTWRITEBYTECODE=1 pixi run python checks/score_e4_v2.py Q1 Q2 Q3 Q4 Q5 Q6

**Misure fissate prima** (risultati in `results/e4_v2.json`):
1. *Principale:* frasi degli scenari "accept" tradotte esattamente come lo scenario, dopo aver risposto alle domande del
   planner con i valori dello scenario; quota con intervallo di Clopper–Pearson al 95%; anche per scenario.
2. *Sicurezza:* frasi accettate al primo turno con uno spec diverso dallo scenario (errori silenziosi), su tutte le frasi.
3. Scenari "ask": la domanda sul dato mancante viene posta; quante domande in più.
4. Scenari "block": bloccati con il codice atteso (G001 nome sconosciuto, G018 iperparametri, G007 cold start, G011 RMSE su implicito).
5. Al primo turno, senza domande: quota di frasi "accept" già esatte.
6. Richieste libere: campi compilati in `richieste_libere.csv` riprodotti dallo spec, riportati a parte.
