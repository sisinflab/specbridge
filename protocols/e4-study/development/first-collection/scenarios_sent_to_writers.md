# Scenari per scrivere le richieste

Ogni scenario descrive un esperimento su sistemi di raccomandazione. Scrivi **in inglese** la richiesta che faresti a un assistente per ottenerlo.

- Usa le tue parole, nello stile che useresti davvero: frasi lunghe o corte, ordine libero, abbreviazioni e maiuscole come ti vengono.
- Metti tutte le informazioni dello scenario e nient'altro. Dove c'è scritto **non dire** o **non nominare**, lascia fuori quell'informazione.
- Lavora da solo, senza assistenti AI e senza leggere il paper, il codice o le frasi di altri.
- Se sbagli a scrivere, lascia pure la frase com'è.
- Alla fine aggiungi 3 richieste libere (righe L1, L2, L3): esperimenti che chiederesti tu.
- Scrivi le frasi in `frasi.csv`, con un codice al posto del tuo nome (per esempio P1).

**S01**

- dati: MovieLens 100k
- algoritmi: ItemKNN e EASE
- misura: nDCG, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 5% del totale
- tempo massimo: 600 secondi

**S02**

- dati: MovieLens 100k
- algoritmi: Bert4RecV2 e ItemKNN
- misura: nDCG, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 10% del totale

**S03**

- dati: MovieLens 100k
- algoritmi: SASRec2 e ItemKNN
- misura: nDCG, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 10% del totale

**S04**

- dati: MovieLens 100k
- algoritmi: ItemKNN
- misura: nDCG, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 10% del totale

**S05**

- dati: MovieLens 100k
- algoritmi: ItemKNN e EASE
- misura: nDCG, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 10% del totale
- ripetizioni: 2, con seed diversi

**S06**

- dati: MovieLens 100k
- algoritmi: LightGCN2 e EASE
- misura: nDCG, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 10% del totale

**S07**

- dati: MovieLens 100k
- algoritmi: ItemKNN e EASE
- misura: Precision, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 10% del totale

**S08**

- dati: MovieLens 100k
- algoritmi: ItemKNN e EASE
- misura: nDCG, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 10% del totale

**S09**

- dati: MovieLens 100k
- algoritmi: UserKNN e ItemKNN
- misura: HitRate, sui primi 20 risultati
- dati di prova: le interazioni più recenti, il 15% del totale

**S10**

- dati: MovieLens 100k
- algoritmi: EASE e UserKNN
- misura: nDCG, sui primi 20 risultati
- dati di prova: le interazioni più recenti, il 10% del totale

**S11**

- dati: MovieLens 100k
- algoritmi: ItemKNN e EASE
- misura: nDCG, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 10% del totale
- tempo massimo: 5 minuti

**S12**

- dati: MovieLens 100k
- algoritmi: UserKNN e EASE
- misura: Recall, sui primi 10 risultati
- dati di prova: interazioni scelte a caso, il 10% del totale
- ripetizioni: 4, con seed diversi

**S13**

- dati: MovieLens 100k
- algoritmi: EASE e ItemKNN
- misura: nDCG, sui primi 5 risultati
- dati di prova: le interazioni più recenti, il 10% del totale
- ripetizioni: 3, con seed diversi

**S14**

- **non dire** su quali dati
- **non nominare** algoritmi precisi
- misura: nDCG, sui primi 10 risultati
- dati di prova: le interazioni più recenti

**S15**

- dati: MovieLens 100k
- algoritmi: ItemKNN e EASE
- **non dire** quale misura usare
- dati di prova: le interazioni più recenti, il 10% del totale

**S16**

- dati: MovieLens 100k
- algoritmi: MultiVAE2 e EASE
- misura: nDCG, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 10% del totale

**S17**

- dati: MovieLens 100k
- algoritmi: ItemKNN e EASE
- misura: nDCG, sui primi 10 risultati
- **non dire** come si scelgono i dati di prova

**S18**

- dati: MovieLens 100k
- **non nominare** algoritmi precisi
- misura: nDCG, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 10% del totale

**S19**

- dati: MovieLens 100k
- algoritmi: ItemKNN e UserKNN
- misura: nDCG e HitRate, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 10% del totale

**S20**

- dati: MovieLens 100k
- algoritmi: ItemKNN e EASE
- misura: nDCG e Recall, sui primi 10 risultati
- dati di prova: interazioni scelte a caso, il 20% del totale

**S21**

- **non dire** su quali dati
- algoritmi: ItemKNN e EASE
- misura: nDCG, sui primi 10 risultati
- dati di prova: le interazioni più recenti, il 10% del totale

**S22**

- dati: MovieLens 100k
- algoritmi: UserKNN e EASE
- misura: nDCG, sui primi 10 risultati
- dati di prova: interazioni scelte a caso, il 30% del totale
- ripetizioni: 2, con seed diversi
