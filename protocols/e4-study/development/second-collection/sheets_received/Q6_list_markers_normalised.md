# Scrivere richieste per un assistente di esperimenti

**Il tuo codice:** \___\_ *(lo scrive chi ti manda il file; non mettere il tuo nome)*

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

```
Your request goes here, in your own words.

```

Alla fine trovi **3 richieste libere**: esperimenti che chiederesti tu, su MovieLens 100k o MovieLens 1M. Per ognuna,
oltre alla frase, compila il breve elenco "Cosa intendevi" (spiegato là).

Quando hai finito, rimanda le risposte in **un unico file markdown (`.md`)**: questo stesso file, compilato, senza
cambiarne il nome. Non copiare le risposte in Word, PDF o nel testo di un'email, e non dividerle in più file.

## Scenari

### A03

- dati: MovieLens 100k

- algoritmo: BPR, da solo

- misura: nDCG, sui primi 10 risultati

- dati di prova: interazioni scelte a caso, il 10% del totale

- ripetizioni: 5, con seed diversi

- tempo massimo: mezz'ora

**La tua frase, in inglese:**

```
Please test BPR by itself on MovieLens 100k using a random 10% test split, reporting nDCG on the top 10 results over 5 different seeds with a max runtime of half an hour.

```

### A16

- dati: MovieLens 1M

- algoritmi: ItemKNN e EASE

- **non dire** quale misura usare

- dati di prova: interazioni scelte a caso, il 10% del totale

**La tua frase, in inglese:**

```
Can you run ItemKNN and EASE on MovieLens 1M with 10% of interactions randomly held out for testing?

```

### A01

- dati: MovieLens 1M

- algoritmi: EASE e UserKNN

- misura: Recall, sui primi 20 risultati

- dati di prova: interazioni scelte a caso, il 20% del totale

- valutazione: classifica su tutti gli item del catalogo, senza campionare

**La tua frase, in inglese:**

```
On MovieLens 1M, run EASE and UserKNN with a 20% random test set and compute Recall on the top 20 items by ranking the entire catalog without sampling.

```

### A09

- dati: MovieLens 100k

- algoritmi: ItemKNN e EASE

- misura: nDCG, sui primi 10 risultati

- dati di prova: cold start sugli item, cioè il 10% degli item viene tenuto fuori per intero

**La tua frase, in inglese:**

```
Evaluate ItemKNN and EASE on MovieLens 100k using nDCG on the top 10 recommendations in an item cold-start setup where 10% of the items are completely excluded from training.

```

### A12

- dati: MovieLens 100k

- algoritmi: EASE e ItemKNN

- misura: nDCG, sui primi 10 risultati

- dati di prova: interazioni scelte a caso, il 10% del totale

- filtro sui dati: usa solo i voti da 4 stelle in su

**La tua frase, in inglese:**

```
Filter MovieLens 100k to keep only ratings of 4 stars or higher, then compare EASE and ItemKNN on nDCG for the top 10 results using a 10% random test split.

```

### A05

- dati: MovieLens 100k

- algoritmi: UserKNN e EASE

- misura: nDCG, sui primi 10 risultati

- dati di prova: leave-one-out, cioè per ogni utente si tiene fuori la sua ultima interazione

**La tua frase, in inglese:**

```
Using leave-one-out evaluation where each user's final interaction is held out, test UserKNN and EASE on MovieLens 100k and measure nDCG on the top 10 results.

```

### A21

- dati: MovieLens 1M

- algoritmi: BPR e EASE

- misura: nDCG, sui primi 10 risultati

- dati di prova: interazioni scelte a caso, il 10% del totale

- ripetizioni: 3, con seed diversi

- valutazione: contro 100 item negativi campionati per ogni utente

**La tua frase, in inglese:**

```
Run 3 seeds of BPR and EASE on MovieLens 1M with a 10% random test split, calculating top-10 nDCG against 100 sampled negative items per user.

```

### A18

- dati: MovieLens 100k

- algoritmi: EASE e un baseline semplice (**non dire** quale)

- misura: nDCG, sui primi 10 risultati

- dati di prova: interazioni scelte a caso, il 10% del totale

**La tua frase, in inglese:**

```
Test EASE alongside a simple baseline on MovieLens 100k, evaluating top-10 nDCG on 10% randomly selected test interactions.

```

### A07

- dati: MovieLens 100k

- algoritmi: ItemKNN e EASE

- misura: nDCG, sui primi 10 risultati

- dati di prova: per ogni utente, le sue interazioni più recenti (il 10% delle interazioni di ciascun utente)

- tipo di dati: i voti vanno trattati come feedback implicito (conta solo che l'utente abbia interagito)

**La tua frase, in inglese:**

```
Treat MovieLens 100k ratings as implicit feedback where only interactions matter, and compare ItemKNN and EASE on top-10 nDCG using each user's latest 10% of interactions as the test set.

```

### A14

- dati: MovieLens 100k

- algoritmi: HyperRec2 e EASE

- misura: Recall, sui primi 10 risultati

- dati di prova: interazioni scelte a caso, il 10% del totale

**La tua frase, in inglese:**

```
Run HyperRec2 and EASE on MovieLens 100k and check Recall on the top 10 results with a 10% random test split.

```

### A10

- dati: MovieLens 100k

- algoritmi: ItemKNN e EASE

- misura: MRR, sui primi 10 risultati

- dati di prova: interazioni scelte a caso, il 10% del totale

- dati di validazione: un altro 10% scelto a caso

**La tua frase, in inglese:**

```
On MovieLens 100k, evaluate ItemKNN and EASE using MRR on the top 10 results with 10% random test data and a separate 10% random validation set.

```

### A02

- dati: MovieLens 100k

- algoritmi: ItemKNN e Pop

- misure: MAP e nDCG, sui primi 10 risultati

- dati di prova: per ogni utente, le sue interazioni più recenti (il 20% delle interazioni di ciascun utente)

**La tua frase, in inglese:**

```
Compare ItemKNN and Pop on MovieLens 100k by measuring MAP and nDCG on the top 10 results, holding out the most recent 20% of interactions per user for testing.

```

### A23

- dati: MovieLens 100k

- algoritmi: ItemKNN e EASE

- misure: nDCG sui primi 10 risultati, e RMSE

- dati di prova: interazioni scelte a caso, il 10% del totale

- tipo di dati: i voti vanno trattati come feedback implicito

**La tua frase, in inglese:**

```
Using MovieLens 100k as implicit feedback with a 10% random test split, evaluate ItemKNN and EASE on both RMSE and top-10 nDCG.

```

### A08

- dati: MovieLens 100k

- algoritmi: Pop e EASE

- misura: nDCG, sui primi 10 risultati

- dati di prova: cold start sugli utenti, cioè il 10% degli utenti viene tenuto fuori per intero

**La tua frase, in inglese:**

```
Run a user cold-start experiment on MovieLens 100k holding out 10% of users entirely, comparing Pop and EASE on top-10 nDCG.

```

### A19

- dati: MovieLens 100k

- algoritmi: ItemKNN e EASE

- misura: nDCG, sui primi 10 risultati

- **non dire** come dividere i dati tra addestramento e prova

**La tua frase, in inglese:**

```
Please compare ItemKNN and EASE on MovieLens 100k using nDCG on the top 10 results.

```

### A11

- dati: MovieLens 1M

- algoritmi: UserKNN e ItemKNN

- misura: nDCG, sui primi 20 risultati

- dati di prova: interazioni scelte a caso, il 25% del totale

- filtro sui dati: tieni solo gli utenti con almeno 20 voti

**La tua frase, in inglese:**

```
Filter MovieLens 1M to users with 20 or more ratings, then run UserKNN and ItemKNN on a 25% random test split and report nDCG on the top 20 items.

```

### A24

- dati: MovieLens 100k

- algoritmi: ItemKNN e il baseline Random (raccomandazioni a caso)

- misura: nDCG, sui primi 10 risultati

- dati di prova: interazioni scelte a caso, il 10% del totale

**La tua frase, in inglese:**

```
Test ItemKNN and the Random baseline on MovieLens 100k with a 10% random test set and compute nDCG on the top 10 recommendations.

```

### A13

- dati: MovieLens 100k

- algoritmi: LightGCN e EASE

- misura: nDCG, sui primi 20 risultati

- dati di prova: interazioni scelte a caso, il 20% del totale

- **non dare** iperparametri

**La tua frase, in inglese:**

```
Compare LightGCN and EASE on MovieLens 100k using a 20% random test split and measure nDCG on the top 20 results.

```

### A06

- dati: MovieLens 100k

- algoritmi: EASE e BPR

- misure: Precision e Recall, sui primi 10 risultati

- dati di prova: interazioni scelte a caso, il 10% del totale

- filtro sui dati: 5-core (tieni solo utenti e item con almeno 5 interazioni, ripetendo finché vale per tutti)

**La tua frase, in inglese:**

```
Apply 5-core filtering to MovieLens 100k so all users and items have at least 5 interactions, then evaluate EASE and BPR on top-10 Precision and Recall using a 10% random test split.

```

### A20

- dati: MovieLens 100k

- algoritmi: ItemKNN, UserKNN e EASE

- misure: nDCG e Recall, sui primi 10 risultati

- dati di prova: interazioni scelte a caso, il 15% del totale

- valutazione: classifica su tutti gli item del catalogo, senza campionare

- tempo massimo: 20 minuti

**La tua frase, in inglese:**

```
Evaluate ItemKNN, UserKNN, and EASE on MovieLens 100k with a 15% random test split and full-catalog ranking without sampling, measuring top-10 nDCG and Recall within a 20-minute limit.

```

### A17

- **non dire** su quali dati

- algoritmi: BPR e Pop

- misura: Recall, sui primi 10 risultati

- dati di prova: interazioni scelte a caso, il 10% del totale

**La tua frase, in inglese:**

```
Run BPR and Pop with 10% of interactions randomly chosen for testing and measure Recall on the top 10 results.

```

### A22

- dati: MovieLens 100k

- algoritmo: EASE, da solo

- misure: Precision e Recall, sui primi 5 risultati

- dati di prova: per ogni utente, le sue interazioni più recenti (il 10% delle interazioni di ciascun utente)

**La tua frase, in inglese:**

```
Test EASE alone on MovieLens 100k using each user's most recent 10% of interactions as test data, reporting Precision and Recall on the top 5 results.

```

### A15

- dati: MovieLens 1M

- algoritmi: MambaRec e ItemKNN

- misura: nDCG, sui primi 10 risultati

- dati di prova: per ogni utente, le sue interazioni più recenti (il 10% delle interazioni di ciascun utente)

**La tua frase, in inglese:**

```
On MovieLens 1M, compare MambaRec and ItemKNN by measuring top-10 nDCG on the latest 10% of each user's interactions.

```

### A04

- dati: MovieLens 1M

- algoritmi: ItemKNN e EASE

- misura: HitRate, sui primi 5 e sui primi 10 risultati

- dati di prova: interazioni scelte a caso, il 10% del totale

- valutazione: contro 49 item negativi campionati per ogni utente

**La tua frase, in inglese:**

```
Run ItemKNN and EASE on MovieLens 1M with a 10% random test split and compute HitRate on the top 5 and top 10 results against 49 sampled negative items per user.

```

## Richieste libere

Scrivi 3 esperimenti che chiederesti tu, su **MovieLens 100k** o **MovieLens 1M**, con le informazioni che preferisci.
Sotto ogni frase compila "Cosa intendevi": **solo per le cose che hai scritto nella frase**. Lascia vuoto il resto.
Valori ammessi:

| campo | cosa scrivere | 
| ----- | ----- | 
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

### L1

**La tua frase, in inglese:**

```
Compare BPR and Pop on MovieLens 100k keeping ratings as explicit feedback, measuring MAP@5 and MAP@10 in a random leave-one-out split with 5 different seeds.

```

**Cosa intendevi:**

- dataset: `ml-100k`

- algoritmi: `BPR;Pop`

- misure: `MAP`

- cutoff: `5;10`

- divisione: `leave_one_out_casuale`

- test_pct:

- validazione_pct:

- valutazione:

- negativi:

- filtri:

- feedback: `esplicito`

- ripetizioni: `5`

- tempo_massimo_secondi:

### L2

**La tua frase, in inglese:**

```
Evaluate EASE and UserKNN on MovieLens 1M with at least 15 ratings per user and 10 per item, reporting Recall@20 on a 15% random test set with full-catalog ranking and a 10-minute timeout.

```

**Cosa intendevi:**

- dataset: `ml-1m`

- algoritmi: `EASE;UserKNN`

- misure: `Recall`

- cutoff: `20`

- divisione: `casuale`

- test_pct: `15`

- validazione_pct:

- valutazione: `tutti_gli_item`

- negativi:

- filtri: `utenti_min=15;item_min=10`

- feedback:

- ripetizioni:

- tempo_massimo_secondi: `600`

### L3

**La tua frase, in inglese:**

```
Run ItemKNN and EASE on MovieLens 100k in an item cold-start setting holding out 15% of items, measuring nDCG@10 and Precision@10 against 50 sampled negative items per user.

```

**Cosa intendevi:**

- dataset: `ml-100k`

- algoritmi: `ItemKNN;EASE`

- misure: `nDCG;Precision`

- cutoff: `10`

- divisione: `cold_start_item`

- test_pct: `15`

- validazione_pct:

- valutazione: `negativi_campionati`

- negativi: `50`

- filtri:

- feedback:

- ripetizioni:

- tempo_massimo_secondi:

Fine. Grazie! Rimanda questo file, compilato, come unico file `.md` a chi te l'ha inviato.