# Scrivere richieste per un assistente di esperimenti

**Il tuo codice:** ____ *(lo scrive chi ti manda il file; non mettere il tuo nome)*

Grazie per l'aiuto. Ti chiediamo circa **40 minuti**.

## Cosa devi fare

Ognuno dei 20 scenari qui sotto descrive un esperimento su sistemi di raccomandazione (algoritmi che suggeriscono film).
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

### B12

- dati: MovieLens 100k
- algoritmo: BPR, da solo
- misura: nDCG, sui primi 10 risultati
- dati di prova: interazioni scelte a caso, il 15% del totale
- ripetizioni: 3, con seed diversi
- tempo massimo: 45 minuti

**La tua frase, in inglese:**

```text

```

### B17

- dati: MovieLens 100k
- algoritmi: UserKNN e EASE
- **non dire** quale misura usare
- dati di prova: per ogni utente, le sue interazioni più recenti (il 10% delle interazioni di ciascun utente)

**La tua frase, in inglese:**

```text

```

### B02

- dati: MovieLens 1M
- algoritmo: EASE, da solo
- misure: nDCG e HitRate, sui primi 20 risultati
- dati di prova: interazioni scelte a caso, il 20% del totale
- valutazione: classifica su tutti gli item del catalogo, senza campionare

**La tua frase, in inglese:**

```text

```

### B16

- dati: MovieLens 1M
- algoritmi: ItemKNN e UserKNN
- misura: nDCG, sui primi 10 risultati
- dati di prova: cold start sugli item, cioè il 15% dei film viene tenuto fuori per intero

**La tua frase, in inglese:**

```text

```

### B08

- dati: MovieLens 100k
- algoritmi: EASE e UserKNN
- misura: nDCG, sui primi 10 risultati
- dati di prova: interazioni scelte a caso, il 10% del totale
- filtro sui dati: tieni solo i film con almeno 10 voti

**La tua frase, in inglese:**

```text

```

### B05

- dati: MovieLens 1M
- algoritmi: UserKNN e EASE
- misura: nDCG, sui primi 10 risultati
- dati di prova: per ogni utente si tiene fuori una sola interazione, scelta a caso

**La tua frase, in inglese:**

```text

```

### B19

- dati: MovieLens 1M
- algoritmi: BPR e EASE
- misura: nDCG, sui primi 10 risultati
- **non dire** come dividere i dati tra addestramento e prova

**La tua frase, in inglese:**

```text

```

### B03

- dati: MovieLens 100k
- algoritmi: BPR e ItemKNN
- misura: MAP, sui primi 10 risultati
- dati di prova: interazioni scelte a caso, il 10% del totale
- ripetizioni: 4, con seed diversi
- tempo massimo: un'ora

**La tua frase, in inglese:**

```text

```

### B14

- dati: MovieLens 1M
- algoritmi: DiffuRec2 e EASE
- misura: Recall, sui primi 20 risultati
- dati di prova: interazioni scelte a caso, il 10% del totale

**La tua frase, in inglese:**

```text

```

### B10

- dati: MovieLens 100k
- algoritmi: ItemKNN e EASE
- misura: nDCG, sui primi 10 risultati
- dati di prova: interazioni scelte a caso, il 10% del totale
- filtro sui dati: usa solo i voti da 3 stelle in su
- tipo di dati: i voti rimasti vanno trattati come feedback implicito

**La tua frase, in inglese:**

```text

```

### B01

- dati: MovieLens 100k
- algoritmi: UserKNN e Pop
- misure: Precision e Recall, sui primi 5 risultati
- dati di prova: per ogni utente, le sue interazioni più recenti (il 15% delle interazioni di ciascun utente)

**La tua frase, in inglese:**

```text

```

### B20

- dati: MovieLens 100k
- algoritmi: ItemKNN e un secondo algoritmo (**non dire** quale)
- misura: nDCG, sui primi 10 risultati
- dati di prova: interazioni scelte a caso, il 10% del totale

**La tua frase, in inglese:**

```text

```

### B07

- dati: MovieLens 100k
- algoritmi: ItemKNN e BPR
- misura: HitRate, sui primi 10 risultati
- dati di prova: per ogni utente, le sue interazioni più recenti (il 10% delle interazioni di ciascun utente)
- dati di validazione: per ogni utente, il 10% delle interazioni che vengono subito prima

**La tua frase, in inglese:**

```text

```

### B15

- dati: MovieLens 100k
- algoritmi: EASE e ItemKNN
- misure: nDCG sui primi 10 risultati, e MAE
- dati di prova: interazioni scelte a caso, il 10% del totale
- tipo di dati: i voti vanno trattati come feedback implicito

**La tua frase, in inglese:**

```text

```

### B11

- dati: MovieLens 100k
- algoritmi: Pop e EASE
- misura: Recall, sui primi 20 risultati
- dati di prova: cold start sugli utenti, cioè il 20% degli utenti viene tenuto fuori per intero
- valutazione: classifica su tutti gli item del catalogo, senza campionare

**La tua frase, in inglese:**

```text

```

### B04

- dati: MovieLens 100k
- algoritmi: ItemKNN e EASE
- misura: Recall, sui primi 10 e sui primi 50 risultati
- dati di prova: interazioni scelte a caso, il 10% del totale
- valutazione: contro 199 item negativi campionati per ogni utente

**La tua frase, in inglese:**

```text

```

### B18

- **non dire** su quali dati
- algoritmi: ItemKNN e Pop
- misura: MAP, sui primi 10 risultati
- dati di prova: interazioni scelte a caso, il 20% del totale

**La tua frase, in inglese:**

```text

```

### B06

- dati: MovieLens 100k
- algoritmi: Pop, Random e EASE
- misura: nDCG, sui primi 10 risultati
- dati di prova: interazioni scelte a caso, il 25% del totale

**La tua frase, in inglese:**

```text

```

### B13

- dati: MovieLens 100k
- algoritmi: NeuMF e ItemKNN
- misura: nDCG, sui primi 10 risultati
- dati di prova: interazioni scelte a caso, il 10% del totale
- **non dare** iperparametri

**La tua frase, in inglese:**

```text

```

### B09

- dati: MovieLens 1M
- algoritmi: ItemKNN e EASE
- misura: MRR, sui primi 5 e sui primi 10 risultati
- dati di prova: interazioni scelte a caso, il 10% del totale
- filtro sui dati: 10-core (tieni solo utenti e item con almeno 10 interazioni, ripetendo finché vale per tutti)

**La tua frase, in inglese:**

```text

```

---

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

### L1

**La tua frase, in inglese:**

```text

```

**Cosa intendevi:**

- dataset: 
- algoritmi: 
- misure: 
- cutoff: 
- divisione: 
- test_pct: 
- validazione_pct: 
- valutazione: 
- negativi: 
- filtri: 
- feedback: 
- ripetizioni: 
- tempo_massimo_secondi: 

### L2

**La tua frase, in inglese:**

```text

```

**Cosa intendevi:**

- dataset: 
- algoritmi: 
- misure: 
- cutoff: 
- divisione: 
- test_pct: 
- validazione_pct: 
- valutazione: 
- negativi: 
- filtri: 
- feedback: 
- ripetizioni: 
- tempo_massimo_secondi: 

### L3

**La tua frase, in inglese:**

```text

```

**Cosa intendevi:**

- dataset: 
- algoritmi: 
- misure: 
- cutoff: 
- divisione: 
- test_pct: 
- validazione_pct: 
- valutazione: 
- negativi: 
- filtri: 
- feedback: 
- ripetizioni: 
- tempo_massimo_secondi: 

---

Fine. Grazie! Rimanda questo file, compilato, come unico file `.md` a chi te l'ha inviato.
