# neural-js

Een onderwijsgericht proof-of-concept van een klein taalmodel (LLM) in puur
JavaScript — zonder externe dependencies. Getoond in acht heldere stappen,
met commentaar dat ook voor studenten zonder LLM-kennis leesbaar is.

## 🚀 Snel starten

```bash
# Node-versie controleren (project gebruikt ES-modules)
node --version          # >= 18 aanbevolen; zie .nvmrc

# Pipeline draaien (forward pass — gebruikt het getrainde model als dat bestaat)
npm start               # of: node src/main.js

# Écht training: backpropagation + SGD over het corpus (~6 min);
# het getrainde model wordt opgeslagen in models/trainedModel.json
npm run train           # of: node src/train.js

# Tests draaien
npm test                # of: node --test tests/
```

Er zijn geen dependencies, dus `npm install` is niet nodig.

## 🧭 Wat doet dit project?

De pipeline doorloopt acht stappen, die je terugvindt in de domein-laag:

| Stap | Wat gebeurt er | Bestand |
|------|----------------|---------|
| 1 | Tekst → tokens (BPE-tokenizer leert uit een corpus) | `domain/tokenizer/BpeTokenizer.js` |
| 2 | Tokens → vectoren (embeddings, 64 dimensies) | `domain/model/Embedding.js` |
| 3 | Posities → sinusgolfvectoren | `domain/model/PositionalEncoder.js` |
| 4 | Embedding + positie-vector optellen → input X | `domain/model/InputTensor.js` |
| 5 | X → attention (Q/K/V, causaal masker) → residual X + O | `domain/model/Attention.js` |
| 6 | X_attn → ruwe scores (logits) via matrixvermenigvuldiging | `domain/model/LLMModel.js` |
| 7 | Scores → waarschijnlijkheden (softmax) | `domain/math/Softmax.js` |
| 8 | Beoordeling: cross-entropy loss op next-token-doel | `domain/model/Loss.js` |

> ℹ️ **Twee modi:** `npm run train` voert de volledige **leer-lus** uit:
> backpropagation + SGD over het corpus, met als doel *next-token prediction*.
> Je ziet de cross-entropy loss dalen van ~5.94 naar ~4.83 en de embeddings,
> het outputlaag-gewicht (W, b) én de attention-gewichten (Wq, Wk, Wv)
> end-to-end worden aangepast. Het resultaat wordt opgeslagen in
> `models/trainedModel.json` (gitignore'd).
>
> `npm start` toont de *forward pass*: bestaat dat bestand, dan gebruikt de
> pipeline het **getrainde model** (vocabulaire, embeddings, W, b en
> attention-gewichten uit JSON). Bestaat het niet, dan valt alles terug op
> willekeurige gewichten (structurele demo — het model leert dan nog niet).
> De loss-meting is in beide modi next-token cross-entropy — dezelfde schaal
> als tijdens training — dus met het geladen model zie je de testtekst-loss
> dalen van ~5.9 (willekeurig) naar ~5.70 (getraind). De ~4.83 uit de
> trainingsrun is de *corpus*-loss, een andere meting dan die op de testtekst.

## 🎓 Training (backpropagation + SGD)

`src/train.js` draait de volledige leer-lus:

1. **Vooruit** — per epoch: tokens → embeddings → attention (X + O) → logits →
   softmax → loss.
2. **Terug** — `Backpropagation.js` rekent de gradiënten: dW, db, de
   attention-gradiënten dWq/dWk/dWv en de foutstroom dX die terugvloeit naar de
   embeddings.
3. **Stap** — `optimizer/SGD.js`: θ ← θ − lr · ∇θ voor embeddings, W, b én de
   attention-gewichten.

Details:

- **Trainingsdoel:** next-token prediction — op positie i voorspelt het model
  het token tᵢ₊₁ (targets 1 opgeschoven).
- **Full-batch SGD:** per epoch tellen de gradiënten van álle segmenten op
  (gewogen naar hun lengte) en wordt één keer een stap gezet.
- **Reproduceerbaar:** een vaste `seed` in `config/modelConfig.json` zorgt dat
  elke run exact dezelfde loss-curve geeft (gesedeerde RNG).
- **Evaluatie:** naast de trainingsloss wordt de loss op een *ongeziene*
  testtekst gerapporteerd.

## 📁 Projectstructuur (lichte DDD)

```
neural-js/
├── docs/
│   ├── GLOSSARY.md          ← Woordenboek: alle LLM-termen in gewone taal
│   └── LLM_Theory.md        ← Theoretische achtergrond (transformers, BPE, ...)
├── config/
│   └── modelConfig.json     ← Hyperparameters (dModel, maxVocab, ...)
├── data/
│   └── corpus.json          ← Trainingscorpus + testtekst
├── models/
│   └── trainedModel.json    ← ⚙️ Gegenereerd door `npm run train` (gitignore'd)
├── src/
│   ├── main.js                  ← Dun entrypoint: laadt config/data, start run
│   ├── train.js                 ← Dun entrypoint: laadt config/data, start training
│   ├── domain/                  ← 🧠 HET DENKEN: pure logica, geen IO
│   │   ├── tokenizer/
│   │   │   ├── BpeTokenizer.js  ← Stap 1: BPE-tokenisatie
│   │   │   └── Vocabulary.js    ← Vocabulaire als domeinobject
│   │   ├── model/
│   │   │   ├── Embedding.js     ← Stap 2: token → embedding-vector
│   │   │   ├── PositionalEncoder.js ← Stap 3: positie-encoding
│   │   │   ├── InputTensor.js   ← Stap 4: X = E + PE (input-tensor)
│   │   │   ├── Attention.js     ← Stap 5: self-attention (Q/K/V, causaal masker)
│   │   │   ├── LLMModel.js      ← Stap 6-7: forward pass (output-head)
│   │   │   ├── Loss.js          ← Stap 8: cross-entropy (ML-concept)
│   │   │   └── Backpropagation.js ← Gradiënten dW, db, dX + dWq/dWk/dWv (backprop)
│   │   ├── optimizer/
│   │   │   └── SGD.js           ← Parameter-updates: θ ← θ − lr·∇θ
│   │   └── math/
│   │       ├── Matrix.js        ← Lineaire algebra (puur)
│   │       ├── Softmax.js       ← Softmax (wiskunde, generiek)
│   │       └── random.js        ← Gesedeerde RNG (reproduceerbare runs)
│   ├── application/             ← 🎬 DE SPELMAN: use cases
│   │   ├── TrainingPipeline.js  ← Orkestrator van alle (forward-)stappen
│   │   └── TrainingLoop.js      ← De leer-lus: epochs van vooruit→terug→stap
│   ├── presentation/            ← 🖥️ DE ETALAGE: output
│   │   └── ReportPrinter.js     ← Console-uitvoer + ASCII loss-grafiek
│   └── infrastructure/          ← 💾 PERSISTENTIE: JSON-artifacts
│       └── ModelRepository.js   ← Opslaan/laden van het getrainde model
└── tests/
    ├── domain/
    │   ├── BpeTokenizer.test.js
    │   ├── PositionalEncoder.test.js
    │   ├── InputTensor.test.js
    │   ├── Matrix.test.js
    │   ├── Attention.test.js       ← Causaal masker + numerieke gradient-check
    │   ├── Backpropagation.test.js ← Numerieke gradient-check (centrale differenties)
    │   ├── SGD.test.js
    │   └── random.test.js
    ├── application/
    │   ├── TrainingPipeline.test.js
    │   └── TrainingLoop.test.js    ← E2E: loss daalt + reproduceerbaarheid
    └── infrastructure/
        └── ModelRepository.test.js ← Round-trip: opslaan → laden + validatie
```

## 📚 Leerpad voor studenten

1. **Lees `docs/GLOSSARY.md`** — kort en kruidig, alle termen uitgelegd.
2. **Draai `npm start`** — bekijk de output stap voor stap (na `npm run train`:
   de pipeline toont het *getrainde* model in plaats van willekeurige gewichten).
3. **Lees `docs/LLM_Theory.md`** — de diepere theorie erbij.
4. **Wandel de code na** — begin bij `src/domain/` (de theorie), kijk daarna
   naar `src/application/` (het plan), `src/infrastructure/` (de persistentie)
   en `src/presentation/` (de output).
5. **Draai `npm run train`** — zie de loss-daling en de ASCII loss-curve;
   verander `learningRate` of `epochs` in de config en vergelijk.
6. **Draai `npm test`** — bekijk wat er geverifieerd wordt (o.a. de
   gradient-checks in `Backpropagation.test.js` en `Attention.test.js`);
   schrijf zelf een test.
7. **Experimenteer** — pas `config/modelConfig.json` of `data/corpus.json` aan
   en zie wat er verandert.

## 🛠 Uitbreidingspad (om het "echt" te maken)

Het project is bewust simplistisch. Dit zijn natuurlijke vervolgstappen:

1. ~~Backpropagation + SGD~~ ✅ *gedaan:* `npm run train` (TrainingLoop.js).
2. ~~Self-attention laag~~ ✅ *gedaan:* single-head causale attention met
   residual (`Attention.js`); multi-head en LayerNorm blijven open.
3. ~~Groter corpus~~ ✅ *gedaan:* het Aethel-verhaal is flink uitgebreid met
   terugkerende entiteiten (data/corpus.json).
4. **Niet-lineaire hidden laag** — de huidige head is puur lineair; een
   verborgen niet-lineaire laag (met LayerNorm en eventueel multi-head
   attention) maakt het model machtiger.
5. **Next-token generatie** — laat het model na training tekst genereren
   (greedy of met temperature-sampling). De getrainde artifacts
   (`model` + `embeddings`) worden al door `trainModel` teruggegeven.
6. **Learning-rate scheduling / mini-batches** — de training verder versnellen.

## 📉 De loss verder verlagen

Huidig niveau (200 epochs, seed 42): corpus-loss **4.83**, testtekst-loss
**5.70**. Het toevalsniveau is ln(365) ≈ **5.90** — het model is dus pas
weinig beter dan gokken, en de loss-curve plateaut rond epoch 100–150.
Er zit dus veel ruimte omlaag. Gerangschikt naar *impact × moeite*:

### A. Meer data — grootste effect, laagste risico
Het model leert geen patronen die er niet staan. Het corpus (~10 KB, één
verhaal) is klein voor een vocabulaire van 365 tokens.
- Breid het corpus uit of voeg **meerdere verhalen/domeinen** toe
  (gevarieerde zinsstructuren, dialoog, beschrijvingen).
- Beide losses dalen dan substantieel, *zonder* architectuur-wijziging.

### B. Optimizer — grootste "gratis" winst in deze codebase
Nu draait de training **full-batch**: één gewichtsupdate *per epoch*
(200 updates totaal). Dat is structureel te weinig.
- **Mini-batches**: snijd per epoch in 8–16 batches → 10–16× meer updates.
- **Learning-rate scheduling** (warmup + decay) of een **Adam-optimizer**
  (momentum + adaptieve stapgrootte) voor snellere convergentie.
- Voorwaarde: per epoch een **validatie-split** meten, zodat overfitting
  zichtbaar wordt (zie les hieronder).

### C. Architectuur — het uitgestelde "niet-lineaire" item
- **Niet-lineaire hidden laag** (ReLU/GELU): de huidige head is puur lineair
  en kan geen complexe interacties tussen tokens leren.
- **LayerNorm**: stabiliseert de training en maakt hogere lr's mogelijk.
- **Multi-head attention**: meerdere Q/K/V-sets = meerdere manieren om
  naar context te kijken.
- **Weight tying** (embeddings ↔ output-head delen): minder parameters,
  vaak sterker op een klein corpus.

### D. Fijnafstemming — kleiner effect
- `dModel` (64 → 128), `bpeMinimalMaxCount` en de vocabulairegrootte
  (kleiner vocab → lager basisniveau, want ln(V) daalt).
- **Early stopping** op validatie-loss.

### Aanbevolen volgorde
1. **B** (mini-batches) — code-inspanning bescheiden, grootste sprong per effort.
2. **A** (corpus) — data is het uiteindelijke plafond; kan parallel lopen.
3. **C** (hidden laag + LayerNorm) — extra capaciteit pas zinvol met
   voldoende data en een betere optimizer.

Realistische verwachting: B alleen → corpus-loss richting ~4,0–4,3;
A + B + C samen → haalbaar richting 2,5–3,5.

> ⚠️ **Les uit het experiment:** 300 epochs (i.p.v. 200) liet de corpus-loss
> dalen (4.83 → 4.63) maar de testtekst-loss *stijgen* (5.70 → 6.03, erger
> dan toevalsniveau): het model memoriseerde het corpus in plaats van te generaliseren.
> Meer epochs ≠ beter model — alleen de loss op **ongezien** tekst telt.

## 📄 Licentie

MIT