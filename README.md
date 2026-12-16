# neural-js

Een onderwijsgericht proof-of-concept van een klein taalmodel (LLM) in puur
JavaScript — zonder externe dependencies. Getoond in zeven heldere stappen,
met commentaar dat ook voor studenten zonder LLM-kennis leesbaar is.

## 🚀 Snel starten

```bash
# Node-versie controleren (project gebruikt ES-modules)
node --version          # >= 18 aanbevolen; zie .nvmrc

# Pipeline draaien (forward pass — gebruikt het getrainde model als dat bestaat)
npm start               # of: node src/main.js

# Écht training: backpropagation + SGD over het corpus (~7 s);
# het getrainde model wordt opgeslagen in models/trainedModel.json
npm run train           # of: node src/train.js

# Tests draaien
npm test                # of: node --test tests/
```

Er zijn geen dependencies, dus `npm install` is niet nodig.

## 🧭 Wat doet dit project?

De pipeline doorloopt zeven stappen, die je terugvindt in de domein-laag:

| Stap | Wat gebeurt er | Bestand |
|------|----------------|---------|
| 1 | Tekst → tokens (BPE-tokenizer leert uit een corpus) | `domain/tokenizer/BpeTokenizer.js` |
| 2 | Tokens → vectoren (embeddings, 64 dimensies) | `domain/model/Embedding.js` |
| 3 | Posities → sinusgolfvectoren | `domain/model/PositionalEncoder.js` |
| 4 | Embedding + positie-vector optellen → input X | `domain/model/InputTensor.js` |
| 5 | X → ruwe scores (logits) via matrixvermenigvuldiging | `domain/model/LLMModel.js` |
| 6 | Scores → waarschijnlijkheden (softmax) | `domain/math/Softmax.js` |
| 7 | Beoordeling: cross-entropy loss op next-token-doel | `domain/model/Loss.js` |

> ℹ️ **Twee modi:** `npm run train` voert de volledige **leer-lus** uit:
> backpropagation + SGD over het corpus, met als doel *next-token prediction*.
> Je ziet de cross-entropy loss dalen van ~5.12 naar ~3.61 en de embeddings én
> het outputlaag-gewicht (W, b) end-to-end worden aangepast. Het resultaat
> wordt opgeslagen in `models/trainedModel.json` (gitignore'd).
>
> `npm start` toont de *forward pass*: bestaat dat bestand, dan gebruikt de
> pipeline het **getrainde model** (vocabulaire, embeddings, W en b uit JSON).
> Bestaat het niet, dan valt alles terug op willekeurige gewichten (structurele
> demo — het model leert dan nog niet). De loss-meting is in beide modi
> next-token cross-entropy — dezelfde schaal als tijdens training — dus met
> het geladen model zie je de testtekst-loss dalen van ~5.1 (willekeurig)
> naar ~4.8 (getraind). De ~3.6 uit de trainingsrun is de *corpus*-loss,
> een andere (lagere) meting dan die op de testtekst.

## 🎓 Training (backpropagation + SGD)

`src/train.js` draait de volledige leer-lus:

1. **Vooruit** — per epoch: tokens → embeddings → logits → softmax → loss.
2. **Terug** — `Backpropagation.js` rekent de gradiënten: dW, db en de
   foutstroom dX die terugvloeit naar de embeddings.
3. **Stap** — `optimizer/SGD.js`: θ ← θ − lr · ∇θ voor embeddings, W én b.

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
│   │   │   ├── LLMModel.js      ← Stap 4-6: forward pass
│   │   │   ├── Loss.js          ← Stap 7: cross-entropy (ML-concept)
│   │   │   └── Backpropagation.js ← Gradiënten dW, db, dX (backprop)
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
   gradient-check in `Backpropagation.test.js`); schrijf zelf een test.
7. **Experimenteer** — pas `config/modelConfig.json` of `data/corpus.json` aan
   en zie wat er verandert.

## 🛠 Uitbreidingspad (om het "echt" te maken)

Het project is bewust simplistisch. Dit zijn natuurlijke vervolgstappen:

1. ~~Backpropagation + SGD~~ ✅ *gedaan:* `npm run train` (TrainingLoop.js).
2. **Next-token generatie** — laat het model na training tekst genereren
   (greedy of met temperature-sampling). De getrainde artifacts
   (`model` + `embeddings`) worden al door `trainModel` teruggegeven.
3. **Self-attention laag** — de echte kern van transformers.
4. **Groter corpus** — het model presteert zichtbaar beter op meer tekst.
5. **Learning-rate scheduling / mini-batches** — de training verder versnellen.

## 📄 Licentie

MIT