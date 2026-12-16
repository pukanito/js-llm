# neural-js

Een onderwijsgericht proof-of-concept van een klein taalmodel (LLM) in puur
JavaScript — zonder externe dependencies. Getoond in zeven heldere stappen,
met commentaar dat ook voor studenten zonder LLM-kennis leesbaar is.

## 🚀 Snel starten

```bash
# Node-versie controleren (project gebruikt ES-modules)
node --version          # >= 18 aanbevolen; zie .nvmrc

# Pipeline draaien
npm start               # of: node src/main.js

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
| 4 | Embedding + positie-vector optellen → input X | `domain/math/Matrix.js` (`addVectors`) |
| 5 | X → ruwe scores (logits) via matrixvermenigvuldiging | `domain/model/LLMModel.js` |
| 6 | Scores → waarschijnlijkheden (softmax) | `domain/math/Softmax.js` |
| 7 | Beoordeling: cross-entropy loss | `domain/model/Loss.js` |

> ⚠️ **Belangrijk om te weten:** dit is een *simulatie* van de forward pass.
> De gewichten en embeddings zijn willekeurig — het model **leert nog niet**
> (geen backpropagation). Het toont alleen de structuur van hoe een transformer
> tekst verwerkt. Wil je echte training? Zie "Uitbreidingspad" hieronder.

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
├── src/
│   ├── main.js                  ← Dun entrypoint: laadt config/data, start run
│   ├── domain/                  ← 🧠 HET DENKEN: pure logica, geen IO
│   │   ├── tokenizer/
│   │   │   ├── BpeTokenizer.js  ← Stap 1: BPE-tokenisatie
│   │   │   └── Vocabulary.js    ← Vocabulaire als domeinobject
│   │   ├── model/
│   │   │   ├── Embedding.js     ← Stap 2: token → embedding-vector
│   │   │   ├── PositionalEncoder.js ← Stap 3: positie-encoding
│   │   │   ├── LLMModel.js      ← Stap 4-6: forward pass
│   │   │   └── Loss.js          ← Stap 7: cross-entropy (ML-concept)
│   │   └── math/
│   │       ├── Matrix.js        ← Lineaire algebra (puur)
│   │       └── Softmax.js       ← Softmax (wiskunde, generiek)
│   ├── application/             ← 🎬 DE SPELMAN: use cases
│   │   └── TrainingPipeline.js  ← Orkestrator van alle stappen
│   └── presentation/            ← 🖥️ DE ETALAGE: output
│       └── ReportPrinter.js     ← Console-uitvoer
└── tests/
    ├── domain/
    │   ├── BpeTokenizer.test.js
    │   ├── PositionalEncoder.test.js
    │   └── Matrix.test.js
    └── application/
        └── TrainingPipeline.test.js
```

## 📚 Leerpad voor studenten

1. **Lees `docs/GLOSSARY.md`** — kort en kruidig, alle termen uitgelegd.
2. **Draai `npm start`** — bekijk de output stap voor stap.
3. **Lees `docs/LLM_Theory.md`** — de diepere theorie erbij.
4. **Wandel de code na** — begin bij `src/domain/` (de theorie), kijk daarna
   naar `src/application/` (het plan) en `src/presentation/` (de output).
5. **Draai `npm test`** — bekijk wat er geverifieerd wordt; schrijf zelf een test.
6. **Experimenteer** — pas `config/modelConfig.json` of `data/corpus.json` aan
   en zie wat er verandert.

## 🛠 Uitbreidingspad (om het "echt" te maken)

Het project is bewust simplistisch. Dit zijn natuurlijke vervolgstappen:

1. **Backpropagation + SGD** — laat zien dat de loss daalt over epochs.
   Het grote "aha-moment" van neuraal netwerken.
2. **Next-token generatie** — laat het model na training tekst genereren
   (greedy of met temperature-sampling).
3. **Self-attention laag** — de echte kern van transformers.
4. **Groter corpus** — het model presteert zichtbaar beter op meer tekst.

## 📄 Licentie

MIT