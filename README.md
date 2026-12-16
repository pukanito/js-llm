# neural-js

Een onderwijsgericht proof-of-concept van een klein taalmodel (LLM) in puur
JavaScript — zonder externe dependencies. Getoond in zeven heldere stappen,
met commentaar dat ook voor studenten zonder LLM-kennis leesbaar is.

## 🚀 Snel starten

```bash
# Node-versie controleren (project gebruikt ES-modules)
node --version          # >= 18 aanbevolen; zie .nvmrc

# Pipeline draaien
npm start               # of: node src/index.js

# Tests draaien
npm test                # of: node --test tests/
```

Er zijn geen dependencies, dus `npm install` is niet nodig.

## 🧭 Wat doet dit project?

De pipeline (`src/index.js`) doorloopt zeven stappen, die je ook terugvindt in
de losse bestanden:

| Stap | Wat gebeurt er | Bestand |
|------|----------------|---------|
| 1 | Tekst → tokens (BPE-tokenizer leert uit een corpus) | `Tokenizer.js` |
| 2 | Tokens → vectoren (embeddings, 64 dimensies) | `EmbeddingManager.js` |
| 3 | Posities → sinusgolfvectoren | `PositionalEncoder.js` |
| 4 | Embedding + positie-vector optellen → input X | `MathUtils.js` (`addVectors`) |
| 5 | X → ruwe scores (logits) via matrixvermenigvuldiging | `Model.js` |
| 6 | Scores → waarschijnlijkheden (softmax) | `MathUtils.js` |
| 7 | Beoordeling: cross-entropy loss | `MathUtils.js` |

> ⚠️ **Belangrijk om te weten:** dit is een *simulatie* van de forward pass.
> De gewichten en embeddings zijn willekeurig — het model **leert nog niet**
> (geen backpropagation). Het toont alleen de structuur van hoe een transformer
> tekst verwerkt. Wil je echte training? Zie "Uitbreidingspad" hieronder.

## 📁 Projectstructuur

```
neural-js/
├── GLOSSARY.md          ← Woordenboek: alle LLM-termen in gewone taal
├── LLM_Theory.md        ← Theoretische achtergrond (transformers, BPE, ...)
├── README.md            ← Dit bestand
├── package.json         ← Scripts: start, test
├── .nvmrc               ← Node-versie (26)
└── src/
    ├── index.js             ← Orkestrator: draait de volledige pipeline
    ├── Tokenizer.js         ← Stap 1: BPE-tokenisatie
    ├── EmbeddingManager.js  ← Stap 2: token → embedding-vector
    ├── PositionalEncoder.js ← Stap 3: positie-encoding (sinusgolven)
    ├── Model.js             ← Stap 4-6: forward pass (logits + softmax)
    └── MathUtils.js         ← Wiskundige bouwstenen (matrix, softmax, loss)
└── tests/
    ├── MathUtils.test.js
    ├── Tokenizer.test.js
    └── PositionalEncoder.test.js
```

## 📚 Leerpad voor studenten

1. **Lees `GLOSSARY.md`** — kort en kruidig, alle termen uitgelegd.
2. **Draai `npm start`** — bekijk de output stap voor stap.
3. **Lees `LLM_Theory.md`** — de diepere theorie erbij.
4. **Wandel de code na** — elk bronbestand heeft een kopje met "wat" en "waarom",
   en de commentaar verwijst naar de glossary.
5. **Draai `npm test`** — bekijk wat er geverifieerd wordt; schrijf zelf een test.
6. **Experimenteer** — pas `D_MODEL`, het corpus of de testtekst aan in
   `src/index.js` en zie wat er verandert.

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
