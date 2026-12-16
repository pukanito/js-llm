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

# Écht training: backpropagation + optimizer (SGD/Adam) over het corpus (~25 min);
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
> backpropagation + optimizer (SGD of Adam) over het corpus, met als doel
> *next-token prediction*.
> Je ziet de cross-entropy loss dalen van ~6.70 naar ~5.55 (run 4; de
> training stopte via early stopping rond epoch 23, beste model: epoch 8)
> en de embeddings, het outputlaag-gewicht
> (W, b) én de attention-gewichten (Wq, Wk, Wv) end-to-end worden aangepast. Het resultaat wordt opgeslagen in
> `models/trainedModel.json` (gitignore'd).
>
> `npm start` toont de *forward pass*: bestaat dat bestand, dan gebruikt de
> pipeline het **getrainde model** (vocabulaire, embeddings, W, b en
> attention-gewichten uit JSON). Bestaat het niet, dan valt alles terug op
> willekeurige gewichten (structurele demo — het model leert dan nog niet).
> De loss-meting is in beide modi next-token cross-entropy — dezelfde schaal
> als tijdens training — dus met het geladen model zie je de gepoold
> testtekst-loss (7 onziene teksten) rond ~5.72 (getraind), tegen ~6.70
> (willekeurig, ≈ ln(vocabulaire)). De ~5.55 uit de trainingsrun is de
> *corpus*-loss, een andere meting dan die op de testteksten.

## 🎓 Training (backpropagation + optimizer)

`src/train.js` draait de volledige leer-lus:

1. **Vooruit** — per epoch: tokens → embeddings → attention (X + O) → logits →
   softmax → loss.
2. **Terug** — `Backpropagation.js` rekent de gradiënten: dW, db, de
   attention-gradiënten dWq/dWk/dWv en de foutstroom dX die terugvloeit naar de
   embeddings.
3. **Stap** — `optimizer/SGD.js` (θ ← θ − lr · ∇θ) of `optimizer/Adam.js`
   (adaptieve stapgrootte per parameter) voor embeddings, W, b én de
   attention-gewichten.

Details:

- **Trainingsdoel:** next-token prediction — op positie i voorspelt het model
  het token tᵢ₊₁ (targets 1 opgeschoven).
- **Mini-batches + Adam:** per epoch wordt het trainingscorpus in groepen van
  `batchSize` segmenten verdeeld; per groep wordt één optimizer-stap gezet
  (Adam, of SGD bij `optimizer: "sgd"`). `batchSize: 0` = full-batch (oud
  gedrag). Per epoch wordt ook een **validatie-split** geëvalueerd, zodat
  overfitting tijdens de training zichtbaar wordt.
- **Early stopping:** `earlyStoppingPatience` stopt de training zodra de
  validatie-loss een tijdje niet meer verbetert, en zet het beste model
  (snapshot van het beste epoch) terug.
- **Reproduceerbaar:** een vaste `seed` in `config/modelConfig.json` zorgt dat
  elke run exact dezelfde loss-curve geeft (gesedeerde RNG).
- **Evaluatie:** naast de trainingsloss wordt de loss op de *bevroren suite
  onziene testteksten* gerapporteerd: per tekst plus een gepoold
  (posities-gewogen) gemiddelde (`testTexts` in `data/corpus.json`).

## 📁 Projectstructuur (lichte DDD)

```
neural-js/
├── docs/
│   ├── GLOSSARY.md          ← Woordenboek: alle LLM-termen in gewone taal
│   └── LLM_Theory.md        ← Theoretische achtergrond (transformers, BPE, ...)
├── config/
│   └── modelConfig.json     ← Alle aanpasbare parameters (overzicht: docs/LLM_Theory.md)
├── data/
│   └── corpus.json          ← Trainingscorpus + bevroren testtekstensuite (testTexts)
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
│   │   │   ├── SGD.js           ← Parameter-updates: θ ← θ − lr·∇θ (stateless)
│   │   │   └── Adam.js          ← Adaptieve stapgrootte per parameter (met state)
│   │   └── math/
│   │       ├── Matrix.js        ← Lineaire algebra (puur)
│   │       ├── Softmax.js       ← Softmax (wiskunde, generiek)
│   │       └── random.js        ← Gesedeerde RNG (reproduceerbare runs)
│   ├── application/             ← 🎬 DE SPELMAN: use cases
│   │   ├── TrainingPipeline.js  ← Orkestrator van alle (forward-)stappen
│   │   └── TrainingLoop.js      ← De leer-lus: mini-batches, vooruit→terug→stap, validatie + early stopping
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
    │   ├── Adam.test.js         ← Sign-stap, bias-correctie, state-bewaring
    │   └── random.test.js
    ├── application/
    │   ├── TrainingPipeline.test.js
    │   └── TrainingLoop.test.js    ← E2E: loss daalt, validatie/early stopping, reproduceerbaarheid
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
   en zie wat er verandert (elke parameter in de config staat uitgelegd in
   `docs/LLM_Theory.md` onder "Hyperparameters").

## 🛠 Uitbreidingspad (om het "echt" te maken)

Het project is bewust simplistisch. Dit zijn natuurlijke vervolgstappen:

1. ~~Backpropagation + SGD~~ ✅ *gedaan:* `npm run train` (TrainingLoop.js).
2. ~~Self-attention laag~~ ✅ *gedaan:* single-head causale attention met
   residual (`Attention.js`); multi-head en LayerNorm blijven open.
3. ~~Groter corpus~~ ✅ *gedaan:* corpus ~3× (15,4 KB, 75 segmenten):
   Aethel-vervolgen + twee zelfstandige verhalen, plus een bevroren suite van
   7 onziene testteksten (`testTexts` in data/corpus.json).
4. **Niet-lineaire hidden laag** — de huidige head is puur lineair; een
   verborgen niet-lineaire laag (met LayerNorm en eventueel multi-head
   attention) maakt het model machtiger.
5. **Next-token generatie** — laat het model na training tekst genereren
   (greedy of met temperature-sampling). De getrainde artifacts
   (`model` + `embeddings`) worden al door `trainModel` teruggegeven.
6. ~~Learning-rate scheduling / mini-batches~~ ✅ *gedaan:* Adam-optimizer
   (adaptieve stapgrootte per parameter) + mini-batches + per-epoch
   validatie-split (zie "📉 De loss verder verlagen", stap B).

## 📉 De loss verder verlagen

Huidig niveau (run 4: Adam + mini-batches + early stopping + 3× corpus; seed 42):
corpus-loss **5.55**, gepoold testtekst-loss **5.72**, beste validatie-loss
**6.26** (epoch 8). Het toevalsniveau is ln(813) ≈ **6.70** — het model zit
~1 nat onder toevalsniveau, maar de validatie-loss piekt al op epoch 8
(overfitting): early stopping stopte rond epoch 23. Er zit dus veel ruimte
omlaag — vooral via architectuur (stap C). Gerangschikt naar *impact × moeite*:

### A. Meer data — ✅ *gedaan:* corpus ~3× (run 4)
Het model leert geen patronen die er niet staan. Het corpus (was ~5,4 KB, één
verhaal) is nu ~15,4 KB / 75 segmenten: Aethel-vervolgen + twee zelfstandige
verhalen met gevarieerde zinsstructuren (dialoog, vragen, korte uitlatingen).
- *Resultaat:* relatief beter — 0,98 nat onder toevalsniveau vs 0,83 voor
  run 3 — maar de absolute gepoold test loss steeg van 5,07 → 5,72, omdat
  het vocabulaire van 365 → 813 tokens groeide en het toevalsniveau (ln(V))
  met 0,80 nat omhoog ging. Het data-plafold is nu bereikt; het
  overfitting-signaal (validatie-piek op epoch 8) wijst op stap C.

*Run 3 vs. run 4 — dezelfde bevroren suite, corpus-config, optimizer en
seed; de enige variabele is de corpusgrootte:*

| | Run 3 (oud corpus) | Run 4 (3× corpus) |
|---|---|---|
| Corpus | ~5,4 KB / 26 segmenten | ~15,4 KB / 75 segmenten |
| Vocabulaire | 365 tokens | 813 tokens |
| Toevalsniveau ln(V) | ≈ 5,90 | ≈ 6,70 |
| Gepoold test-loss | **5,07** | **5,72** |
| Onder toevalsniveau | 0,83 nat | 0,98 nat |
| Beste validatie-epoch | 18 | 8 |

*Waarom hielp 3× data minder dan verwacht?*
- **De meetlat groeide mee:** 2,2× meer output-klassen tillen het
  toevalsniveau met ≈ 0,80 nat — dat effect verklaart vrijwel de hele
  stijging in absolute test-loss.
- **Minder tekst per token:** van de 813 tokens komen veel maar een paar
  keer voor in het corpus; zeldzame tokens leert het model niet betrouwbaar.
- **Overfitting versnelde:** de validatie-piek lag op epoch 8 (vs. epoch 18
  in run 3) — het model memoriseerde de grotere corpus sneller dan het
  generaliseerde.
- **Capaciteitsplafond:** de head is puur lineair; zonder meer
  modelcapaciteit kan extra data geen extra patronen dragen (zie stap C).

### B. Optimizer — ✅ *gedaan:* Adam + mini-batches + validatie-split
De training draaide oorspronkelijk **full-batch**: één gewichtsupdate *per epoch*
(200 updates totaal) — structureel te weinig. Nu ingevoerd:
- **Mini-batches** (`batchSize: 8`): per epoch in ~3 batches → 3× meer updates;
  `batchSize: 0` blijft full-batch (oud gedrag, backwards compatibel).
- **Adam-optimizer** (`optimizer: "adam"`, `Adam.js`): per parameter een
  exponentieel gemiddelde van de gradiënt én haar kwadraten → adaptieve
  stapgrootte; snellere en stabielere convergentie dan plat SGD.
- **Validatie-split** (`validationSplit: 0.1`): per epoch een only-forward
  meting op onzichtbare segmenten, zodat overfitting tijdens de training
  zichtbaar wordt (corpus-loss daalt terwijl validatie-loss stijgt).

*Resultaat (B + D samen; run 3, oud corpus van 26 segmenten):* corpus-loss
**4.87**, testtekst-loss **5.31**, beste validatie-loss **5.56** (epoch 18;
early stopping stopte rond epoch 33 en zette dat model terug). Vóór B:
4.83 / 5.70 — full-batch SGD, lr 0.5, zonder validatie-split. De corpus-loss
is nagenoeg gelijk, maar de testtekst-loss is **0.39 lager**: het model
generaliseert meetbaar beter.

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
- ~~**Early stopping** op validatie-loss~~ ✅ *gedaan:* `earlyStoppingPatience`
  stopt de training zodra de validatie-loss een tijdje niet meer verbetert
  en zet het beste model (snapshot van het beste epoch) terug — de partner
  van de validatie-split uit B.

### Aanbevolen volgorde
1. ~~**B** (mini-batches)~~ ✅ *gedaan* — plus **D** (early stopping):
   code-inspanning was bescheiden; de validatie-split maakte overfitting
   zichtbaar en early stopping lost het op.
2. ~~**A** (corpus)~~ ✅ *gedaan* — data is het uiteindelijke plafond: het
   corpus is ~3× groter (run 4).
3. **C** (hidden laag + LayerNorm) — de volgende stap: het overfitting-signaal
   uit A (validatie-piek op epoch 8) zegt dat het model meer *capaciteit met
   regulatie* nodig heeft om de grotere dataset te benutten. Het ontwerp staat
   uitgewerkt (pre-LN-blok: LN → attention → residual → LN → W₁ → GELU → W₂ →
   residual → head; `dHidden: 128`; artifact-versie 3) — de implementatie is
   de eerstvolgende geplande stap en wacht op groen licht.

De verwachting is deels uitgekomen: B + D leverde (run 3, oud corpus)
corpus-loss 4.87 en testtekst-loss 5.31 — significant beter dan vóór B.
A (run 4) leverde het data-plafond, maar liet de absolute loss *stijgen*
omdat het vocabulaire 2,2× groter werd (hoger toevalsniveau) — en onthulde
snelle overfitting. A + B + C samen → haalbaar richting 2.5–3.5, mits C de
capaciteitskloof oplost.

> ⚠️ **Les uit het experiment:** 300 epochs (i.p.v. 200) liet de corpus-loss
> dalen (4.83 → 4.63) maar de testtekst-loss *stijgen* (5.70 → 6.03, erger
> dan toevalsniveau): het model memoriseerde het corpus in plaats van te generaliseren.
> Meer epochs ≠ beter model — alleen de loss op **ongezien** tekst telt
> (vandaar nu de validatie-split + early stopping).

## 📄 Licentie

MIT