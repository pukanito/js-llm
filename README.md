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

# Écht training: backpropagation + optimizer (SGD/Adam) over het corpus (~1 uur
# met het huidige 35 KB-corpus; run 5 met 15 KB duurde ~25 min); het getrainde
# model wordt opgeslagen in models/trainedModel.json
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
| 5 | X → transformer-blok: LN₁ → attention (Q/K/V, causaal masker) → residual → LN₂ → feed-forward (W₁ → GELU → W₂) → residual → h₂ | `domain/model/TransformerBlock.js` |
| 6 | h₂ → ruwe scores (logits) via matrixvermenigvuldiging | `domain/model/LLMModel.js` |
| 7 | Scores → waarschijnlijkheden (softmax) | `domain/math/Softmax.js` |
| 8 | Beoordeling: cross-entropy loss op next-token-doel | `domain/model/Loss.js` |

> ℹ️ **Twee modi:** `npm run train` voert de volledige **leer-lus** uit:
> backpropagation + optimizer (SGD of Adam) over het corpus, met als doel
> *next-token prediction*.
> Je ziet de cross-entropy loss dalen van ~7.25 naar ~6.08 (run 7; de
> training stopte via early stopping rond epoch 33, beste model: epoch 8)
> en de embeddings, het outputlaag-gewicht
> (W, b), de attention-gewichten (Wq, Wk, Wv) én het transformer-blok
> (LN₁/LN₂ γ/β en feed-forward W₁/W₂) end-to-end worden aangepast. Het resultaat wordt opgeslagen in
> `models/trainedModel.json` (gitignore'd).
>
> `npm start` toont de *forward pass*: bestaat dat bestand, dan gebruikt de
> pipeline het **getrainde model** (vocabulaire, embeddings, W, b en het
> transformer-blok uit JSON). Bestaat het niet (of is het ouder dan versie 3),
> dan valt alles terug op willekeurige gewichten (structurele demo — het model
> leert dan nog niet).
> De loss-meting is in beide modi next-token cross-entropy — dezelfde schaal
> als tijdens training — dus met het geladen model zie je de gepoold
> testtekst-loss (26 onziene teksten, v2-suite) rond ~6.39–6.49 (getraind),
> tegen ~7.24 (willekeurig, ≈ ln(1401) — het run-7-vocabulaire komt hier
> natuurlijk uit; het run-6-vocabulaire zat aan de destijds afgekapt max).
> De ~6.08 uit de trainingsrun is de *corpus*-loss, een andere meting dan
> die op de testteksten.

## 🎓 Training (backpropagation + optimizer)

`src/train.js` draait de volledige leer-lus:

1. **Vooruit** — per epoch: tokens → embeddings → transformer-blok
   (LN₁ → attention → residual → LN₂ → feed-forward → residual) → logits →
   softmax → loss.
2. **Terug** — `Backpropagation.js` rekent de gradiënten: dW, db, de
   attention-gradiënten dWq/dWk/dWv, de feed-forward-gradiënten dW₁/dW₂ en
   de LayerNorm-gradiënten dγ₁/dβ₁/dγ₂/dβ₂, plus de foutstroom dX die terugvloeit
   naar de embeddings.
3. **Stap** — `optimizer/SGD.js` (θ ← θ − lr · ∇θ) of `optimizer/Adam.js`
   (adaptieve stapgrootte per parameter) voor embeddings, W, b én het volledige
   transformer-blok.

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
│   │   │   ├── LayerNorm.js     ← Stap 5: laagnormalisatie (γ/β per positie)
│   │   │   ├── Attention.js     ← Stap 5: self-attention (Q/K/V, causaal masker)
│   │   │   ├── FeedForward.js   ← Stap 5: niet-lineaire verborgen laag (GELU)
│   │   │   ├── TransformerBlock.js ← Stap 5: pre-LN-blok-orkestratie (stap C)
│   │   │   ├── LLMModel.js      ← Stap 6-7: forward pass (output-head)
│   │   │   ├── Loss.js          ← Stap 8: cross-entropy (ML-concept)
│   │   │   └── Backpropagation.js ← Gradiënten dW, db, dX + dWq/dWk/dWv + dW₁/dW₂ + dγ/dβ (backprop)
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
    │   ├── LayerNorm.test.js       ← Normalisatie-eigenschappen + gradient-check (dΓ/dβ/dX)
    │   ├── FeedForward.test.js     ← GELU-eigenschappen + gradient-check (dW₁/dW₂/dX)
    │   ├── TransformerBlock.test.js ← Blok-vorm, reproduceerbaarheid, causaliteit, identiteits-blok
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

## 🗺️ Roadmap: gedaan & nog te doen

Het project is bewust simplistisch — maar de weg van "willekeurige
gewichten" naar een klein werkend taalmodel is in duidelijke stappen
afgelegd. Deze roadmap bundelt dat hele verhaal: wat er al is gedaan (met
cijfers en lessen), waar we nu staan, en wat de volgende stappen zijn.
Vaste beperking: puur JS zonder GPU — één run duurt nu ~1 uur, dus elk
dieper model betekent langere runs.

### ✅ Gedaan — de stappen tot run 7

| Stap | Wat | Run | Resultaat |
|------|-----|-----|-----------|
| — | Backpropagation + SGD: de eerste werkende leer-lus (`TrainingLoop.js`) | 1–2 | Model leert end-to-end; optimizer later vervangen door Adam (B) |
| A. Data | Corpus ~5,4 KB → 15,4 KB (run 4) → 35,1 KB / 201 segmenten (run 6); bevroren testset v2: 7 + 19 = 26 teksten / 382 posities | 4, 6, 7 | Relatief beter generaliserend, maar het data-plafond is bereikt; de v2-testset is het stabiele meetinstrument |
| B. Optimizer | Adam + mini-batches + validatie-split + early stopping | 3 | Test-loss 5,70 → 5,31 (oud corpus): meetbaar beter generaliseren |
| C. Architectuur | Pre-LN transformer-blok: LayerNorm + niet-lineaire GELU feed-forward (`TransformerBlock.js`) | 5 | Capaciteit omhoog (corpus-loss 5,55 → 5,33), maar overwegend gebruikt voor memorisatie |
| D. Fijnafstemming | lr 0,001 → 0,0003, patience 15 → 25, `maxVocabSize` 1200 → 2000 (BPE komt natuurlijk uit op 1401) | 7 | Validatiepiek epoch 2 → 8; finale validatie weer ónder toevalsniveau |

Elke stap in detail — met de run-tabellen en lessen — staat in het
experimentenlog hieronder. Het enige open item uit het oude uitbreidingspad
(next-token generatie) staat onder fase C.

### 📊 Experimentenlog — waarom elke stap deed wat hij deed

#### A. Meer data — ✅ *gedaan:* corpus ~3× (run 4) + nogmaals 2,3× (run 6)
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

*Run 6 — corpus nogmaals vergroot (35,1 KB, 201 segmenten; dezelfde seed en
config als run 5):* de tokenizer raakte de `maxVocabSize`-max (813 → 1200
tokens; toevalsniveau ln(V) steeg van ≈ 6.70 naar ≈ 7.09). Met 2,3× meer data
per epoch (23 batches i.p.v. 9) en dezelfde lr bereikte het model zijn
validatiepiek vrijwel direct — **epoch 2** (run 5: epoch 5) — en early
stopping greep in rond epoch 17. Ten opzichte van het eigen toevalsniveau:
validatiepiek ~0,5 nat (run 5: ~0,4) en gepoold test-loss ~0,8 nat (run 5:
~0,9 — binnen de ruis van 7 korte testteksten). Lessen: (1) data is niet
langer de *enkel*-bindende beperking — hyperparameters (lr 0.001, patience 15)
en het vocabulaire-plafond zijn dat nu; (2) zonder regulatie versnelt meer
data alleen de memorisatie.

*Run 7 — de hyperparameters en het meetinstrument (lr 0,0003, patience 25,
`maxVocabSize` 2000 → BPE komt natuurlijk uit op 1401 tokens; testset v2: 7
bevroren + 19 nieuw = 26 teksten / 382 posities):* de lagere lr vertraagt de
memorisatie zo ver dat de validatiepiek van epoch 2 naar **epoch 8** verschuift
en de finale validatie-loss (7.07) ónder het eigen toevalsniveau blijft (run
6: 7.15, dáárboven). Op de gezamenlijke v2-testset: run 7 ~**0,85 nat** onder
eigen toevalsniveau vs ~0,73 voor het run-6-artifact (op validatie: ~0,45 vs
~0,50 — gemengd signaal, maar de 5× grotere testset is de betrouwbaardere
meting). Eén nuance: de kortste tekst ("Waar is mijn boek?", 5 posities)
blijft de slechtste (7.44 > 7.245 toevalsniveau) — door de v2-testset is dat
nu een zichtbare uitbijter i.p.v. onmeetbaar lawaai; zijn gewicht in het
gepoold gemiddelde is klein (5/382 posities). Lessen: (1) de v2-testset
maakte verschillen van ~0,1 nat meetbaar;
(2) de hyperparameters waren inderdaad bindend — het overfitting-plafond
verschoof van "te snelle piek" naar "restoverfitting", dus de volgende stap is
expliciete regulatie (dropout/weight decay) of een lr-schedule, niet nog meer
data of vocab.

*Run 6 vs. run 7 — dezelfde v2-testset (26 teksten / 382 posities), maar elk
met eigen vocabulaire en dus eigen toevalsniveau:*

| | Run 6 | Run 7 |
|---|---|---|
| Vocabulaire | 1200 (afgekapt door cap) | 1401 (natuurlijk, cap 2000) |
| Toevalsniveau ln(V) | ≈ 7,09 | ≈ 7,245 |
| lr / patience | 0,001 / 15 | 0,0003 / 25 |
| Initiële → finale corpus-loss | 6,99 → 5,57 | 7,245 → 6,08 |
| Beste validatie | 6,59 (epoch 2) | 6,80 (epoch 8) |
| Finale validatie | 7,15 — bóven toevalsniveau | 7,07 — ónder toevalsniveau |
| Gepoold test-loss (v2-suite) | 6,36 | 6,39 |
| Relatief: test onder eigen toevalsniveau | ~0,73 nat | **~0,85 nat** |
| Relatief: validatiepiek onder toevalsniveau | ~0,50 nat | ~0,45 nat |

De absolute test-loss van run 7 is iets *hoger* (6,39 vs 6,36) puur omdat zijn
vocabulaire 17% groter is (hoger basisniveau); *relatief* generaliseert het
run-7-model beter. De gemengde validatie (~0,50 vs ~0,45) valt binnen de ruis
en weegt minder zwaar dan de 5× grotere testset.

#### B. Optimizer — ✅ *gedaan:* Adam + mini-batches + validatie-split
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

#### C. Architectuur — ✅ *gedaan:* pre-LN transformer-blok (niet-lineaar + LayerNorm)
De head is niet langer puur lineair. Elk segment gaat nu door één
**pre-LN transformer-blok** (`TransformerBlock.js`):

```
x → LN₁ → attention (Q/K/V) → +x (residual) = h₁
  → LN₂ → W₁ → GELU → W₂ → +h₁ (residual) = h₂ → head (logits)
```

- **Niet-lineaire hidden laag** (`FeedForward.js`): `dModel → dHidden (128) →
  GELU → dModel`. GELU (in plaats van ReLU) is een *gladde* knie — elegante
  gradiënt overal, stabieler trainen. "Position-wise": elke positie apart
  verwerkt (de attention verzamelt context, de FFN verwerkt die).
- **LayerNorm** (`LayerNorm.js`, pre-LN): fixt vóór elke sublaag de schaal per
  positie-vector (γ=1/β=0 init, leerbaar). Het residual-pad blijft een schoon
  identiteitspad — de "Pre-LN" standaard (Xiong et al. 2020), trainbaarder met
  Adam dan post-LN.
- **Backpropagation** (`Backpropagation.js`): toegevoegd `computeFeedForwardGradients`
  (dW₁, dW₂) en `computeLayerNormGradients` (dγ, dβ), allebei met numerieke
  gradient-checks (`FeedForward.test.js`, `LayerNorm.test.js`).
- **Artifact versie 3** (`ModelRepository.js`): slaat `dHidden`, `layerNorm1/2`
  en `feedForward` op; v1/v2-artefacten worden met hertrain-hint geweigerd.

- *Resultaat (run 5: A + B + D + C; seed 42, dezelfde config als run 4):*
  corpus-loss **5.33** (run 4: 5.55 — het model *past* de corpus nu beter,
  meer capaciteit), maar de gepoold testtekst-loss bleef **~5.78** (run 4:
  5.72) en de validatie-piek kwam *vroeger* (epoch 5 i.p.v. 8). De extra
  capaciteit werd dus voornamelijk voor **memorisie** gebruikt, niet voor
  generalisatie — met het toen (kleine) corpus is de data weer de bindende
  beperking, niet de architectuur.
- **Multi-head attention** en **weight tying** blijven open (zie fase B
  hieronder).

#### D. Fijnafstemming — ✅ *gedeels:* lr/patience/vocab-cap (run 7); dModel open
- ~~**lr/patience/vocab-cap**~~ ✅ *gedaan (run 7):* lr 0,001 → 0,0003,
  patience 15 → 25 en `maxVocabSize` 1200 → 2000 (BPE komt natuurlijk uit op
  1401). Resultaat: validatiepiek epoch 2 → 8, finale validatie weer ónder
  toevalsniveau en ~0,12 nat relatieve winst op de v2-testset t.o.v. run 6.
- `dModel` (64 → 128) en `bpeMinimalMaxCount` blijven open (kleiner vocab →
  lager basisniveau, want ln(V) daalt).
- ~~**Early stopping** op validatie-loss~~ ✅ *gedaan:* `earlyStoppingPatience`
  stopt de training zodra de validatie-loss een tijdje niet meer verbetert
  en zet het beste model (snapshot van het beste epoch) terug — de partner
  van de validatie-split uit B.

#### Lessen over de volgorde
1. ~~**B** (mini-batches)~~ ✅ *gedaan* — plus **D** (early stopping):
   code-inspanning was bescheiden; de validatie-split maakte overfitting
   zichtbaar en early stopping lost het op.
2. ~~**A** (corpus)~~ ✅ *gedaan* — het corpus is ~3× groter (run 4) en nogmaals
   2,3× (run 6); het plafond is verschoven van data naar hyperparameters/regulatie
   (run 7: lr/patience/vocab-cap), en de testset is inmiddels v2 (26 teksten /
   382 posities — 5× stabieler meetinstrument).
3. ~~**C** (hidden laag + LayerNorm)~~ ✅ *gedaan* — het pre-LN transformer-blok
   is geïmplementeerd en getraind (run 5). Het overfitting-signaal uit A was
   reëel: het blok vergroot de capaciteit (corpus-loss 5.55 → 5.33), maar op
   het toen kleine corpus werd die capaciteit vooral voor memorisie gebruikt
   — de generalisatie (gepoold test-loss ~5.78) bleef gelijk en de validatie-piek
   kwam zelfs iets eerder. Lessen voor erna: **D** (fijnafstemming: lager
   vocabulaire, regulatie, of nog meer data) is nu de bindende bottleneck.

De verwachting is deels uitgekomen: B + D leverde (run 3, oud corpus)
corpus-loss 4.87 en testtekst-loss 5.31 — significant beter dan vóór B.
A (run 4) leverde het data-plafond, maar liet de absolute loss *stijgen*
omdat het vocabulaire 2,2× groter werd (hoger toevalsniveau) — en onthulde
snelle overfitting. C (run 5) leverde wél de capaciteit (corpus-loss 5.33),
maar de verwachting van 2.5–3.5 **is niet uitgekomen**: op het kleine corpus
werd de extra capaciteit vooral voor memorie gebruikt (gepoold test-loss
bleef ~5.78, validatie-piek verschoof naar epoch 5). De conclusie: het
capaciteitsplafond is opgeheven, maar het *dataplaafond* blijft bindend —
daarom is nu D (fijnafstemming/data/regulatie) de volgende bottleneck, niet
de architectuur. Run 6 (corpus nogmaals 2,3×, 35 KB) bevestigde dat: dezelfde
config op meer data leverde een *vroegere* validatiepiek (epoch 2 i.p.v. 5)
en een vocabulaire dat de max van 1200 raakte. D (run 7: lr 0,0003, patience
25, vocab-cap 2000 → natuurlijk 1401; testset v2 met 26 teksten) bevestigde
dat: de validatiepiek verschuof van epoch 2 naar 8, de finale validatie bleef
onder toevalsniveau en de relative testwinst op de v2-suite was ~0,12 nat. De
overgebleven winst zit in **regulatie** (dropout/weight decay) of een
lr-schedule — niet in nog meer data of vocab (zie fase A hieronder).

### 📍 Huidig niveau & bottleneck (run 7)

Run 7 (lager lr + langer geduld + niet-afkappend vocab + v2-testset; seed 42):
corpus-loss **6.08**, gepoold testtekst-loss **~6.39** (v2-suite: 26 teksten /
382 posities), beste validatie-loss **6.80** (epoch 8). Het toevalsniveau is
ln(1401) ≈ **7.24** — het run-7-vocabulaire komt hier natuurlijk uit (de
1200-cap van run 5/6 kapte de merges af). Run-5/6/7-cijfers zijn daardoor
niet absoluut vergelijkbaar; alleen de *afstand tot elk eigen toevalsniveau*
zegt iets. Run 7: ~0,45 nat onder toevalsniveau op validatie en ~0,85 nat op
de v2-testset (het run-6-artifact, dezelfde 26 teksten: ~0,50 resp. ~0,73).
Het overfitting-signaal is zwakker: beste epoch 8 (run 6: 2) en de finale
validatie-loss (7.07) blijft ónder toevalsniveau (run 6: 7.15, dáárboven).
De hyperparameters (lr, patience, vocab-cap) waren dus inderdaad de bindende
beperking — de volgende winst zit in **regulatie** (dropout/weight decay) of
een lr-schedule, niet in nog meer data of vocab (zie fase A hieronder).

### 🔜 Nog te doen

Na run 7 is de bottleneck verschoven van *data* en *hyperparameters* naar
**restoverfitting**: de validatiepiek ligt op epoch 8 en daarna klimt de
validatie-loss weer. Drie richings hieronder, elk met moeite- en
impact-indicatie.

#### Fase A — verbetering binnen het huidige model (richt de bottleneck aan)

Doel: de restoverfitting wegnemen. Alles hier is klein, te verifiëren met
gradient-checks en meetbaar via de stabiele v2-suite (26 teksten / 382
posities). Gerangschikt naar *impact × moeite*:

| # | Stap | Wat | Moeite | Verwacht effect |
|---|------|-----|--------|-----------------|
| 1 | Dropout | op de FFN (eventueel attention), p≈0,1 — de klassieker uit het transformer-paper | Middel (backprop-masking) | later validatiepiek, dieper minimum |
| 2 | AdamW / weight decay | nu gewone Adam (geen weight decay); moderne LLM's gebruiken allemaal *decoupled* weight decay | Zeer laag (1 optimizer-regel) | minder memorisatie |
| 3 | LR-schedule | warmup (~10% van de steps) + cosine- of inverse-sqrt-decay — standaard GPT-praktijk | Laag | lost vaak méér dan een lagere vaste lr; de "piek te vroeg" wordt soepeler opgelost |
| 4 | Gradient clipping | globale-norm-clip op 1,0 als vangnet | Zeer laag | stabiliteit |
| 5 | Weight tying | embeddings en output-head matrix delen | Laag | minder parameters → beter generaliserend op klein corpus |

*Realistische verwachting voor run 8:* ~0,1–0,3 nat winst op de v2-suite en
een validatiecurve die niet meer afvlakt op epoch 8.

#### Fase B — structureel dichter bij een echte (GPT-achtige) LLM

| # | Stap | Wat | Moeite | Noten |
|---|------|-----|--------|-------|
| 6 | Multi-head attention | 2–4 heads i.p.v. 1 | Middel | grootste architectuur-stap richting GPT |
| 7 | SwiGLU-FFN | gated FFN i.p.v. één GELU-laag (LLaMA/GPT-NeoX-stijl) | Laag–middel | moderne standaard |
| 8 | RoPE | rotary positional embeddings i.p.v. sinus-PE | Middel (wiskunde) | betere lengte-extrapolatie; moderner |
| 9 | Meerdere blokken gestapeld | 2–4 transformer-blokken i.p.v. 1 | Middel + rekenkundig duur | echte diepte; in puur JS 2–4 uur per run |
| 10 | Langere context | `maxSequenceLength` 100 → 256+ | Laag (config) + kwadratische attention-kosten | moderate winst |
| 11 | Byte-level BPE / nog meer corpus | tokenizer-realisme | Laag | **lage prioriteit** — data is aangetoond géén bottleneck |

#### Fase C — "voelt als een LLM": decoding & demo

| # | Stap | Wat | Moeite | Noten |
|---|------|-----|--------|-------|
| 12 | Next-token generatie | greedy → temperature → top-k/top-p-sampling met een seed-prompt | Laag–middel | grootste demo-winst; **geen hertrainen nodig** |
| 13 | KV-cache | versnelt autoregressieve generatie | Middel | leert de "echte" inferentie-truc |
| 14 | Perplexity-meting | exp(loss), de standaard-LLM-meting | Zeer laag | maakt lossen vergeleken met publieke modellen leesbaarder |
| 15 | Interactieve generatie-loop | terminal-REPL die van een prompt blijft genereren | Laag | grootste "wow"-factor |

### 💡 Aanbevolen volgorde

1. **Run 8 = fase A** — dropout + AdamW + warmup/cosine + clipping + weight
   tying: alles goedkoop, alles richt de bekende bottleneck, alles te
   verifiëren met gradient-checks.
2. **Daarna fase C** — generatie + sampling + KV-cache: het project *voelt*
   daardoor als een LLM zonder dat er hoeft te worden getraind; handig
   tussendoerwerk tussen de dure runs.
3. **Daarna fase B in kleine stapjes** — multi-head → SwiGLU → (misschien)
   2 blokken → RoPE.
4. **Data/vocab: laten zoals het is** — aangetoond dat die geen bottleneck
   zijn (runs 4, 6 en 7).

### ⚠️ Lessen uit de experimenten

- **Meer epochs ≠ beter model:** 300 epochs (i.p.v. 200) liet de corpus-loss
  dalen (4.83 → 4.63) maar de testtekst-loss *stijgen* (5.70 → 6.03, erger
  dan toevalsniveau): het model memoriseerde het corpus in plaats van te
  generaliseren. Alleen de loss op **ongezien** tekst telt — vandaar nu de
  validatie-split + early stopping.
- **Vergelijk runs relatief, niet absoluut:** elke run heeft een eigen
  meetlat — het toevalsniveau ln(V) verschuift met het vocabulaire (runs
  3→7: ≈ 5,90 → ≈ 7,245). Alleen de *afstand tot elk eigen toevalsniveau*
  zegt iets over generalisatie.

## 📄 Licentie

MIT