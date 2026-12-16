# Glossary — LLM-termen in gewone taal

Dit woordenboek legt de belangrijkste termen uit die in dit project worden gebruikt,
zonder voorkennis van LLM's of transformers vereist.

---

## Tokens & Tokenisatie

**Token**
Het kleinste stukje tekst waar een taalmodel mee werkt. Een token kan een letters zijn
(`a`), een woord (`bal`) of een deelwoord (`ver` + `bal`). Modellen "zien" geen letters
of woorden, maar tokens.

**Tokenisatie**
Het proces van tekst opsplitsen in tokens. `BpeTokenizer.js` doet dit.

**BPE (Byte Pair Encoding)**
Een veelgebruikte techniek om een *vocabulaire* (tokenlijst) te leren van een corpus.
Het principe: zoek het tokenpaar dat het vaakst naast elkaar voorkomt (bijv. `th`),
voeg ze samen tot één nieuw token (`the`), en herhaal dit. Zo leert het model automatisch
welke lettercombinaties belangrijk zijn. Zie `BpeTokenizer.js`.

**Vocabulaire**
De volledige lijst van tokens die het model kent (bijv. `['a', 'b', 'the', ...]`).
Elk token heeft een **index** (positie in deze lijst), bijvoorbeeld `"bal" → index 42`.

**Corpus**
De verzamelde tekst waarvan de tokenizer leert. In dit project: een Nederlandstalige
corpus van 201 segmenten / ~35 KB (`data/corpus.json`) — het verhaal "De Cyclus van
Aethel" (met vervolgen), zelfstandige verhalen én thematische blokken (alledaags
leven, weer/seizoenen, dialoog, cijfers/tijd, dieren/tuin, stad/reis, emoties,
spreekwoorden). De bevroren testtekstensuite staat los in `testTexts` (v2:
26 teksten — de oorspronkelijke 7 + 19 toegevoegd; 382 posities).

---

## Vectoren & Getallen

**Embedding**
Een vector (een rij getallen) die een token vertegenwoordigt. Bijv. `"bal"` →
`[0.02, -0.11, 0.5, ...]` met 64 getallen. Twee woorden die qua betekenis dichtbij
liggen, krijgen embeddings die niet random van elkaar liggen (dat leert het model tijdens
het trainen). Zie `Embedding.js`.

**d_model**
De lengte van elke embedding-vector (in dit project: 64). Het is de "dimensie" waarin
het model over woorden denkt: hoe hoger, hoe meer nuances het kan uitdrukken.

**Positionele encoding (PE)**
Omdat het model geen "volgorde" ziet (het ziet alleen een vector), moet het *kunnen weten*
welk woord op welke positie staat. Positionele encoding voegt een unieke golfpatroon-vector
toe aan elke positie, zodat positie 0 anders "ruikt" dan positie 5.
Zie `PositionalEncoder.js` en `LLM_Theory.md`.

---

## Het Model

**Logits**
De ruwe, voor softmax-score per token. Hoge logit = "dit token is waarschijnlijk goed".
Nog geen waarschijnlijkheid (kan buiten 0..1 liggen, kan negatief zijn).

**Softmax**
Een formule die een willekeurige lijst getallen omzet in een **waarschijnlijkheidsverdeling**:
alles wordt positief en het totaal is precies 1.0. Softmax zegt dus: "hoe waarschijnlijk is
elk token als volgende?". Zie `Softmax.js`.

**Forward pass**
De berekening die het model één keer doet om van input naar voorspelling te komen:
`input → embeddings → + positie-encoding → transformer-blok (LN₁ → attention →
residual → LN₂ → feed-forward → residual) → matrixvermenigvuldiging → softmax`.
Zie `TransformerBlock.js`, `LLMModel.js` en `Attention.js`.

**Gewichten (W) en bias (B)**
De "leerbare" getallen van het model. Het model leert deze aan te passen zodat de
voorspellingen beter worden. Initieel zijn ze random; tijdens training worden ze
bijgewerkt (zie hieronder).

---

## Attention

**Self-attention (zelf-attentie)**
Het mechanisme waardoor elk woord (positie) in een zin naar *andere* woorden mag
kijken, in plaats van alleen naar zichzelf. Zo leert "bal" bijvoorbeeld dat hij op
"gras" *ligt*: de betekenis van een token wordt context-afhankelijk. In dit
project: `Attention.js` (één attention-hoofd, causaal gemaskeerd).

**Query, Key en Value (Q/K/V)**
De drie rollen die elke positie speelt in attention:
- **Query** ("q"): de *vraag* van positie i — "waar zoek ik naar?".
- **Key** ("k"): het *label* van positie j — "waar ben ik herkenbaar op?".
- **Value** ("v"): de *inhoud* van positie j — "wat draag ik bij?".
De attention-score tussen i en j is het inproduct Q_i · K_j (hoe goed past de
vraag bij het label?). Die scores worden per rij door softmax gezet tot een
kansverdeling, en de output is de gewogen som van de value-vectoren. elke
positie produceert Q, K en V via eigen matrixvermenigvuldiging met Wq, Wk en Wv.

**Causaal masker (causal mask)**
De regel dat positie i alleen posities j ≤ i mag "zien" — dus nooit de toekomst.
Verplicht bij next-token prediction: zonder masker zou het model het token dat
het zelf moet voorspellen al kunnen inkijken (en gaan kopiëren in plaats van
leren). Gemaskeerde scores worden op −Infinity gezet; softmax maakt die tot
kans 0.

**Residual connection (residuen-pad)**
De attention-output O wordt *opgeteld* bij haar input ($h_1 = x + o$), en de
feed-forward-output f bij haar input ($h_2 = h_1 + f$): de oorspronkelijke
embedding- en positie-info gaan dus nooit verloren. Dit maakt backpropagation
veel stabieler (de foutstroom kan rechtstreeks doorstromen). Het transformer-
blok heeft er twee (één per sublaag) — zie `TransformerBlock.js` (hulpfunctie:
`addMatrices` in `Matrix.js`).

**Attention-gewichten (Wq, Wk, Wv)**
De drie leerbare matrices [d_model × d_model] die X omzetten in Q, K en V.
Ze worden mee getraind via backpropagation + SGD (`computeAttentionGradients`
in `Backpropagation.js`) en opgeslagen in het model-artifact (versie 3).

---

## Het Transformer-blok (stap C)

**Transformer-blok**
De bouwsteen waaruit het model is opgebouwd: attention- en feed-forward-
verwerking, elk omgeven door twee *residual* paden. De ketting (pre-LN-stijl):
`x → LN₁ → attention → +x (residual) = h₁ → LN₂ → feed-forward → +h₁ (residual)
= h₂ → head`. Elk residuen-pad laat de oorspronkelijke informatie direct
doorstromen, zodat het model ook met veel lagen stackbaar en trainbaar blijft.
Zie `TransformerBlock.js`.

**LayerNorm (laagnormalisatie)**
Een laag die vóór elke sublaag de schaal van élke positie-vector afzonderlijk
fixeert: elke rij wordt genormaliseerd (gemiddelde 0, variantie 1) en daarna
vermenigvuldigd/opgeteld met twee leerbare parameters γ ("gain") en β
("shift"). γ begint op 1 en β op 0, zodat een vers blok precies start als
"gewoon even doorstromen"; het model leert zelf waar normalisatie nuttig is.
Dit stabiliseert de training (grote lr's worden houdbaar). In dit project
*pre*-LN: de norm staat vóór de sublaag, zodat de residual-paden schoon
blijven. Zie `LayerNorm.js`.

**Feed-forward laag (FFN / MLP)**
Een niet-lineaire "verwerk-laag" per positie: `X → W₁ → GELU → W₂`. W₁
projecteert omhoog naar een bredere verborgen ruimte (`dHidden` = 128), GELU
voegt de non-lineariteit toe, W₂ projecteert omlaag terug naar `dModel`. De
attention verzamelt *context* (tussen posities); de feed-forward-laag
*verwerkt* die per positie. Zonder deze laag was het model puur lineair en
kon het geen complexe interacties tussen tokens leren. Zie `FeedForward.js`.

**GELU (Gaussian Error Linear Unit)**
Een gladde non-lineaire "knie" (activeringsfunctie): `GELU(x) = 0.5·x·(1 +
tanh(√(2/π)·(x + 0.044715·x³)))`. Voor grote positieve x ≈ x (lineair), voor
grote negatieve x ≈ 0 (afgesloten), en rond 0 een zachte overgang. Anders dan
ReLU (dat hard afkapt bij 0) laat GELU kleine negatieve waarden zacht door —
een elegante gradiënt overal, wat training stabieler maakt. Zie
`FeedForward.js` (`gelu` + `geluDerivative`).

**dHidden (verborgen grootte)**
De breedte van de verborgen FFN-laag (standaard 128, configureerbaar via
`dHidden` in `config/modelConfig.json`). Groter = meer expressievermogen,
maar ook meer parameters en snellere memorisatie van het corpus.

---

## Trainen

**Training / Learning**
Het proces waarbij het model zijn gewichten aanpast op basis van voorbeelden, zodat
de voorspellingen dichter bij de werkelijkheid komen. In dit project: `npm run train`
(de leer-lus in `TrainingLoop.js`).

**Gradiënt (∇)**
Een vector die per parameter zegt: "als ik deze parameter een klein beetje
*vergroter* maak, hoeveel dan de fout stijgt?" De gradiënt wijst dus altijd in de
richting van de *snelste fout-vergroting*; bewegen in de tegengestelde richting
is precies wat leren is.

**Backpropagation**
Het algoritme dat *berekent* hoe elke parameter aangepast moet worden om de fout te
verkleinen (via de kettingregel uit de calculus). Zonder backpropagation kan een
neuraal netwerk niet leren. In dit project (`Backpropagation.js`) levert één
backpropagation-stap de gradiënten dW en db voor het outputlaag-gewicht, dX — de
"foutstroom" die via X = embedding + PE helemaal terugvloeit naar de embeddings,
zodat ook de *betekenis-representatie* per token leert — en (`computeAttentionGradients`)
de gradiënten dWq, dWk en dWv voor de attention-laag, zodat het model leert
*wie naar wie mag kijken*. Daarnaast (`computeFeedForwardGradients` en
`computeLayerNormGradients`) de gradiënten dW₁/dW₂ voor de feed-forward-laag en
dγ/dβ voor de twee LayerNorm-lagen, zodat het volledige transformer-blok end-to-end
meeleert.

**SGD (Stochastic Gradient Descent)**
Het update-algoritme: "beweeg elke parameter een klein beetje in de richting die de
fout verkleint": θ ← θ − lr · ∇θ (zie `optimizer/SGD.js`). De stapgrootte heet de
**learning rate**. Dit project gebruikt *mini-batch* SGD: het trainingscorpus wordt
per epoch in groepen van `batchSize` segmenten verdeeld en per groep wordt één stap
gezet (`batchSize: 0` = full-batch: alle segmenten één keer per epoch, één stap).

**Adam (Adaptive Moment Estimation)**
Een optimizer die per parameter twee "momenten" bijhoudt: het exponentiële
gemiddelde van de gradiënt ($m$) en van haar kwadraten ($v$). De stapgrootte wordt
gedeeld door $\sqrt{\hat v} + \epsilon$: grote, ruisige gradiënten worden afgeplat,
consistent kleine worden relatief versterkt — een *adaptieve* effectieve
stapgrootte per parameter (zie `optimizer/Adam.js`). Adam is een state-mutator:
de momenten bewaren over batches en epochs heen (`createAdam()` + `beginStep()`).

**Loss (Cross-Entropy Loss)**
Een maat voor hoe fout het model is. Dicht bij 0 = goed voorspeld; hoog = slecht.
Cross-entropy bestraft het model extra hard als het het juiste token met heel
kleine waarschijnlijkheid voorspelde. Zie `Loss.js`.

**Epoch**
Een volledige doorloop van de complete trainingsdata (het corpus). Meerdere epochs
doet het model totdat de loss niet meer daalt.

**Early stopping**
Stop de training zodra de **validatie-loss** een aantal epochs (`patience`) achter
elkaar niet meer verbetert, en zet dan het *beste* model (het model van het
laagste validatie-punt) terug. Zo voorkom je dat het model het trainingscorpus
uit zijn hoofd leert (overfitting) nadat het nuttige al lang is geleerd. In dit
project: `earlyStoppingPatience` in `config/modelConfig.json`, geïmplementeerd
met parameter-snapshots in `TrainingLoop.js`.

---

## Generatie

**Next-token prediction**
De kerntaak van een taalmodel: "gegeven de eerste N tokens, wat is de meest
waarschijnlijke volgende token?". Het model leert dit door oneindig vaak te
herhalen: voorspel, vergelijk met het echte woord, pas gewichten aan.

**Temperature**
Een knop bij tekstgeneratie die randomness regelt:
- `temperature = 0` → altijd het meest waarschijnlijke token (saai, maar voorspelbaar).
- `temperature > 1` → meer variatie (creatiever, maar kan gek worden).
- `temperature < 1` → conservatiever.

---

## Overige

**Tensor**
Een generalisatie van matrix: een veel dimensionale rij met getallen. In dit project:
`X` is een matrix `[sequentie-lengte × d_model]`.

**One-hot encoding**
Een vector die alles 0 is, behalve één positie (de "goede" klasse), die 1 is.
Bijv. `[0, 0, 1, 0]` betekent "het juiste token is index 2".

**EOS (End Of Sequence)**
Een speciaal token dat aangeeft: "hier eindigt de tekst".
