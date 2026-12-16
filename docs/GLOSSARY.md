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
Het proces van tekst opsplitsen in tokens. `Tokenizer.js` doet dit.

**BPE (Byte Pair Encoding)**
Een veelgebruikte techniek om een *vocabulaire* (tokenlijst) te leren van een corpus.
Het principe: zoek het tokenpaar dat het vaakst naast elkaar voorkomt (bijv. `th`),
voeg ze samen tot één nieuw token (`the`), en herhaal dit. Zo leert het model automatisch
welke lettercombinaties belangrijk zijn. Zie `Tokenizer.js`.

**Vocabulaire**
De volledige lijst van tokens die het model kent (bijv. `['a', 'b', 'the', ...]`).
Elk token heeft een **index** (positie in deze lijst), bijvoorbeeld `"bal" → index 42`.

**Corpus**
De verzamelde tekst waarvan de tokenizer leert. In dit project: het korte Nederlandstalige
verhaal "De Cyclus van Aethel" (`index.js`).

---

## Vectoren & Getallen

**Embedding**
Een vector (een rij getallen) die een token vertegenwoordigt. Bijv. `"bal"` →
`[0.02, -0.11, 0.5, ...]` met 64 getallen. Twee woorden die qua betekenis dichtbij
liggen, krijgen embeddings die niet random van elkaar liggen (dat leert het model tijdens
het trainen). Zie `EmbeddingManager.js`.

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
alles wordt positief en de total is precies 1.0. Softmax zegt dus: "hoe waarschijnlijk is
elk token als volgende?". Zie `MathUtils.js`.

**Forward pass**
De berekening die het model één keer doet om van input naar voorspelling te komen:
`input → embeddings → + positie-encoding → matrixvermenigvuldiging → softmax`.
Zie `Model.js`.

**Gewichten (W) en bias (B)**
De " leerbare" getallen van het model. Het model leert deze aan te passen zodat de
voorspellingen beter worden. Initieel zijn ze random; tijdens training worden ze
bijgewerkt (zie hieronder).

---

## Trainen

**Training / Learning**
Het proces waarbij het model zijn gewichten aanpast op basis van voorbeelden, zodat
de voorspellingen dichter bij de werkelijkheid komen.

**Backpropagation**
Het algoritme dat *berekent* hoe elke gewicht aangepast moet worden om de fout te
verkleinen (via de kettingregel uit de calculus). Zonder backpropagation kan een
neuraal netwerk niet leren.

**SGD (Stochastic Gradient Descent)**
Het update-algoritme: "beweeg elk gewicht een klein beetje in de richting die de
fout verkleint". De stapgrootte heet de **learning rate**.

**Loss (Cross-Entropy Loss)**
Een maat voor hoe fout het model is. Dicht bij 0 = goed voorspeld; hoog = slecht.
Cross-entropy bestraft het model extra hard als het het juiste token met heel
kleine waarschijnlijkheid voorspelde. Zie `MathUtils.js`.

**Epoch**
Een volledige doorloop van de complete trainingsdata (het corpus). Meerdere epochs
doet het model totdat de loss niet meer daalt.

---

## Generatie

**Next-token prediction**
De kerntaak van een taalmodel: "gegeven de eerste N tokens, wat is de meest
waarschijnlijke volgende token?". Het model leert dit.doen door oneindig vaak te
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
