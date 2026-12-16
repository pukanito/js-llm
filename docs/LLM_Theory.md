## 🧠 LLM Flow Diagram

```mermaid
graph TD
    A["Tekst Invoer"] --> B("Tokenisatie")
    B --> C{"Embeddings + PE"}
    C --> D["Transformer-blok: LN₁ → Self-Attention (Q/K/V, causaal masker) → + residual → LN₂ → Feed-forward (W₁ → GELU → W₂) → + residual"]
    D --> E("LLM Model Forward Pass")
    E --> F("Logits & Softmax")
    F --> G["Antwoord (Probabilistische Output)"]
    G -. "backprop: ∇L t.o.v. W, b, E, Wq, Wk, Wv, W₁, W₂, γ, β" .-> H["SGD/Adam-update: θ ← θ − lr·∇θ"]
    H -. "volgende epoch" .-> C
```

# Theoretisch Overzicht van een LLM (Proof of Concept)

Dit document beschrijft de kernconcepten van een Large Language Model, specifiek toegepast op onze Proof of Concept (POC). Het is geschreven voor lezers met sterke wiskundige basis (lineaire algebra, calculus) maar weinig kennis van moderne NLP/LLM-architecturen.

## 🧠 Kerncomponenten & Implementatie Status

| Component | Theorie | Code Referentie | Status |
| :--- | :--- | :--- | :--- |
| **Tokenisatie** | Het omzetten van continue tekst in een discrete, numerieke vocabulaire (bijv. BPE). | `src/domain/tokenizer/BpeTokenizer.js` | ✅ Geïmplementeerd |
| **Embeddings** | Een vectorrepresentatie voor elk token; dit is de semantische betekenis in de laag $D_{model}$. | `src/domain/model/Embedding.js` | ✅ Geïmplementeerd |
| **Positional Encoding (PE)** | Omdat Transformers geen inherente volgorde hebben, wordt positionele informatie via sinus/cosinus functies toegevoegd aan de embeddings. | `src/domain/model/PositionalEncoder.js` | ✅ Geïmplementeerd |
| **Self-Attention** | Elke positie projecteert zich via $W_q, W_k, W_v$ naar Query/Key/Value; scores $QK^T/\sqrt{d}$ (causaal gemaskeerd) via softmax tot gewogen som van Values. Residual: $X_{attn} = X + O$. Eén hoofd (single-head). | `src/domain/model/Attention.js` | ✅ Geïmplementeerd |
| **LayerNorm (pre-LN)** | Fixt vóór elke sublaag de schaal per positie-vector: $\hat x = (x - \mu)/\sqrt{\sigma^2 + \epsilon}$, daarna $y = \gamma \hat x + \beta$ met leerbare $\gamma=1$/$\beta=0$. Pre-LN houdt de residual-paden schoon → stabilere training. | `src/domain/model/LayerNorm.js` | ✅ Geïmplementeerd |
| **Feed-forward (niet-lineaar)** | Positie-wise MLP: $z = X W_1$, $g = \text{GELU}(z)$, $\text{out} = g W_2$ met $d_{hidden}=128$. Geeft het model non-lineaire expressiviteit (de head was puur lineair). | `src/domain/model/FeedForward.js` | ✅ Geïmplementeerd |
| **GELU** | Gladdere activering dan ReLU: $0.5x(1 + \tanh(\sqrt{2/\pi}(x + 0.044715x^3)))$. | `src/domain/model/FeedForward.js` (`gelu`, `geluDerivative`) | ✅ Geïmplementeerd |
| **Transformer-blok** | Orkestratie van het pre-LN blok: $LN_1 \rightarrow \text{attn} \rightarrow + \rightarrow LN_2 \rightarrow \text{FFN} \rightarrow +$. Eén aanroep (`blockForward`) voor trainings-lus, evaluatie én pipeline. | `src/domain/model/TransformerBlock.js` | ✅ Geïmplementeerd |
| **Model Architectuur** | Een transformer-blok + lineaire head die logits genereert: $\text{Logits} = h_2 \cdot W + B$, waarbij $h_2$ de output is van het pre-LN blok (stap C). | `src/domain/model/LLMModel.js` | ✅ Geïmplementeerd |
| **Fundamentele Algebra** | Implementatie van Matrixvermenigvuldiging, Vectoroptelling en Softmax puur in JavaScript. | `src/domain/math/Matrix.js`, `src/domain/math/Softmax.js` | ✅ Geïmplementeerd |
| **Cross-Entropy Loss** | Meet de fout tussen voorspelde waarschijnlijkheden en ware tokens. | `src/domain/model/Loss.js` | ✅ Geïmplementeerd |
| **Backpropagation** | Berekening van gradiënten ($\frac{\partial L}{\partial W}$, $\frac{\partial L}{\partial b}$, $\frac{\partial L}{\partial X}$ én $\frac{\partial L}{\partial W_q}, \frac{\partial L}{\partial W_k}, \frac{\partial L}{\partial W_v}$) via de kettingregel. | `src/domain/model/Backpropagation.js` | ✅ Geïmplementeerd |
| **Optimalisatie** | Aanpassen van parameters (SGD: $\theta \leftarrow \theta - \text{lr} \cdot \nabla L$) op basis van de gradiënten. | `src/domain/optimizer/SGD.js` | ✅ Geïmplementeerd |
| **Trainingsloop** | Orchestratie van (forward → backward → update) over epochs, met next-token prediction als doel. | `src/application/TrainingLoop.js` | ✅ Geïmplementeerd |
| **Gesedeerde RNG** | Reproduceerbare initialisatie en training via een vaste seed (mulberry32). | `src/domain/math/random.js` | ✅ Geïmplementeerd |

## 🎯 Trainingsdoel: Next-Token Prediction

Het model leert geen volledige zinnen "begrijpen", maar één eenvoudige taak: **op elke positie $i$ voorspelt het model het token dat daarop volgt**. Per segment met tokens $[t_0, t_1, \dots, t_n]$:

- **Input:** posities $0 \dots n-2$ (de eerste $n-1$ tokens, via $X = E + PE$).
- **Target:** op positie $i$ hoort token $t_{i+1}$ (de targets 1 opgeschoven).

De corpus wordt op `[EOS]`-markers opgesplitst in segmenten (verhalen); segmenten groter dan `maxSequenceLength` worden afgekapt.

## 🔍 Self-Attention (toegevoegd in de attention-uitbreiding)

Zonder attention ziet elke positie-vector $X_i$ alleen zijn eigen embedding + positie: "bal" weet niet dat "ligt" vlakbij staat. Self-attention laat elke positie naar **alle eerdere posities** kijken en zo een context-afhankelijke betekenis bouwen.

### Forward pass (per segment, $X$ = $[n \times d]$)

1. **Projecties** — elke positie produceert drie rollen via eigen matrices ($d = d_{model}$):

$$Q = X W_q, \qquad K = X W_k, \qquad V = X W_v$$

   - $Q_i$ ("query"): de *vraag* van positie $i$ — "waar zoek ik naar?".
   - $K_j$ ("key"): het *label* van positie $j$ — "waar ben ik herkenbaar op?".
   - $V_j$ ("value"): de *inhoud* van positie $j$ — "wat draag ik bij?".

2. **Geschaalde scores** — het inproduct tussen vraag en label, gedeeld door $\sqrt{d}$:

$$S = \frac{Q K^T}{\sqrt{d}}$$

   Waarom $\sqrt{d}$? Het inproduct van twee $d$-dimensionale (toevallige) vectoren groeit typisch met $\sqrt{d}$; zonder deling worden de softmax-scores extreem "scherp" (de verdeling crasht bijna volledig op één positie) en leert het model slecht. Dit is de standaardcorrectie uit "Scaled Dot-Product Attention" (Vaswani et al., 2017).

3. **Causaal masker (VERPLICHT)** — positie $i$ mag alleen posities $j \le i$ zien:

$$S_{ij} \leftarrow -\infty \quad \text{voor } j > i$$

   Zonder masker zou positie $i$ het token $t_{i+1}$ al kunnen inkijken — het model zou kunnen *kopiëren* (loss → ~0) in plaats van te *leren*.

4. **Softmax per rij** — elke rij wordt een kansverdeling over de *zichtbare* posities (rij $i$ somt op tot 1.0; de diagonaal $j = i$ is altijd zichtbaar).

5. **Output** — de gewogen som van de value-vectoren:

$$O = \text{softmax}(S) \cdot V$$

6. **Residual** — in de applicatielaag (`TrainingLoop.js`, `TrainingPipeline.js`):

$$X_{attn} = X + O$$

   De oorspronkelijke embedding + positie-info gaat dus nooit verloren, en de foutstroom kan rechtstreeks doorstromen — dat maakt het netwerk veel trainbaarder.

### Backward pass (kettingregel)

Gegeven de foutstroom $dO$ t.o.v. de output (die via de residual aankomt als $dO = \frac{\partial L}{\partial X_{attn}}$), berekent `computeAttentionGradients`:

$$dV = A^T dO, \qquad dA = dO \cdot V^T$$

$$dS = A \odot \big(dA - \text{rij-som}(dA \odot A)\big) \qquad \text{(softmax-backward; op gemaskeerde posities is } A = 0\text{, dus daar is } dS = 0\text{)}$$

$$dQ = \frac{dS}{\sqrt{d}} K, \qquad dK = \frac{dS^T}{\sqrt{d}} Q, \qquad dW_\ast = X^T d_\ast$$

$$dX = dQ\, W_q^T + dK\, W_k^T + dV\, W_v^T$$

Met $A$ de attention-matrix en $\odot$ de elementproduct. De totale foutstroom t.o.v. $X$ is dan $dX_{totaal} = dX_{head} + dX$ (residual-tak + attention-tak), en die stroomt zoals altijd terug naar de embeddings.

**Verificatie:** ook deze formules worden gecheckt met centrale differenties (`tests/domain/Attention.test.js`).

**Wél geïmplementeerd in stap C:** LayerNorm en de niet-lineaire verborgen laag (zie "Het transformer-blok" hieronder). **Bewust nog NIET:** multi-head attention (meerdere Q/K/V-sets) en weight tying (embeddings ↔ output-head delen) — die staan op de planning.

## 🧱 Het transformer-blok (stap C)

Vóór stap C was de head puur lineair ($\text{Logits} = X_{attn} W + B$) — zo'n laag kan alleen een lineaire functie van haar input leren. Stap C voegt één **pre-LN transformer-blok** toe (`TransformerBlock.js`) dat vóór de head zit. De ketting voor één positie-vector $x$ (dimensie $d = d_{model}$):

$$\text{ln}_1 = \text{LayerNorm}_1(x)$$
$$o = \text{Attention}(\text{ln}_1) \qquad h_1 = x + o$$
$$\text{ln}_2 = \text{LayerNorm}_2(h_1)$$
$$f = \text{GELU}(\text{ln}_2\, W_1)\, W_2 \qquad h_2 = h_1 + f$$
$$\text{Logits} = h_2\, W_{head} + B_{head}$$

Waarbij:
- $W_1 \in \mathbb{R}^{d \times d_{hidden}}$ (omhoog projecteren, $d_{hidden}=128$) en $W_2 \in \mathbb{R}^{d_{hidden} \times d}$ (omlaag projecteren).
- $\text{GELU}$ de gladde niet-lineariteit is (zie `FeedForward.js`).
- LayerNorm per rij: $\hat x[j] = (x[j] - \mu)/\sqrt{\sigma^2 + \epsilon}$, $\text{uit}[j] = \gamma[j]\,\hat x[j] + \beta[j]$, met init $\gamma=1$, $\beta=0$ (deterministisch — geen RNG-trekkingen).

### Waarom "pre-LN"?

De LayerNorm staat **vóór** elke sublaag (attention / feed-forward), niet erna. Daardoor blijven beide residual-paden ($x \to h_1 \to h_2$) een **schoon identiteitspad** — er zit geen normalisatie tussen de residual-takken. Dat is de modern-standaard ("Pre-LN transformer", Xiong et al. 2020) en maakt training met Adam veel stabieler dan post-LN (waar de normalisatie de residual-pad "vervuilt" en de gradiënten piekerig worden).

### Wat leert elk onderdeel?

| Sublaag | Leert | Param(s) |
| :--- | :--- | :--- |
| Attention | *wie mag naar wie kijken* (context verzamelen) | $W_q, W_k, W_v$ |
| Feed-forward | *per positie verwerken* (niet-lineaire interacties) | $W_1, W_2$ |
| LayerNorm | *hoe "normaal" een feature mag zijn* (schaal/shift) | $\gamma, \beta$ (×2) |

De feed-forward-laag is **position-wise**: elke positie-vector wordt apart verwerkt (geen mengeling tussen posities — dat doet de attention). De attention verzamelt dus *context*; de feed-forward-laag *verwerkt* die per positie.

### Backward pass

De foutstroom terug door het blok is de kettingregel over de sublagen, in omgekeerde orde: **head → FFN → LN₂ → attention → LN₁**. De totale foutstroom t.o.v. de input $x$ is dan $dX = dX_{head} + dX_{LN_1}$ (de residual-tak + de LN₁-tak). `Backpropagation.js` levert hiervoor `computeFeedForwardGradients` ($dW_1$, $dW_2$) en `computeLayerNormGradients` ($d\gamma$, $d\beta$); de orkestratie van de volledige ketting leeft in `TrainingLoop.backwardSegment`. Alle formules worden gecheckt met centrale differenties (`tests/domain/FeedForward.test.js`, `tests/domain/LayerNorm.test.js`).

## 📐 De Wiskunde Achter Backpropagation

De head receiveert als input $h_2$ — de output van het transformer-blok (zie de transformer-blok-sectie hierboven); in de formules hieronder staat $X$ telkens voor die blok-output $h_2$. De loss $L$ is het **gemiddelde** van de cross-entropy over alle posities:

$$L = -\frac{1}{N} \sum_{i} \log\big(\text{softmax}(x_i W + b)_{t_{i+1}}\big)$$

De kettingregel geeft drie gradiënten voor de head-laag, precies wat `computeGradients` in `Backpropagation.js` berekent:

1. **Ten opzichte van de logits** (het klassieke softmax + cross-entropy-resultaat):

$$\frac{\partial L}{\partial \text{logits}} = \frac{p - \text{onehot}}{N}$$

  waarbij $p$ de softmax-kansverdeling per positie is. Deze verrassend eenvoudige vorm (geen geneste exp's of log's) is dan ook de reden waarom softmax en cross-entropy samen worden gebruikt.

2. **Gewichten en bias** (lineaire laag, standaard matrixcalculus):

$$\frac{\partial L}{\partial W} = X^T \cdot \frac{\partial L}{\partial \text{logits}}, \qquad \frac{\partial L}{\partial b} = \sum_i \frac{\partial L}{\partial \text{logits}}_{i,:}$$

3. **Input-stroom $dh_2$** — de fout stroomt terug via $W^T$:

$$\frac{\partial L}{\partial h_2} = \frac{\partial L}{\partial \text{logits}} \cdot W^T$$

Deze stroom $dh_2$ gaat nu terug door het **volledige transformer-blok** (niet meer alleen de attention-residual): de kettingregel splitst zich telkens af bij een residual en stroomt terug via LN₂ → FFN → LN₁ → attention:

$$\frac{\partial L}{\partial h_1} = \underbrace{dh_2}_{\text{residual-2}} + \underbrace{\frac{\partial L}{\partial h_1}\big|_{\text{FFN+LN}_2}}_{\text{via } W_1, W_2, \gamma_2, \beta_2} \qquad
\frac{\partial L}{\partial x} = \underbrace{\frac{\partial L}{\partial h_1}}_{\text{residual-1}} + \underbrace{\frac{\partial L}{\partial x}\big|_{\text{attention+LN}_1}}_{\text{via } W_q, W_k, W_v, \gamma_1, \beta_1}$$

Omdat de blok-input $x = E + PE$ is en de PE-matrix constant, geldt $\frac{\partial L}{\partial E} = \frac{\partial L}{\partial x}$: **de embeddings leren mee** — per positie $i$ wordt de gradiënt opgeteld bij de embedding van het token $t_i$ dat daar staat. Zo leert het model zowel de *score-mapping* ($W$, $b$), de *attention* ($W_q$, $W_k$, $W_v$), de *feed-forward-laag* ($W_1$, $W_2$) en de *LayerNorm-schalen* ($\gamma$, $\beta$) als de *betekenis-representatie* ($E$) end-to-end.

**Verificatie:** de analytische formules worden in `tests/domain/Backpropagation.test.js` gecheckt met *centrale differenties* — het perturberen van elke parameter $\pm \varepsilon$ en het meten van de werkelijke $\Delta L$. Als de formule fout is, matcht de numerieke benadering nooit.

## ⚙️ SGD, Adam en de Leer-lus

Per **epoch** doorloopt `TrainingLoop.js`:

1. **Vooruit** — voor elk segment: $X \rightarrow \text{transformer-blok (LN}_1 \rightarrow \text{attention} \rightarrow + \rightarrow \text{LN}_2 \rightarrow \text{FFN} \rightarrow +) \rightarrow \text{logits} \rightarrow p \rightarrow L$.
2. **Terug** — `computeGradients` levert $dW$, $db$, $dh_2$; `computeFeedForwardGradients` en `computeLayerNormGradients` leveren $dW_1$, $dW_2$, $d\gamma$, $d\beta$; `computeAttentionGradients` levert $dW_q$, $dW_k$, $dW_v$ — de orkestratie van de volledige ketting (head → FFN → LN₂ → attention → LN₁) leeft in `TrainingLoop.backwardSegment`.
3. **Accumulatie (per batch)** — de gradiënten van de segmenten in één *batch* worden opgeteld, gewogen naar hun lengte ($n_i / n_{batch}$).
4. **Stap** — `SGD.js` ($\theta \leftarrow \theta - \text{lr} \cdot \nabla \theta$) of `Adam.js` (adaptieve stapgrootte per parameter) voor $E$, $W$, $b$ én het volledige transformer-blok ($W_q$, $W_k$, $W_v$, $W_1$, $W_2$, $\gamma_1$, $\beta_1$, $\gamma_2$, $\beta_2$).

**Batchgrootte** (`batchSize`): 0 = *full-batch* — alle segmenten tellen één keer per epoch op en er wordt één stap gezet (het oude gedrag). ≥ 1 = *mini-batches* — het trainingsdeel wordt in groepen van dat aantal segmenten verdeeld en per groep (dus per batch) wordt er een optimizer-stap gezet. Meer, kleinere stappen per epoch = sneller leren; de extra variatie helpt ook om uit slechte lokale putten te ontsnappen.

**Optimizer** (`optimizer`): `sgd` is stateless (vast lr per stap). `adam` (*Adaptive Moment Estimation*, `Adam.js`) houdt per parameter een exponentieel voortschrijdend gemiddelde van de gradiënt ($m$) en van haar kwadraten ($v$) bij, en deelt de stapgrootte door $\sqrt{\hat v} + \epsilon$: instabiele, grote gradiënten worden afgeplat en consistente richtingen worden relatief versterkt. Adam heeft een interne state (de momenten) die over batches én epochs heen bewaard moet blijven — vandaar `createAdam()` buiten delus en `beginStep()` één keer per stap (bias-correctie).

**Validatie** (`validationSplit`): fractie segmenten die per epoch *apart* wordt geëvalueerd (alléén vooruit, nooit backward). Daalt de corpus-loss terwijl de validatie-loss *stijgt*, dan is er sprake van overfitting: het model leert het trainingscorpus uit het hoofd in plaats van te generaliseren.

**Early stopping** (`earlyStoppingPatience`): hoort bij de validatie-split — per epoch wordt de beste validatie-loss bijgehouden en een *snapshot* van alle parameters gemaakt. Na `patience` opeenvolgende epochs zonder verbetering stopt de training, en wordt het beste snapshot IN-PLACE teruggezet: het opgeslagen model is dan het model van het beste epoch, niet dat van het laatste epoch. Zo benefit je van de convergentie zonder de overfitting mee te slepen.

**Reproduceerbaarheid** komt van de gesedeerde RNG: dezelfde `seed` in `config/modelConfig.json` geeft exact dezelfde loss-curve.

### Hyperparameters (config/modelConfig.json)

Alle aanpasbare parameters op één plek, gegroepeerd naar hun rol. De kolom
"Waarde" toont de huidige standaardconfig.

**Model & tokenizer**

| Parameter | Waarde | Rol |
| :--- | :--- | :--- |
| `dModel` | 64 | Embedding-dimensie; ook de breedte van de attention-gewichten ($W_q$, $W_k$, $W_v$) en de input van de output-head. Groter = meer capaciteit, maar ook meer parameters. |
| `dHidden` | 128 | Breedte van de verborgen feed-forward-laag (stap C). Groter = meer expressiviteit (niet-lineaire capaciteit), maar ook meer parameters en snellere memorisatie. |
| `maxVocabSize` | 2000 | Maximale vocabulairegrootte die de BPE-tokenizer mag leren. Kleiner vocab → lager basisniveau (want ln(V) daalt), maar grovere tokens. *De run-6-cap (1200) kapte de merges af; met 2000 komt BPE natuurlijk uit op 1401 (run 7).* |
| `maxSequenceLength` | 100 | Maximaal aantal posities per trainingssegment (langere segmenten worden afgekapt); bepaalt ook de grootte van de PE-matrix. |
| `bpeMinimalMaxCount` | 2 | Minimale parenfrequentie voordat een BPE-merge wordt uitgevoerd. Hoger = kleiner vocabulaire, grovere tokens. |

**Training & optimizer**

| Parameter | Waarde | Rol |
| :--- | :--- | :--- |
| `epochs` | 200 | Maximum aantal volledige doorlopen door de corpus (met early stopping meestal minder). |
| `optimizer` | `adam` | `sgd` (vaste lr) of `adam` (adaptieve lr per parameter). |
| `learningRate` | 0.0003 | Stapgrootte lr. Te hoog → de loss oscilleert/divergeert; te laag → leert nauwelijks. Adam werkt doorgaans met een lagere lr dan SGD (standaard uit de Adam-paper: 0.001). *Run 7: 0,0003 — de run-6-waarde (0,001) gaf een te vroege validatiepiek (epoch 2).* |
| `batchSize` | 8 | 0 = full-batch; ≥ 1 = aantal segmenten per optimizer-stap. |
| `validationSplit` | 0.1 | Fractie segmenten apart gehouden voor per-epoch validatie (0 = uit). |
| `earlyStoppingPatience` | 25 | Stop na dit aantal opeenvolgende epochs zonder validatie-verbetering; het beste model wordt teruggezet (0 = uit; vereist `validationSplit` > 0). |

**Reproduceerbaarheid & pad**

| Parameter | Waarde | Rol |
| :--- | :--- | :--- |
| `seed` | 42 | Zade voor de RNG (initialisatie in vaste orde: $E$ → $W$, $b$ → attention $W_q$, $W_k$, $W_v$ → feed-forward $W_1$, $W_2$; de LayerNorm-parameters $\gamma$/$\beta$ zijn deterministisch en gebruiken geen RNG). |
| `modelPath` | `models/trainedModel.json` | Waar `npm run train` het artifact opslaat en `npm start` het vandaan laadt. |

## 📜 Overzicht van de Pipeline

**`npm start` (`src/main.js` → `TrainingPipeline.js`)** — de *forward pass* in acht stappen, met geladen artifact (of willekeurige initialisatie als er nog geen artifact bestaat):

1. Tokenisatie $\rightarrow$ numerieke sequentie.
2. Initialisatie van embeddings, PE en het transformer-blok (LayerNorm $\gamma/\beta$, attention $W_q, W_k, W_v$ en feed-forward $W_1, W_2$).
3. Generatie van input tensor $X = \text{Embedding} + \text{PE}$.
4. Transformer-blok: $X \rightarrow \text{LN}_1 \rightarrow Q, K, V \rightarrow$ geschaalde, causaal gemaskeerde scores $\rightarrow$ softmax $\rightarrow O$; residual $h_1 = X + O$; $\rightarrow \text{LN}_2 \rightarrow W_1 \rightarrow \text{GELU} \rightarrow W_2 \rightarrow f$; residual $h_2 = h_1 + f$.
5. `model.forwardPass(h_2)` $\rightarrow$ logits $\rightarrow$ waarschijnlijkheden (via softmax).
6. Beoordeling: cross-entropy loss (next-token prediction).

**`npm run train` (`src/train.js` → `TrainingLoop.js`)** — de volledige **leer-lus**: bovenstaande forward pass, gevolgd door backpropagation en de optimizer (SGD of Adam), herhaald over `epochs` — inclusief validatie-meting, early stopping, evaluatie op een *bevroren suite van 26 onziene testteksten* (v2: de oorspronkelijke 7 + 19 toegevoegd; gepoold, posities-gewogen gemiddelde) en een ASCII loss-grafiek in de output. Met de standaardconfig en het huidige corpus (201 segmenten, ~35 KB; run-7-vocabulaire 1401, niet meer afgekapt) daalt de trainingsloss van $\approx 7.24$ ($\approx \ln 1401$, het toevalsniveau) naar $\approx 6.08$; via early stopping stopt de training rond epoch 33 en wordt het beste model (epoch 8, validatie-loss $\approx 6.80$) teruggezet. De gepoold testtekst-loss is $\approx 6.39$.

*Wat leerde stap C (transformer-blok)?* Vóór stap C (run 4, zonder blok) was de gepoold test-loss $\approx 5.72$ met validatie-piek op epoch 8. Met het blok (run 5) daalt de **corpus**-loss verder (5.55 → 5.33: het model *past* de trainingsdata beter dankzij de extra capaciteit), maar de **gepoold test**-loss bleef vrijwel gelijk ($\approx 5.78$) en de validatie-piek kwam zelfs *eerder* (epoch 5). De extra capaciteit werd dus voornamelijk voor **memorisie** van het kleine corpus gebruikt, niet voor generalisatie. Lessen: het *capaciteitsplafond* is opgeheven, maar het *dataplaafond* (~15 KB corpus, 813-token vocabulaire) blijft de bindende beperking. De volgende winst zit daarom niet in meer architectuur, maar in **D** (fijnafstemming): lager basisniveau via kleiner vocabulaire (ln(V) daalt), regulatie (eventueel dropout), of nog meer data.

*En leerde de tweede corpusuitbreiding (run 6)?* Het nogmaals 2,3× vergroten van het corpus (35 KB, 201 segmenten) met dezelfde seed en config verschuof de validatiepiek naar **epoch 2** (run 5: epoch 5): zonder lagere learning rate of regulatie versnelt meer data alleen de memorisatie — de finale validatie-loss (7.15) lag zelfs boven het toevalsniveau. Ook raakte het vocabulaire de `maxVocabSize`-max (1200; toevalsniveau $\ln(1200) \approx 7.09$). Het bindende probleem is daarmee verschoven van *data* naar *hyperparameters en regulatie*: de volgende winst zit in een lagere lr, een hoger vocab-plafond en eventueel dropout/weight decay.

*En leerde de hyperparameter-run (run 7)?* Lagere lr (0,001 → 0,0003), meer geduld (patience 15 → 25) en een niet-afkappend vocab-plafond (2000; BPE komt natuurlijk uit op 1401, toevalsniveau $\ln(1401) \approx 7.24$) verschoven de validatiepiek van epoch 2 naar **epoch 8** en hielden de finale validatie-loss (7.07) ónder het eigen toevalsniveau — het overfitting-signaal van run 6 was dus grotendeels een lr-probleem, niet een architectuurprobleem. Tegelijk groeide de testset naar v2 (7 → 26 teksten; 71 → 382 posities), waarmee het meetlawaai ~5× kromp: run 7 scoort ~0,85 nat onder eigen toevalsniveau op de v2-suite vs ~0,73 voor het run-6-artifact (op validatie: ~0,45 vs ~0,50 — gemengd, maar de grotere testset weegt zwaarder). Lessen: hyperparameters kunnen overfitting *vertragen*, maar niet opheffen; de volgende stap is expliciete regulatie (dropout/weight decay) of een lr-schedule.
