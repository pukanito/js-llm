## 🧠 LLM Flow Diagram

```mermaid
graph TD
    A["Tekst Invoer"] --> B("Tokenisatie")
    B --> C{"Embeddings + PE"}
    C --> D["Self-Attention (Q/K/V, causaal masker) + Residual X+O"]
    D --> E("LLM Model Forward Pass")
    E --> F("Logits & Softmax")
    F --> G["Antwoord (Probabilistische Output)"]
    G -. "backprop: ∇L t.o.v. W, b, E, Wq, Wk, Wv" .-> H["SGD-update: θ ← θ − lr·∇θ"]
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
| **Model Architectuur** | Een Lineaire Transformer-achtige structuur die logits genereert: $\text{Logits} = X_{attn} \cdot W + B$. $X_{attn}$ is de attention-verrijkte (E+PE+O) input tensor. | `src/domain/model/LLMModel.js` | ✅ Geïmplementeerd |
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

**Bewust NIET in v1:** multi-head attention (meerdere Q/K/V-sets), LayerNorm en een niet-lineaire hidden laag — die staan op de planning voor een latere uitbreiding.

## 📐 De Wiskunde Achter Backpropagation

De head receiveert als input $X_{attn} = X + O$ (zie de attention-sectie hierboven); in de formules hieronder staat $X$ telkens voor die attention-verrijkte tensor. De loss $L$ is het **gemiddelde** van de cross-entropy over alle posities:

$$L = -\frac{1}{N} \sum_{i} \log\big(\text{softmax}(x_i W + b)_{t_{i+1}}\big)$$

De kettingregel geeft drie gradiënten voor de head-laag, precies wat `computeGradients` in `Backpropagation.js` berekent:

1. **Ten opzichte van de logits** (het klassieke softmax + cross-entropy-resultaat):

$$\frac{\partial L}{\partial \text{logits}} = \frac{p - \text{onehot}}{N}$$

  waarbij $p$ de softmax-kansverdeling per positie is. Deze verrassend eenvoudige vorm (geen geneste exp's of log's) is dan ook de reden waarom softmax en cross-entropy samen worden gebruikt.

2. **Gewichten en bias** (lineaire laag, standaard matrixcalculus):

$$\frac{\partial L}{\partial W} = X^T \cdot \frac{\partial L}{\partial \text{logits}}, \qquad \frac{\partial L}{\partial b} = \sum_i \frac{\partial L}{\partial \text{logits}}_{i,:}$$

3. **Input-stroom $dX_{attn}$** — de fout stroomt terug via $W^T$:

$$\frac{\partial L}{\partial X_{attn}} = \frac{\partial L}{\partial \text{logits}} \cdot W^T$$

Deze stroom splitst zich nu via de residual en de attention-laag (zie de backward-formules hierboven):

$$\frac{\partial L}{\partial X} = \underbrace{\frac{\partial L}{\partial X_{attn}}}_{\text{residual-tak}} + \underbrace{\frac{\partial L}{\partial X}\big|_{\text{attention}}}_{\text{via } W_q, W_k, W_v}$$

Omdat $X = E + PE$ en de PE-matrix constant is, geldt $\frac{\partial L}{\partial E} = \frac{\partial L}{\partial X}$: **de embeddings leren mee** — per positie $i$ wordt de gradiënt opgeteld bij de embedding van het token $t_i$ dat daar staat. Zo leert het model zowel de *score-mapping* ($W$, $b$), de *attention* ($W_q$, $W_k$, $W_v$) als de *betekenis-representatie* ($E$) end-to-end.

**Verificatie:** de analytische formules worden in `tests/domain/Backpropagation.test.js` gecheckt met *centrale differenties* — het perturberen van elke parameter $\pm \varepsilon$ en het meten van de werkelijke $\Delta L$. Als de formule fout is, matcht de numerieke benadering nooit.

## ⚙️ SGD en de Leer-lus

Per **epoch** doorloopt `TrainingLoop.js`:

1. **Vooruit** — voor elk segment: $X \rightarrow \text{attention} \rightarrow X + O \rightarrow \text{logits} \rightarrow p \rightarrow L$.
2. **Terug** — `computeGradients` levert $dW$, $db$, $dX_{attn}$; `computeAttentionGradients` levert $dW_q$, $dW_k$, $dW_v$ en de attention-bijdrage aan $dX$.
3. **Accumulatie (full-batch)** — de gradiënten van álle segmenten worden opgeteld, gewogen naar hun lengte ($n_i / N$), zodat de totale gradiënt exact de gradiënt van de globale loss is.
4. **Stap** — `SGD.js`: $\theta \leftarrow \theta - \text{lr} \cdot \nabla \theta$ voor $E$, $W$, $b$ én $W_q$, $W_k$, $W_v$.

**Full-batch** betekent: één gradiënt-som en één update per epoch (het corpus is klein; mini-batches zijn onnodige complexiteit). **Reproduceerbaarheid** komt van de gesedeerde RNG: dezelfde `seed` in `config/modelConfig.json` geeft exact dezelfde loss-curve.

### Hyperparameters (config/modelConfig.json)

| Parameter | Waarde | Rol |
| :--- | :--- | :--- |
| `epochs` | 200 | Aantal volledige doorlopen door de corpus. |
| `learningRate` | 0.5 | Stapgrootte lr. Te hoog → de loss oscilleert/divergeert; te laag → leert nauwelijks. |
| `seed` | 42 | Zade voor de RNG (initialisatie van $E$ en $W, b$). |

## 📜 Overzicht van de Pipeline

**`npm start` (`src/main.js` → `TrainingPipeline.js`)** — de *forward pass* in acht stappen, met geladen artifact (of willekeurige initialisatie als er nog geen artifact bestaat):

1. Tokenisatie $\rightarrow$ numerieke sequentie.
2. Initialisatie van embeddings, PE en de attention-gewichten $W_q, W_k, W_v$.
3. Generatie van input tensor $X = \text{Embedding} + \text{PE}$.
4. Attention-laag: $X \rightarrow Q, K, V \rightarrow$ geschaalde, causaal gemaskeerde scores $\rightarrow$ softmax $\rightarrow O$; residual $X_{attn} = X + O$.
5. `model.forwardPass(X_attn)` $\rightarrow$ logits $\rightarrow$ waarschijnlijkheden (via softmax).
6. Beoordeling: cross-entropy loss (next-token prediction).

**`npm run train` (`src/train.js` → `TrainingLoop.js`)** — de volledige **leer-lus**: bovenstaande forward pass, gevolgd door backpropagation en SGD, herhaald over `epochs` — inclusief evaluatie op een *ongeziene* testtekst en een ASCII loss-grafiek in de output. Met de standaardconfig daalt de trainingsloss van $\approx 5.12$ naar $\approx 3.6$; het testverlies blijft lager dan de initiële loss (het model generaliseert licht, overfitteert nog niet).
