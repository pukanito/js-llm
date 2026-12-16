## 🧠 LLM Flow Diagram

```mermaid
graph TD
    A["Tekst Invoer"] --> B("Tokenisatie")
    B --> C{"Embeddings + PE"}
    C --> D["LLM Model Forward Pass"]
    D --> E("Logits & Softmax")
    E --> F["Antwoord (Probabilistische Output)"]
    F -. "backprop: ∇L t.o.v. W, b, E" .-> G["SGD-update: θ ← θ − lr·∇θ"]
    G -. "volgende epoch" .-> C
```

# Theoretisch Overzicht van een LLM (Proof of Concept)

Dit document beschrijft de kernconcepten van een Large Language Model, specifiek toegepast op onze Proof of Concept (POC). Het is geschreven voor lezers met sterke wiskundige basis (lineaire algebra, calculus) maar weinig kennis van moderne NLP/LLM-architecturen.

## 🧠 Kerncomponenten & Implementatie Status

| Component | Theorie | Code Referentie | Status |
| :--- | :--- | :--- | :--- |
| **Tokenisatie** | Het omzetten van continue tekst in een discrete, numerieke vocabulaire (bijv. BPE). | `src/domain/tokenizer/BpeTokenizer.js` | ✅ Geïmplementeerd |
| **Embeddings** | Een vectorrepresentatie voor elk token; dit is de semantische betekenis in de laag $D_{model}$. | `src/domain/model/Embedding.js` | ✅ Geïmplementeerd |
| **Positional Encoding (PE)** | Omdat Transformers geen inherente volgorde hebben, wordt positionele informatie via sinus/cosinus functies toegevoegd aan de embeddings. | `src/domain/model/PositionalEncoder.js` | ✅ Geïmplementeerd |
| **Model Architectuur** | Een Lineaire Transformer-achtige structuur die logits genereert: $\text{Logits} = X \cdot W + B$. $X$ is de gecombineerde (E+PE) input tensor. | `src/domain/model/LLMModel.js` | ✅ Geïmplementeerd |
| **Fundamentele Algebra** | Implementatie van Matrixvermenigvuldiging, Vectoroptelling en Softmax puur in JavaScript. | `src/domain/math/Matrix.js`, `src/domain/math/Softmax.js` | ✅ Geïmplementeerd |
| **Cross-Entropy Loss** | Meet de fout tussen voorspelde waarschijnlijkheden en ware tokens. | `src/domain/model/Loss.js` | ✅ Geïmplementeerd |
| **Backpropagation** | Berekening van gradiënten ($\frac{\partial L}{\partial W}$, $\frac{\partial L}{\partial b}$, $\frac{\partial L}{\partial X}$) via de kettingregel. | `src/domain/model/Backpropagation.js` | ✅ Geïmplementeerd |
| **Optimalisatie** | Aanpassen van parameters (SGD: $\theta \leftarrow \theta - \text{lr} \cdot \nabla L$) op basis van de gradiënten. | `src/domain/optimizer/SGD.js` | ✅ Geïmplementeerd |
| **Trainingsloop** | Orchestratie van (forward → backward → update) over epochs, met next-token prediction als doel. | `src/application/TrainingLoop.js` | ✅ Geïmplementeerd |
| **Gesedeerde RNG** | Reproduceerbare initialisatie en training via een vaste seed (mulberry32). | `src/domain/math/random.js` | ✅ Geïmplementeerd |

## 🎯 Trainingsdoel: Next-Token Prediction

Het model leert geen volledige zinnen "begrijpen", maar één eenvoudige taak: **op elke positie $i$ voorspelt het model het token dat daarop volgt**. Per segment met tokens $[t_0, t_1, \dots, t_n]$:

- **Input:** posities $0 \dots n-2$ (de eerste $n-1$ tokens, via $X = E + PE$).
- **Target:** op positie $i$ hoort token $t_{i+1}$ (de targets 1 opgeschoven).

De corpus wordt op `[EOS]`-markers opgesplitst in segmenten (verhalen); segmenten groter dan `maxSequenceLength` worden afgekapt.

## 📐 De Wiskunde Achter Backpropagation

De loss $L$ is het **gemiddelde** van de cross-entropy over alle posities:

$$L = -\frac{1}{N} \sum_{i} \log\big(\text{softmax}(x_i W + b)_{t_{i+1}}\big)$$

De kettingregel geeft drie gradiënten, precies wat `Backpropagation.js` berekent:

1. **Ten opzichte van de logits** (het klassieke softmax + cross-entropy-resultaat):

$$\frac{\partial L}{\partial \text{logits}} = \frac{p - \text{onehot}}{N}$$

  waarbij $p$ de softmax-kansverdeling per positie is. Deze verrassend eenvoudige vorm (geen geneste exp's of log's) is dan ook de reden waarom softmax en cross-entropy samen worden gebruikt.

2. **Gewichten en bias** (lineaire laag, standaard matrixcalculus):

$$\frac{\partial L}{\partial W} = X^T \cdot \frac{\partial L}{\partial \text{logits}}, \qquad \frac{\partial L}{\partial b} = \sum_i \frac{\partial L}{\partial \text{logits}}_{i,:}$$

3. **Input-stroom $dX$** — de fout stroomt terug via $W^T$:

$$\frac{\partial L}{\partial X} = \frac{\partial L}{\partial \text{logits}} \cdot W^T$$

Omdat $X = E + PE$ en de PE-matrix constant is, geldt $\frac{\partial L}{\partial E} = \frac{\partial L}{\partial X}$: **de embeddings leren mee** — per positie $i$ wordt de gradiënt opgeteld bij de embedding van het token $t_i$ dat daar staat. Zo leert het model zowel de *score-mapping* ($W$, $b$) als de *betekenis-representatie* ($E$) end-to-end.

**Verificatie:** de analytische formules worden in `tests/domain/Backpropagation.test.js` gecheckt met *centrale differenties* — het perturberen van elke parameter $\pm \varepsilon$ en het meten van de werkelijke $\Delta L$. Als de formule fout is, matcht de numerieke benadering nooit.

## ⚙️ SGD en de Leer-lus

Per **epoch** doorloopt `TrainingLoop.js`:

1. **Vooruit** — voor elk segment: $X \rightarrow \text{logits} \rightarrow p \rightarrow L$.
2. **Terug** — `computeGradients` levert $dW$, $db$, $dX$.
3. **Accumulatie (full-batch)** — de gradiënten van álle segmenten worden opgeteld, gewogen naar hun lengte ($n_i / N$), zodat de totale gradiënt exact de gradiënt van de globale loss is.
4. **Stap** — `SGD.js`: $\theta \leftarrow \theta - \text{lr} \cdot \nabla \theta$ voor $E$, $W$ én $b$.

**Full-batch** betekent: één gradiënt-som en één update per epoch (het corpus is klein; mini-batches zijn onnodige complexiteit). **Reproduceerbaarheid** komt van de gesedeerde RNG: dezelfde `seed` in `config/modelConfig.json` geeft exact dezelfde loss-curve.

### Hyperparameters (config/modelConfig.json)

| Parameter | Waarde | Rol |
| :--- | :--- | :--- |
| `epochs` | 200 | Aantal volledige doorlopen door de corpus. |
| `learningRate` | 0.5 | Stapgrootte lr. Te hoog → de loss oscilleert/divergeert; te laag → leert nauwelijks. |
| `seed` | 42 | Zade voor de RNG (initialisatie van $E$ en $W, b$). |

## 📜 Overzicht van de Pipeline

**`npm start` (`src/main.js` → `TrainingPipeline.js`)** — de *forward pass* in zeven stappen, met willekeurige (ongetrainde) gewichten:

1. Tokenisatie $\rightarrow$ numerieke sequentie.
2. Initialisatie van $W, B$ en embeddings.
3. Generatie van input tensor $X = \text{Embedding} + \text{PE}$.
4. `model.forwardPass(X)` $\rightarrow$ logits $\rightarrow$ waarschijnlijkheden (via softmax).
5. Beoordeling: cross-entropy loss.

**`npm run train` (`src/train.js` → `TrainingLoop.js`)** — de volledige **leer-lus**: bovenstaande forward pass, gevolgd door backpropagation en SGD, herhaald over `epochs` — inclusief evaluatie op een *ongeziene* testtekst en een ASCII loss-grafiek in de output. Met de standaardconfig daalt de trainingsloss van $\approx 5.12$ naar $\approx 3.6$; het testverlies blijft lager dan de initiële loss (het model generaliseert licht, overfitteert nog niet).
