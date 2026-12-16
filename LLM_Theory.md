## 🧠 LLM Flow Diagram

```mermaid
graph TD
    A["Tekst Invoer"] --> B("Tokenisatie")
    B --> C{"Embeddings + PE"}
    C --> D["LLM Model Forward Pass"]
    D --> E("Logits & Softmax")
    E --> F["Antwoord (Probabilistische Output)"]
```

# Theoretisch Overzicht van een LLM (Proof of Concept)

Dit document beschrijft de kernconcepten van een Large Language Model, specifiek toegepast op onze Proof of Concept (POC). Het is geschreven voor lezers met sterke wiskundige basis (lineaire algebra, calculus) maar weinig kennis van moderne NLP/LLM-architecturen.

## 🧠 Kerncomponenten & Implementatie Status

| Component | Theorie | Code Referentie | Status |
| :--- | :--- | :--- | :--- |
| **Tokenisatie** | Het omzetten van continue tekst in een discrete, numerieke vocabulaire (bijv. BPE). | `src/Tokenizer.js` | ✅ Geïmplementeerd |
| **Embeddings** | Een vectorrepresentatie voor elk token; dit is de semantische betekenis in de laag $D_{model}$. | `src/EmbeddingManager.js` | ✅ Geïmplementeerd |
| **Positional Encoding (PE)** | Omdat Transformers geen inherente volgorde hebben, wordt positionele informatie via sinus/cosinus functies toegevoegd aan de embeddings. | `src/PositionalEncoder.js` | ✅ Geïmplementeerd |
| **Model Architectuur** | Een Lineaire Transformer-achtige structuur die logits genereert: $\text{Logits} = X \cdot W + B$. $X$ is de gecombineerde (E+PE) input tensor. | `src/Model.js` | ✅ Geïmplementeerd |
| **Fundamentele Algebra** | Implementatie van Matrixvermenigvuldiging, Vectoroptelling en Softmax puur in JavaScript. | `src/MathUtils.js` | ✅ Geïmplementeerd |
| **Cross-Entropy Loss** | Meet de fout tussen voorspelde waarschijnlijkheden en ware tokens. | `src/MathUtils.js` | ⚠️ TODO |
| **Backpropagation** | Berekening van gradiënten ($\frac{\partial L}{\partial W}$) voor gewichten en bias. | `src/MathUtils.js`/`src/Model.js` | ⚠️ TODO |
| **Optimalisatie** | Aanpassen van gewichten (bijv. SGD) op basis van de berekende gradiënten. | `src/Model.js` | ⚠️ TODO |
| **Trainingsloop** | Orchestratie van alle stappen over een corpus (Epochs). | `src/index.js` | ⚠️ TODO |

## 🛠️ TODO: Training & Optimalisatie (Volgende Stappen)

*   **Loss Functie:** Implementatie van Cross-Entropy Loss om de fout te meten.
*   **Backpropagation:** Berekening van gradiënten ($\frac{\partial L}{\partial W}$) voor alle gewichten en bias. Dit vereist afgeleideberekeningen in `src/MathUtils.js`.
*   **Optimalisatie:** Implementatie van een Optimizer (bijv. SGD) om de gewichten aan te passen op basis van de gradiënten.
*   **Trainingsloop:** Een lus in `src/index.js` die deze stappen herhaalt over het corpus (Epochs).

## 📜 Overzicht van de Pipeline (`src/index.js`)
De huidige `src/index.js` voert succesvol een **Forward Pass** uit:
1. Tokenisatie $\rightarrow$ Numerieke sequentie.
2. Initialisatie van $W, B$ en Embeddings.
3. Generatie van Input Tensor $X = \text{Embedding} + \text{PE}$.
4. `model.forwardPass(X)` $\rightarrow$ Logits $\rightarrow$ Waarschijnlijkheden (via Softmax).

Dit POC is klaar voor de stap naar **Training**.
