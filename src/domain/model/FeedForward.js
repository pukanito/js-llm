/**
 * FeedForward.js - DE NON-LINEAIRE VERBORGEN LAAG (STAP C UIT HET ROADMAP).
 *
 * WAT DOET DIT BESTAND?
 * De output-head van dit model is PUUR LINEAIR: logits = X · W. Zo'n laag kan
 * alleen een lineaire functie van haar input leren — geen complexe interacties
 * tussen tokens. De feed-forward-laag ("MLP" / "position-wise FFN" in de
 * transformer-literatuur) lost dat op met één verborgen, NON-LINEAIRE laag:
 *
 *   z = X · W₁        (projectie omhoog: dModel → dHidden)
 *   g = GELU(z)       (de non-linealiteit — hier leerde het model de patronen)
 *   output = g · W₂   (projectie omlaag: dHidden → dModel)
 *
 * "Position-wise": elke positie-vector wordt apart verwerkt (geen mengeling
 * tussen posities — dat doet de attention-laag). De attention verzamelt
 * CONTEXT; de feed-forward-laag VERWERKT dat per positie.
 *
 * WAAROM GELU EN NIET RELU? Beide zijn "knieën" (non-linear). GELU
 * (Gaussian Error Linear Unit) is glad: in plaats van hard af te kappen bij
 * 0 (zoals ReLU) laat het kleine negatieve waarden zacht door. Glad =
 * een elegante gradiënt overal, wat training stabieler maakt. De hier
 * gebruikte tanh-benadering is de standaard in de transformer-praktijk.
 *
 * RESIDUAL: de output van deze laag wordt in het BLOK (TransformerBlock.js)
 * opgeteld bij de input van de laag (h₂ = h₁ + FFN(LN₂(h₁))) — zelfde
 * residual-filosofie als bij de attention: de oorspronkelijke informatie
 * gaat nooit verloren.
 *
 * INIT: dezelfde stijl als alle andere gewichten (rng() · 0.2 - 0.1), RNG-orde
 * w₁ → w₂. LayerNorm-parameters (γ/β) zijn deterministisch (zie LayerNorm.js)
 * en kosten GEEN rng-trekkingen.
 *
 * PUUR DOMEIN: dezelfde input → dezelfde output, geen neveneffecten. De
 * foutstroom terug door deze laag staat in Backpropagation.js →
 * computeFeedForwardGradients.
 *
 * THEORIE: zie docs/LLM_Theory.md ("Het transformer-blok") en
 * docs/GLOSSARY.md onder "Feed-forward" en "GELU".
 */

import { matrixMultiply, matrixTranspose } from '../math/Matrix.js';

/** √(2/π) — de schaalfactor in de tanh-benadering van GELU. */
const GELU_SQRT_2_OVER_PI = 0.7978845608028654;

/**
 * GELU — de non-lineaire activeringsfunctie ("Gaussian Error Linear Unit").
 *
 * Benadering (tanh-vorm, zoals gebruikt in de transformer-praktijk):
 *   GELU(x) = 0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 · x³)))
 *
 * Eigenschappen: GELU(0) = 0; voor grote positieve x ≈ x (lineair); voor
 * grote negatieve x ≈ 0 (afgesloten); een zachte "knie" rond 0.
 *
 * @param {number} x - De invoervector-waarde.
 * @returns {number} GELU(x).
 */
export function gelu(x) {
    const inner = GELU_SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1 + Math.tanh(inner));
}

/**
 * De AFGELEIDE van GELU — nodig voor backpropagation (kettingregel door de
 * non-linealiteit: dz = dg ⊙ GELU'(z)).
 *
 *   GELU'(x) = 0.5 · (1 + tanh(u)) + 0.5 · x · (1 - tanh(u)²) · u'
 *   waarbij u = √(2/π) · (x + 0.044715 · x³) en u' = √(2/π) · (1 + 3 · 0.044715 · x²)
 *
 * @param {number} x - De invoervector-waarde (de pre-activation z).
 * @returns {number} GELU'(x).
 */
export function geluDerivative(x) {
    const u = GELU_SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    const t = Math.tanh(u);
    const uPrime = GELU_SQRT_2_OVER_PI * (1 + 3 * 0.044715 * x * x);
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * uPrime;
}

/**
 * MAKT DE TWEE FFN-GEWICHTEN (W₁ en W₂) met kleine willekeurige waarden —
 * exact dezelfde init-stijl als LLMModel en Attention (rng() · 0.2 - 0.1).
 *
 * RNG-ORDE IS DOCUMENTATIE: w₁ → w₂ (TransformerBlock.js → createBlockParams
 * roept deze functie aan; de orde hangt mee in het
 * reproduceerbaarheid-contract: embeddings → W/b → attention → W₁ → W₂).
 *
 * @param {number} dModel - De model-dimensie (in- en uitgang van de laag).
 * @param {number} dHidden - De grootte van de verborgen laag.
 * @param {function(): number} [rng=Math.random] - Generator voor de init;
 *        geef `createRng(seed)` voor reproduceerbare runs.
 * @returns {{w1: number[][], w2: number[][]}} W₁ [dModel × dHidden] en
 *          W₂ [dHidden × dModel].
 * @throws {RangeError} Als dModel of dHidden geen positief geheel getal is.
 */
export function createFeedForwardWeights(dModel, dHidden, rng = Math.random) {
    if (!Number.isInteger(dModel) || dModel <= 0) {
        throw new RangeError(`dModel moet een positief geheel getal zijn, kreeg: ${dModel}`);
    }
    if (!Number.isInteger(dHidden) || dHidden <= 0) {
        throw new RangeError(`dHidden moet een positief geheel getal zijn, kreeg: ${dHidden}`);
    }
    const makeMatrix = (rows, cols) => Array.from({ length: rows }, () =>
        Array.from({ length: cols }, () => (rng() * 0.2) - 0.1)
    );
    return {
        w1: makeMatrix(dModel, dHidden),
        w2: makeMatrix(dHidden, dModel)
    };
}

/**
 * FORWARD PASS VAN DE FEED-FORWARD-LAAG.
 *
 * STAPPEN:
 *   1. z = X · W₁                    [n × dHidden]  (omhoog projecteren)
 *   2. g = GELU(z)                   [n × dHidden]  (non-lineariteit)
 *   3. output = g · W₂               [n × dModel]   (omlaag projecteren)
 *
 * De RESIDUAL wordt bewust HIER BUITEN toegevoegd (in TransformerBlock.js):
 * zo blijft de laag zelf zuiver en is de residual als aparte stap zichtbaar.
 *
 * @param {number[][]} X - De input-matrix [sequentie-lengte × dModel].
 * @param {{w1: number[][], w2: number[][]}} weights - De FFN-gewichten.
 * @returns {{output: number[][]|null}} De output [n × dModel]. Bij fout: null
 *          (stijl als attentionForward).
 */
export function feedForwardForward(X, weights) {
    // -- Validatie: X is [n × d]; w1 [d × h]; w2 [h × d] --
    if (!Array.isArray(X) || X.length === 0 || !Array.isArray(X[0]) || X[0].length === 0) {
        console.error("Fout: X is leeg of geen matrix.");
        return { output: null };
    }
    const dModel = X[0].length;
    const w1 = weights ? weights.w1 : null;
    const w2 = weights ? weights.w2 : null;
    if (!Array.isArray(w1) || w1.length !== dModel ||
        !w1.every(row => Array.isArray(row) && row.length > 0)) {
        console.error(`Fout: feed-forward-gewicht 'w1' moet een matrix [${dModel} × dHidden] zijn.`);
        return { output: null };
    }
    const dHidden = w1[0].length;
    if (!Array.isArray(w2) || w2.length !== dHidden ||
        !w2.every(row => Array.isArray(row) && row.length === dModel)) {
        console.error(`Fout: feed-forward-gewicht 'w2' moet een matrix [${dHidden} × ${dModel}] zijn.`);
        return { output: null };
    }

    // 1. Omhoog projecteren naar de verborgen ruimte.
    const z = matrixMultiply(X, w1);
    if (!z) return { output: null };

    // 2. De non-linealiteit, per waarde.
    const g = z.map(row => row.map(gelu));

    // 3. Omlaag projecteren naar de model-ruimte.
    const output = matrixMultiply(g, w2);
    if (!output) return { output: null };

    return { output };
}
