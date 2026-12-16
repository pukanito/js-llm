/**
 * Backpropagation.js - STAP 8 VAN DE LLM-PIPELINE: de leer-richting vinden.
 *
 * WAT DOET DIT BESTAND?
 * Backpropagation ("terugwaartse propagatie") berekent voor ELK getal in het
 * model — elk gewicht, elke bias, elke embedding — hoe groot de foutbijdrage
 * is: de *gradiënt*. De gradiënt zegt: "als ik dit getal een klein beetje
 * omhoog zet, wordt de loss dan lager of hoger, en met hoeveel?"
 *
 * HOE WERKT HET? De kettingregel uit de calculus: de fout aan het eind van
 * de reeks (de loss) wordt stap voor stap terug-propageerend door elke
 * berekening heen, totdat we bij de input van het model aankomen. Elke stap
 * is een simpel aftakpunt: "deze bewerking dropte de fout zodanig door".
 *
 * DE FORMULES VOOR ONS ÉÉN LAAGJE (X [n×d], W [d×v], b [v]):
 *
 *   Vooruit (LLMModel.forwardPass):
 *     logits = X @ W + b          [n×v]
 *     p      = softmax(logits)    [n×v]
 *     L      = gemiddelde(-log p[i, y_i])   (cross-entropy, zie Loss.js)
 *
 *   Terug (dit bestand):
 *     dLogits = (p - onehot(y)) / n        ← verbluffend simpel: "kans min gewenst"
 *     dW      = X^T @ dLogits              [d×v]  (elk gewicht: input × foutstroom)
 *     db      = kolom-som van dLogits      [v]    (bias staat overal, dus optellen)
 *     dX      = dLogits @ W^T              [n×d]  (foutstroom terug naar de input)
 *
 *   Datzelfde dX stroomt verder terug naar de embeddings (X = E + PE, en PE
 *   is constant — dus de hele foutstroom gaat naar E; see TrainingLoop.js).
 *
 * EN DE ATTENTIE-LAAG? Sinds de attention-uitbreiding (Attention.js) staat
 * hier OOK de backward van de attention: `computeAttentionGradients` onder-
 * aan dit bestand. Bewust in hetzelfde bestand: de volledige kettingregel
 * van het model staat dan op één plek — handig om na te wandelen en om te
 * testen (gradient-check).
 *
 * EN STAP C (het transformer-blok)? Zelfde verhaal: sinds de uitbreiding
 * staan hier ook `computeFeedForwardGradients` (de non-lineaire verborgen
 * laag, FeedForward.js) en `computeLayerNormGradients` (LayerNorm.js). De
 * orkestratie van de complete kettingregel — head → FFN → LN₂ → attention →
 * LN₁ — leeft in TrainingLoop.backwardSegment.
 *
 * WAAROM EEN APART DOMEIN-BESTAND? De gradiëntformules zijn kern-theorie uit
 * machine learning (niet generieke lineaire algebra), en ze zijn puur: same
 * input → same output, geen neveneffecten. Perfect testbaar — zie de
 * "gradient check"-tests in tests/domain/Backpropagation.test.js.
 *
 * THEORIE: zie docs/LLM_Theory.md ("Backpropagation en SGD") en
 * docs/GLOSSARY.md onder "Backpropagation".
 */

import { matrixMultiply, matrixTranspose, addMatrices } from '../math/Matrix.js';
import { crossEntropyGradient } from './Loss.js';
import { LAYER_NORM_EPS, isValidLayerNormParams } from './LayerNorm.js';
import { gelu, geluDerivative } from './FeedForward.js';

/**
 * BEREKEN DE GRADIENTEN: hoe mogen W, b en de input X veranderen om de loss
 * te verkleinen?
 *
 * @param {Object} args
 * @param {number[][]} args.inputX - De input-matrix [sequentie-lengte × dModel]
 *                                   (dezelfde X die door de forward pass ging).
 * @param {number[][]} args.probabilities - De softmax-output [sequentie-lengte × vocabSize]
 *                                          (uit `LLMModel.forwardPass`).
 * @param {number[]} args.targets - De ware token-indices per positie [sequentie-lengte].
 * @param {number[][]} args.weights - De huidige gewichten W [dModel × vocabSize].
 * @returns {{dWeights: number[][]|null, dBias: number[]|null, dXInput: number[][]|null}}
 *          De gradiënten: dW [dModel × vocabSize], db [vocabSize], dX [sequentie-lengte × dModel].
 *          Bij fout: alle velden null.
 */
export function computeGradients({ inputX, probabilities, targets, weights }) {
    // -- Validatie: dimensies moeten matchen met de forward pass --
    if (!Array.isArray(inputX) || inputX.length === 0) {
        console.error("Fout: inputX is leeg of geen array.");
        return { dWeights: null, dBias: null, dXInput: null };
    }
    if (!Array.isArray(probabilities) || probabilities.length !== inputX.length) {
        console.error("Fout: probabilities en inputX hebben verschillende lengtes.");
        return { dWeights: null, dBias: null, dXInput: null };
    }
    if (!Array.isArray(targets) || targets.length !== inputX.length) {
        console.error("Fout: targets en inputX hebben verschillende lengtes.");
        return { dWeights: null, dBias: null, dXInput: null };
    }
    if (!Array.isArray(weights) || weights.length !== inputX[0].length) {
        console.error("Fout: weights.length matcht niet met dModel van inputX.");
        return { dWeights: null, dBias: null, dXInput: null };
    }
    if (weights[0].length !== probabilities[0].length) {
        console.error("Fout: weights[0].length (vocabSize) matcht niet met probabilities.");
        return { dWeights: null, dBias: null, dXInput: null };
    }

    const n = inputX.length;          // sequentie-lengte (aantal voorbeeldrijen)

    // 1. Foutstroom bij de logits: dLogits = (p - onehot) / n.
    //    crossEntropyGradient geeft (p - onehot) (som-conventie); delen door n
    //    maakt het de gradient van de GEMIDDELDE loss (zoals crossEntropyLoss).
    const sumGradient = crossEntropyGradient(probabilities, targets);
    if (sumGradient === null) {
        return { dWeights: null, dBias: null, dXInput: null };
    }
    const dLogits = sumGradient.map(row => row.map(value => value / n));

    // 2. Gradiënt van de gewichten: dW = X^T @ dLogits.
    //    Elk gewicht W[j][k] "zag" de input-dimensie j bij alle posities i;
    //    de som X[i][j] * dLogits[i][k] is hoe die combo de loss beïnvloedde.
    const dWeights = matrixMultiply(matrixTranspose(inputX), dLogits);
    if (dWeights === null) {
        return { dWeights: null, dBias: null, dXInput: null };
    }

    // 3. Gradiënt van de bias: db = kolom-som van dLogits.
    //    De bias-bijdrage aan logits[i][k] is db[k] — die is overALLE posities
    //    i hetzelfde, dus de totale gradient is de som over i.
    const dBias = new Array(weights[0].length).fill(0);
    for (let i = 0; i < n; i++) {
        for (let k = 0; k < dBias.length; k++) {
            dBias[k] += dLogits[i][k];
        }
    }

    // 4. Gradiënt t.o.v. de input: dX = dLogits @ W^T.
    //    Dit is de "foutstroom" die terug door het model loopt. Omdat
    //    X = embedding + PE (en PE constant is), stroomt dX volledig verder
    //    naar de embeddings — zie TrainingLoop.js voor de accumulatie.
    const dXInput = matrixMultiply(dLogits, matrixTranspose(weights));
    if (dXInput === null) {
        return { dWeights: null, dBias: null, dXInput: null };
    }

    return { dWeights, dBias, dXInput };
}

/**
 * BEREKEN DE GRADIENTEN VAN DE ATTENTION-LAAG (zie Attention.js).
 *
 * De forward pass was:
 *   Q = X·Wq,  K = X·Wk,  V = X·Wv                 [n × d]
 *   S = (Q·Kᵀ)/√d  → causaal masker → attention = softmax per rij   [n × n]
 *   O = attention · V                              [n × d]
 *
 * Gegeven de foutstroom dO t.o.v. de output O (die in de applicatielaag
 * aankomt via de residual: dX_totaal = dX_head + dO), geldt de kettingregel:
 *
 *   dV      = attentionᵀ · dO                      [n × d]
 *   dAttn   = dO · Vᵀ                              [n × n]
 *   dS      = attention ⊙ (dAttn − rij-som(dAttn ⊙ attention))
 *             ← de backward van de softmax per rij; op gemaskeerde posities
 *               is attention 0, dus daar is dS automatisch 0
 *   dQ      = (dS · schaal) · K        dK = (dS · schaal)ᵀ · Q
 *   dWq     = Xᵀ · dQ           dWk = Xᵀ · dK          dWv = Xᵀ · dV
 *   dX      = dQ·Wqᵀ + dK·Wkᵀ + dV·Wvᵀ
 *
 * @param {Object} args
 * @param {number[][]} args.X - De input-matrix [n × d] (voor de attention-laag).
 * @param {number[][]} args.attention - De attention-matrix [n × n] (exact
 *                                   dezelfde, uit de forward pass).
 * @param {number[][]} args.dOutput - De foutstroom t.o.v. O [n × d].
 * @param {{wq: number[][], wk: number[][], wv: number[][]}} args.weights -
 *        De attention-gewichten (elk [d × d]).
 * @returns {{dWq: number[][]|null, dWk: number[][]|null, dWv: number[][]|null,
 *            dX: number[][]|null}}
 *          De gradiënten; bij fout alle velden null (stijl als computeGradients).
 */
export function computeAttentionGradients({ X, attention, dOutput, weights }) {
    const nulls = { dWq: null, dWk: null, dWv: null, dX: null };

    // -- Validatie: vormen moeten matchen met de forward pass --
    if (!Array.isArray(X) || X.length === 0 || !Array.isArray(X[0])) {
        console.error("Fout: computeAttentionGradients kreeg een lege of ongeldige X.");
        return nulls;
    }
    const n = X.length;
    const d = X[0].length;
    if (!Array.isArray(attention) || attention.length !== n ||
        !attention.every(row => Array.isArray(row) && row.length === n)) {
        console.error("Fout: attention-matrix moet [n × n] zijn (n = X-lengte).");
        return nulls;
    }
    if (!Array.isArray(dOutput) || dOutput.length !== n ||
        !dOutput.every(row => Array.isArray(row) && row.length === d)) {
        console.error("Fout: dOutput moet [n × d] zijn (n = X-lengte, d = X-breedte).");
        return nulls;
    }
    for (const name of ['wq', 'wk', 'wv']) {
        const matrix = weights ? weights[name] : null;
        if (!Array.isArray(matrix) || matrix.length !== d ||
            !matrix.every(row => Array.isArray(row) && row.length === d)) {
            console.error(`Fout: attention-gewicht '${name}' moet [d × d] zijn.`);
            return nulls;
        }
    }

    // Tussenresultaten van de forward pass, opnieuw puur uit X + gewichten.
    const Q = matrixMultiply(X, weights.wq);
    const K = matrixMultiply(X, weights.wk);
    const V = matrixMultiply(X, weights.wv);
    if (!Q || !K || !V) return nulls;

    const scale = 1 / Math.sqrt(d);

    // 1. dV = attentionᵀ · dOutput.
    const dV = matrixMultiply(matrixTranspose(attention), dOutput);
    if (!dV) return nulls;

    // 2. dAttn = dOutput · Vᵀ.
    const dAttn = matrixMultiply(dOutput, matrixTranspose(V));
    if (!dAttn) return nulls;

    // 3. Softmax-backward per rij: dS[i][j] = attn[i][j] · (dAttn[i][j] − rij-som).
    //    De rij-som staat in de formule "verpakt" in de afgeleide van de softmax.
    const dS = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let i = 0; i < n; i++) {
        let rowSum = 0;
        for (let j = 0; j < n; j++) {
            rowSum += attention[i][j] * dAttn[i][j];
        }
        for (let j = 0; j < n; j++) {
            dS[i][j] = attention[i][j] * (dAttn[i][j] - rowSum);
        }
    }

    // 4. Terug door de schaal-factor (S = Q·Kᵀ · scale): dS · scale.
    //    Dan: dQ = dS · K en dK = dSᵀ · Q (met de schaalfactor erin).
    const scaledDS = dS.map(row => row.map(value => value * scale));
    const dQ = matrixMultiply(scaledDS, K);
    const dK = matrixMultiply(matrixTranspose(scaledDS), Q);
    if (!dQ || !dK) return nulls;

    // 5. Gradiënten van de drie gewichten: inputᵀ · foutstroom erop.
    const dWq = matrixMultiply(matrixTranspose(X), dQ);
    const dWk = matrixMultiply(matrixTranspose(X), dK);
    const dWv = matrixMultiply(matrixTranspose(X), dV);
    if (!dWq || !dWk || !dWv) return nulls;

    // 6. Foutstroom terug naar X: elke route (via Wq, Wk, Wv) draagt bij.
    const dXq = matrixMultiply(dQ, matrixTranspose(weights.wq));
    const dXk = matrixMultiply(dK, matrixTranspose(weights.wk));
    const dXv = matrixMultiply(dV, matrixTranspose(weights.wv));
    if (!dXq || !dXk || !dXv) return nulls;
    const dX = addMatrices(addMatrices(dXq, dXk), dXv);
    if (!dX) return nulls;

    return { dWq, dWk, dWv, dX };
}

/**
 * BEREKEN DE GRADIENTEN VAN EEN LAAGNORMALISATIE-LAAG (zie LayerNorm.js).
 *
 * De forward pass was (per rij i, onafhankelijk van de andere posities):
 *   mean = gemiddelde(X[i]);  var = variantie(X[i]);  rstd = 1/√(var + ε)
 *   X̂[i] = (X[i] - mean) · rstd
 *   output[i] = γ ⊙ X̂[i] + β
 *
 * Gegeven de foutstroom dY t.o.v. de output geldt de kettingregel per rij:
 *
 *   dBeta  = som_i dY[i]                          (β staat overal, dus optellen)
 *   dGamma = som_i dY[i] ⊙ X̂[i]
 *   dX[i]  = rstd · ( γ⊙dY[i] - gemiddelde(γ⊙dY[i])
 *                     - X̂[i] · gemiddelde(γ⊙dY[i] ⊙ X̂[i]) )
 *
 * De laatste twee termen zijn de "verwijdering" van de gemiddelde- en
 * variatie-richtingen: omdat mean én variantie van X[i] AFHANKEN van alle
 * elementen van X[i], mag de foutstroom niet simplistic element-wise
 * doorgestaan worden — de rij-middelen moeten er af.
 *
 * Net als computeAttentionGradients herberekent deze functie mean/var uit X
 * (stateless: geen caching nodig — zelfde input → zelfde tussenresultaten).
 *
 * @param {Object} args
 * @param {number[][]} args.X - De input-matrix [n × d] (voor de LN-laag).
 * @param {{gamma: number[], beta: number[]}} args.params - De LN-parameters.
 * @param {number[][]} args.dOutput - De foutstroom t.o.v. de output [n × d].
 * @param {number} [args.eps=LAYER_NORM_EPS] - Dezelfde ε als de forward pass.
 * @returns {{dGamma: number[]|null, dBeta: number[]|null, dX: number[][]|null}}
 *          De gradiënten; bij fout alle velden null (stijl als computeGradients).
 */
export function computeLayerNormGradients({ X, params, dOutput, eps = LAYER_NORM_EPS }) {
    const nulls = { dGamma: null, dBeta: null, dX: null };

    // -- Validatie: vormen moeten matchen met de forward pass --
    if (!Array.isArray(X) || X.length === 0 || !Array.isArray(X[0]) || X[0].length === 0) {
        console.error("Fout: computeLayerNormGradients kreeg een lege of ongeldige X.");
        return nulls;
    }
    const d = X[0].length;
    if (!isValidLayerNormParams(params, d)) {
        console.error(`Fout: LayerNorm-parameters (gamma, beta) moeten elk een finite vector [${d}] zijn.`);
        return nulls;
    }
    if (!Array.isArray(dOutput) || dOutput.length !== X.length ||
        !dOutput.every(row => Array.isArray(row) && row.length === d)) {
        console.error(`Fout: dOutput moet [${X.length} × ${d}] zijn (n = X-lengte, d = X-breedte).`);
        return nulls;
    }

    const n = X.length;
    const dGamma = new Array(d).fill(0);
    const dBeta = new Array(d).fill(0);
    const dX = Array.from({ length: n }, () => new Array(d).fill(0));

    for (let i = 0; i < n; i++) {
        // Tussenresultaten van de forward pass, opnieuw puur uit X[i].
        const mean = X[i].reduce((sum, v) => sum + v, 0) / d;
        const variance = X[i].reduce((sum, v) => sum + (v - mean) ** 2, 0) / d;
        const rstd = 1 / Math.sqrt(variance + eps);
        const xHat = X[i].map(v => (v - mean) * rstd);

        const dy = dOutput[i];
        // γ ⊙ dY — de "ruwe" foutstroom door de schaal-laag heen.
        const c = dy.map((v, j) => params.gamma[j] * v);
        const cMean = c.reduce((s, v) => s + v, 0) / d;
        const cXHatMean = c.reduce((s, v, j) => s + v * xHat[j], 0) / d;

        for (let j = 0; j < d; j++) {
            dGamma[j] += dy[j] * xHat[j];
            dBeta[j] += dy[j];
            dX[i][j] = rstd * (c[j] - cMean - xHat[j] * cXHatMean);
        }
    }

    return { dGamma, dBeta, dX };
}

/**
 * BEREKEN DE GRADIENTEN VAN DE FEED-FORWARD-LAAG (zie FeedForward.js).
 *
 * De forward pass was:
 *   z = X · W₁                 [n × dHidden]  (omhoog projecteren)
 *   g = GELU(z)                [n × dHidden]  (non-lineariteit)
 *   output = g · W₂            [n × dModel]   (omlaag projecteren)
 *
 * Gegeven de foutstroom dOut t.o.v. de output geldt de kettingregel:
 *
 *   dW₂   = gᵀ · dOut                     [dHidden × dModel]
 *   dg    = dOut · W₂ᵀ                    [n × dHidden]
 *   dz    = dg ⊙ GELU'(z)                 ← de backward door de non-lineariteit
 *   dW₁   = Xᵀ · dz                       [dModel × dHidden]
 *   dX    = dz · W₁ᵀ                      [n × dModel]
 *
 * Net als de andere backward-functies herberekent deze functie de
 * tussenresultaten (z, g) puur uit de input — stateless, geen caching.
 *
 * @param {Object} args
 * @param {number[][]} args.input - De input-matrix [n × dModel] (de LN₂-uit,
 *                                   in het blok: genormaliseerde h₁).
 * @param {number[][]} args.dOutput - De foutstroom t.o.v. de output [n × dModel].
 * @param {{w1: number[][], w2: number[][]}} args.weights - De FFN-gewichten.
 * @returns {{dW1: number[][]|null, dW2: number[][]|null, dX: number[][]|null}}
 *          De gradiënten; bij fout alle velden null (stijl als computeGradients).
 */
export function computeFeedForwardGradients({ input, dOutput, weights }) {
    const nulls = { dW1: null, dW2: null, dX: null };

    // -- Validatie: vormen moeten matchen met de forward pass --
    if (!Array.isArray(input) || input.length === 0 || !Array.isArray(input[0]) || input[0].length === 0) {
        console.error("Fout: computeFeedForwardGradients kreeg een lege of ongeldige input.");
        return nulls;
    }
    const n = input.length;
    const d = input[0].length;
    if (!Array.isArray(dOutput) || dOutput.length !== n ||
        !dOutput.every(row => Array.isArray(row) && row.length === d)) {
        console.error(`Fout: dOutput moet [${n} × ${d}] zijn (n = input-lengte, d = input-breedte).`);
        return nulls;
    }
    const w1 = weights ? weights.w1 : null;
    const w2 = weights ? weights.w2 : null;
    if (!Array.isArray(w1) || w1.length !== d || !w1.every(row => Array.isArray(row) && row.length > 0)) {
        console.error(`Fout: feed-forward-gewicht 'w1' moet een matrix [${d} × dHidden] zijn.`);
        return nulls;
    }
    const h = w1[0].length;
    if (!Array.isArray(w2) || w2.length !== h || !w2.every(row => Array.isArray(row) && row.length === d)) {
        console.error(`Fout: feed-forward-gewicht 'w2' moet een matrix [${h} × ${d}] zijn.`);
        return nulls;
    }

    // Tussenresultaten van de forward pass, opnieuw puur uit input + gewichten.
    const z = matrixMultiply(input, w1);
    if (!z) return nulls;
    const g = z.map(row => row.map(gelu));

    // 1. dW₂ = gᵀ · dOut.
    const dW2 = matrixMultiply(matrixTranspose(g), dOutput);
    if (!dW2) return nulls;

    // 2. Foutstroom terug door de non-linealiteit: dg → dz = dg ⊙ GELU'(z).
    const dg = matrixMultiply(dOutput, matrixTranspose(w2));
    if (!dg) return nulls;
    const dz = dg.map((row, i) => row.map((v, j) => v * geluDerivative(z[i][j])));

    // 3. Gradiënt van W₁: inputᵀ · foutstroom erop.
    const dW1 = matrixMultiply(matrixTranspose(input), dz);
    if (!dW1) return nulls;

    // 4. Foutstroom terug naar de input: dz · W₁ᵀ.
    const dX = matrixMultiply(dz, matrixTranspose(w1));
    if (!dX) return nulls;

    return { dW1, dW2, dX };
}