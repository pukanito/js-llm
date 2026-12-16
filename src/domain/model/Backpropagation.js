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
 * WAAROM EEN APART DOMEIN-BESTAND? De gradiëntformules zijn kern-theorie uit
 * machine learning (niet generieke lineaire algebra), en ze zijn puur: same
 * input → same output, geen neveneffecten. Perfect testbaar — zie de
 * "gradient check"-tests in tests/domain/Backpropagation.test.js.
 *
 * THEORIE: zie docs/LLM_Theory.md ("Backpropagation en SGD") en
 * docs/GLOSSARY.md onder "Backpropagation".
 */

import { matrixMultiply, matrixTranspose } from '../math/Matrix.js';
import { crossEntropyGradient } from './Loss.js';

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