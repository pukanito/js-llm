/**
 * LLMModel.js - STAP 4-6 VAN DE LLM-PIPELINE: de eigenlijke "hersenen".
 *
 * WAT DOET DIT BESTAND?
 * Eén enkel lineair laagje (gewichten + bias) dat de input-vector
 * omzet in scores voor élk token in het vocabulaire, en die omzet in
 * waarschijnlijkheden via softmax. In een échte transformer zit hier een
 * stapel self-attention-lagen + feed-forward netwerken, maar de basisprincipes
 * zijn identisch: in → matrixvermenigvuldiging → softmax.
 *
 * IMPORTANT: bij een PURE forward-pass-run (zoals `runPipeline`) zijn de
 * gewichten willekeurig. Het model ZELF leert echter wél: koppel
 * `Backpropagation.computeGradients` + `optimizer/SGD` aan deze gewichten
 * (zie `application/TrainingLoop.js`) en de loss daalt over de epochs.
 */

// Gebruikt de domein-math-module voor lineaire algebra
import { matrixMultiply, addVectors } from '../math/Matrix.js';
import { softmax } from '../math/Softmax.js';


export class LLMModel {
    /**
     * @param {number} dModel - Dimensie van de input-vectoren (embeddings + PE).
     * @param {number} vocabSize - Grootte van het vocabulaire (aantal output-klassen).
     * @param {function(): number} [rng=Math.random] - Generator voor willekeurige
     *        initialisatie. Geef `createRng(seed)` voor reproduceerbare runs.
     * @param {{weights: number[][], bias: number[]}} [pretrained=null] - Optioneel:
     *        AL getrainde gewichten (bijv. geladen uit JSON door ModelRepository
     *        en doorgegeven door TrainingPipeline). Bij opgave wordt er GEEN
     *        willekeurige initialisatie uitgevoerd; de dimensies worden gevalideerd.
     */
    constructor(dModel, vocabSize, rng = Math.random, pretrained = null) {
        if (!Number.isInteger(dModel) || dModel <= 0) {
            throw new RangeError(`dModel moet een positief geheel getal zijn, kreeg: ${dModel}`);
        }
        if (!Number.isInteger(vocabSize) || vocabSize <= 0) {
            throw new RangeError(`vocabSize moet een positief geheel getal zijn, kreeg: ${vocabSize}`);
        }
        this.dModel = dModel; // Input/Output dimensie van de laag (bijv. 64)
        this.vocabSize = vocabSize; // Grootte van het vocabulaire (aantal mogelijke outputs)

        if (pretrained) {
            // --- Getraind pad: bestaande W/b overnemen i.p.v. willekeurig initialiseren.
            const { weights, bias } = pretrained;
            const shapeCorrect = Array.isArray(weights) && weights.length === dModel &&
                weights.every(row => Array.isArray(row) && row.length === vocabSize);
            if (!shapeCorrect) {
                throw new RangeError(`Voorgetrainde gewichten moeten een matrix [${dModel} × ${vocabSize}] zijn.`);
            }
            if (!Array.isArray(bias) || bias.length !== vocabSize) {
                throw new RangeError(`Voorgetrainde bias moet lengte ${vocabSize} hebben, kreeg ${Array.isArray(bias) ? bias.length : 'geen array'}.`);
            }
            this.weights = weights;
            this.bias = bias;
            return;
        }

        // Initialiseer gewichten W: [dModel x vocabSize] -> Dit is de mapping naar alle tokens
        // Initialiseer bias B: [1 x vocabSize]
        const weightDim = dModel;
        const outputDim = vocabSize;

        // Gewichten (W) initialiseren met kleine willekeurige waarden
        this.weights = Array(weightDim).fill(0).map(() =>
            Array(outputDim).fill(0).map(() => (rng() * 0.2) - 0.1)
        );

        // Bias B initialiseren
        this.bias = Array(outputDim).fill(0).map(() => (rng() * 0.2) - 0.1);
    }

    /**
     * FORWARD PASS: van input-vector naar voorspelling per token.
     *
     * STAPPEN (zie ook GLOSSARY.md "Forward pass" en "Logits"):
     *   1. logits = X @ W   (matrixvermenigvuldiging: elke input-vector wordt
     *                         een score-vector van lengte vocabSize)
     *   2. + bias           (optionele verschuiving per output-token)
     *   3. softmax         (scores → waarschijnlijkheden die optellen tot 1.0)
     *
     * @param {number[][]} inputTensorX - Input-matrix [sequentie-lengte × dModel].
     * @returns {{logits: number[][]|null, probabilities: number[][]|null}}
     *          Bij fout: beide null. Anders: ruwe scores en waarschijnlijkheden.
     */
    forwardPass(inputTensorX) {
        if (!Array.isArray(inputTensorX) || inputTensorX.length === 0) {
            console.error("Fout: inputTensorX is leeg of geen array.");
            return { logits: null, probabilities: null };
        }

        // 1. Bereken logits = X @ W
        const logitsMatrix = matrixMultiply(inputTensorX, this.weights);

        if (!logitsMatrix) return { logits: null, probabilities: null };

        // 2. Voeg bias toe (broadcasted over alle sequenties)
        const logitsWithBias = logitsMatrix.map(row =>
            addVectors(row, this.bias)
        );

        // 3. Pas Softmax toe om waarschijnlijkheden te krijgen
        const probabilitiesMatrix = logitsWithBias.map(row =>
            softmax(row)
        );

        return { logits: logitsWithBias, probabilities: probabilitiesMatrix };
    }
}