/**
 * Model.js - Definitie van de neurale netwerkarchitectuur (forward pass).
 */

// Gebruikt MathUtils voor lineaire algebra
import { matrixMultiply, addVectors, softmax } from './MathUtils.js';


export class LLMModel {
    constructor(dModel, vocabSize) {
        this.dModel = dModel; // Input/Output dimensie van de laag (bijv. 64)
        this.vocabSize = vocabSize; // Grootte van het vocabulaire (aantal mogelijke outputs)

        // Initialiseer gewichten W: [dModel x vocabSize] -> Dit is de mapping naar alle tokens
        // Initialiseer bias B: [1 x vocabSize]
        const weightDim = dModel; 
        const outputDim = vocabSize;

        // Gewichten (W) initialiseren met kleine willekeurige waarden
        this.weights = Array(weightDim).fill(0).map(() => 
            Array(outputDim).fill(0).map(() => (Math.random() * 0.2) - 0.1)
        );

        // Bias B initialiseren
        this.bias = Array(outputDim).fill(0).map(() => (Math.random() * 0.2) - 0.1);
    }

    /**
     * Simuleert de forward pass: Logits = X @ W + B
     * @param {Array<Array<number>>} inputTensorX - De positioneel geëncodeerde input (X).
     * @returns {{logits: Array<Array<number>>, probabilities: Array<Array<number>>}} Het resultaat.
     */
    forwardPass(inputTensorX) {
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