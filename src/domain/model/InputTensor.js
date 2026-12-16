/**
 * InputTensor.js - STAP 4 VAN DE LLM-PIPELINE: input-tensor X = E + PE bouwen.
 *
 * WAT DOET DIT BESTAND?
 * Bouwt de input-matrix X van het model: per token de embedding-vector plus
 * de positie-encoding-vector. Dit is de *definitie* van wat model-input is —
 * een domeinregel, vandaar dat deze pure transformatie in de domein-laag staat
 * (en niet in de applicatielaag, die alleen orkestreert).
 *
 * WAAROM APART? Zowel de demo-pipeline (TrainingPipeline.js) als de leer-lus
 * (TrainingLoop.js) hebben deze input nodig. Het domein beslist HOE elke stap
 * werkt; de applicatielaag beslist WELKE stap wanneer volgt.
 *
 * FOUTAFHANDELING: dit domein gooit bij ongeldige invoer (consistent met
 * Embedding.js) — de applicatielaag beslist hoe fouten getoond worden.
 */

import { addVectors } from '../math/Matrix.js';

/**
 * Bouwt de input-tensor X op: per token de embedding + de positie-encoding.
 *
 * @param {string[]} tokenSequence - De tokenreeks (uit de tokenizer).
 * @param {Map<string, number[]>} embeddingMatrix - Map van token → embedding-vector.
 * @param {number[][]} positionalEncodingMatrix - PE-matrix [maxLen x dModel].
 * @returns {number[][]} Input-matrix [sequentie-lengte x dModel].
 * @throws {RangeError} Als de sequentie langer is dan de PE-matrix.
 * @throws {Error} Als een token geen embedding heeft of een positie geen PE-vector.
 */
export function generateInputTensor(tokenSequence, embeddingMatrix, positionalEncodingMatrix) {
    if (tokenSequence.length > positionalEncodingMatrix.length) {
        throw new RangeError(
            `Sequentie (${tokenSequence.length} tokens) is langer dan de PE-matrix (${positionalEncodingMatrix.length} posities).`
        );
    }

    const inputTensorX = [];
    for (let i = 0; i < tokenSequence.length; i++) {
        const token = tokenSequence[i];
        const embeddingVector = embeddingMatrix.get(token);
        const peVector = positionalEncodingMatrix[i];

        if (!embeddingVector) {
            throw new Error(`Token '${token}' heeft geen embedding (staat niet in het vocabulaire?).`);
        }
        if (!peVector) {
            throw new Error(`Geen positie-encoding gevonden voor positie ${i}.`);
        }

        // CRUCIAAL: gebruik de domein-math-module voor element-wise optellen (E + PE)
        const combinedVector = addVectors(embeddingVector, peVector);
        if (combinedVector === null) {
            throw new Error(`Embedding en PE van positie ${i} hebben verschillende lengtes.`);
        }
        inputTensorX.push(combinedVector);
    }
    return inputTensorX;
}
