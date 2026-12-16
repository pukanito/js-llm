/**
 * TrainingPipeline.js - DE SPELMAN: STAPPEN VAN EEN KLEIN TAALMODEL.
 *
 * DIT BESTAND IS DE "USE CASE" LAAG (in DDD-termen: de applicatielaag).
 * Het orkestreert de domein-onderdelen uit `src/domain/` tot een volledige run:
 *
 *   [Stap 1] Tekst → tokens          (domain/tokenizer/BpeTokenizer.js)
 *   [Stap 2] Tokens → vectoren        (domain/model/Embedding.js)
 *   [Stap 3] Posities-info toevoegen  (domain/model/PositionalEncoder.js)
 *   [Stap 4] Input + PE → X-vector    (domain/math/Matrix.js: addVectors)
 *   [Stap 5] X → logit-scores         (domain/model/LLMModel.js)
 *   [Stap 6] Scores → waarschijnlijkheden (domain/math/Softmax.js)
 *   [Stap 7] Beoordeling: hoe goed was de voorspelling? (domain/model/Loss.js)
 *
 * WAAROM APART? Zo blijft "de theorie" (domain) los van "de run" (application)
 * en "de output" (presentation). Je kunt de pipeline draaien zonder de output
 * aan te passen, en de domein-code testen zonder een run te starten.
 */

import { BPETokenizer } from '../domain/tokenizer/BpeTokenizer.js';
import { createPositionalEncoding } from '../domain/model/PositionalEncoder.js';
import { initializeEmbeddingMatrix } from '../domain/model/Embedding.js';
import { LLMModel } from '../domain/model/LLMModel.js';
import { addVectors } from '../domain/math/Matrix.js';
import { crossEntropyLoss } from '../domain/model/Loss.js';

/**
 * Bouwt de input-tensor X op: per token de embedding + de positie-encoding.
 *
 * Wordt gebruikt door ZOWEL de demo-pipeline (runPipeline) als de training
 * loop (TrainingLoop.js) — vandaar dat deze functie hier gedeeld is.
 *
 * @param {string[]} tokenSequence - De tokenreeks uit de tokenizer.
 * @param {Map<string, number[]>} embeddingMatrix - Token → embedding-vector.
 * @param {number[][]} positionalEncodingMatrix - PE-matrix [maxLen x dModel].
 * @returns {number[][]|null} Input-matrix [sequentie-lengte x dModel], of null bij fout.
 */
export function generateInputTensor(tokenSequence, embeddingMatrix, positionalEncodingMatrix) {
    if (tokenSequence.length > positionalEncodingMatrix.length) {
        console.error("Fout: Sequentie is langer dan MaxSeqLen.");
        return null;
    }

    const inputTensorX = [];
    for (let i = 0; i < tokenSequence.length; i++) {
        const token = tokenSequence[i];
        const embeddingVector = embeddingMatrix.get(token);
        const peVector = positionalEncodingMatrix[i];

        if (!embeddingVector || !peVector) {
            console.error(`Token '${token}' niet gevonden in vocabulary.`);
            return null;
        }

        // CRUCIAAL: gebruik de domein-math-module voor element-wise optellen (E + PE)
        const combinedVector = addVectors(embeddingVector, peVector);
        if (combinedVector === null) return null; // Foutafhandeling van Matrix.js
        inputTensorX.push(combinedVector);
    }
    return inputTensorX;
}

/**
 * Voert de volledige mini-LLM-pipeline uit op de gegeven corpus en testtekst.
 *
 * @param {Object} options
 * @param {string} options.corpus - De trainingscorpus (tekst).
 * @param {string} options.testText - De tekst die getokeniseerd en beoordeeld wordt.
 * @param {number} options.dModel - Dimensie van de embeddings (even getal).
 * @param {number} options.maxSequenceLength - Maximale sequentie-lengte.
 * @param {number} options.maxVocabSize - Maximum vocabulairegrootte (BPE).
 * @param {number} options.bpeMinimalMaxCount - Minimale paar-frequentie om door te mergen.
 * @returns {{ loss: number|NaN, tokenSequence: string[] }} Resultaat voor de caller.
 */
export function runPipeline({ corpus, testText, dModel = 64, maxSequenceLength = 100, maxVocabSize = 1200, bpeMinimalMaxCount = 2 }) {
    console.log("=======================================");
    console.log("🚀 START POC PIPELINE");
    console.log("=======================================");

    // 1. Tokenisatie (Leidt tot vocabulaire en tokenreeks)
    const tokenizer = new BPETokenizer(corpus, maxVocabSize);
    tokenizer.train(corpus, bpeMinimalMaxCount);
    const tokenSequence = tokenizer.tokenizeText(tokenizer.getVocabulary().toArray(), testText);

    // 2. Initialisatie van Embeddings en PE Matrix
    const vocabulary = tokenizer.getVocabulary().toArray();
    console.log("\n--- Initialisatie ---");
    const embeddingMatrix = initializeEmbeddingMatrix(vocabulary, dModel);
    const positionalEncodingMatrix = createPositionalEncoding(maxSequenceLength, dModel);

    // 3. Genereren van de Input Tensor X (E + PE)
    console.log("\n--- Input Voorbereiding ---");
    const inputTensorX = generateInputTensor(tokenSequence, embeddingMatrix, positionalEncodingMatrix);

    if (!inputTensorX) {
        console.log("❌ Fout: Pipeline kon niet voltooid worden door tokenisatie- of vocabulairefouten.");
        return { loss: NaN, tokenSequence };
    }

    console.log("✅ Succesvol! De input tensor X is gegenereerd.");
    console.log("   -> Eerste Input Vector (E+PE) (Eerste 5 dims):", inputTensorX[0].slice(0, 5));

    // 4. Model Forward Pass (Simulatie)
    const model = new LLMModel(dModel, vocabulary.length);
    console.log("\n--- Model Forward Pass ---");
    const { probabilities } = model.forwardPass(inputTensorX);

    if (!probabilities) {
        console.error("Fout bij de forward pass.");
        return { loss: NaN, tokenSequence };
    }

    console.log("✅ Succesvol! Forward pass voltooid.");
    console.log(`   -> Waarschijnlijkheid van Eerste Token (Softmax): ${probabilities[0].slice(0, 5)}...`);

    // 5. Bereken de Loss met de ware indices en waarschijnlijkheden
    const trueTokenIndices = tokenSequence.map(token => tokenizer.getTokenIndex(token));
    const loss = crossEntropyLoss(probabilities, trueTokenIndices);
    console.log(`\n--- METING ---`);
    console.log(`✅ Cross-Entropy Loss: ${loss.toFixed(4)} (Laag is beter)`);

    return { loss, tokenSequence };
}