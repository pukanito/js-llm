/**
 * index.js - De PIPELINE-ORKESTRATOR: hoe de losse bouwstenen samenkomen.
 *
 * DIT BESTAND TOONT DE VOLLEDIGE STROOM VAN EEN KLEIN TAALMODEL:
 *
 *   [Stap 1] Tekst → tokens          (Tokenizer.js / BPE)
 *   [Stap 2] Tokens → vectoren        (EmbeddingManager.js)
 *   [Stap 3] Posities-info toevoegen  (PositionalEncoder.js: sinusgolven)
 *   [Stap 4] Input + PE → X-vector    (element-wise optellen)
 *   [Stap 5] X → logit-scores         (Model.js: matrixvermenigvuldiging)
 *   [Stap 6] Scores → waarschijnlijkheden (softmax, MathUtils.js)
 *   [Stap 7] Beoordeling: hoe goed was de voorspelling? (cross-entropy loss)
 *
 * Zonder deze file zou je de losse onderdelen wel hebben, maar niet zien
 * HOE ze samen een (mini-)LLM vormen.
 */

import { BPETokenizer } from './Tokenizer.js';
import { createPositionalEncoding } from './PositionalEncoder.js';
import { initializeEmbeddingMatrix } from './EmbeddingManager.js';
import { LLMModel } from './Model.js';
import { addVectors, crossEntropyLoss } from './MathUtils.js';

// --- Configuratie ---
const CORPUS = `
De Cyclus van Aethel [EOS]
In de verre toekomst, waar steden zweefden tussen wolken en planeten, begon de cyclus van Aethel. De overgebleven mensheid leefde in bioluminescente domeinen, afhankelijk van energie uit zonne- en maanstraling. Technologie was niet langer een doel op zich, maar een middel voor harmonie met het ecosysteem. [EOS]
Elke domein had zijn eigen unieke bio-signatuur, een chemische handtekening die hun stabiliteit garandeerde. De centrale AI, bekend als 'Oracle', monitorde deze signalen en zorgde ervoor dat geen enkele domein te ver afweek van de globale balans. [EOS]
Een jonge onderzoeker genaamd Lyra ontdekte een anomalie bij Domein 7. Het signatuurpatroon was onbekend, niet gecorreleerd met bekende energiebronnen of biologische processen. Dit suggereerde iets nieuws in het systeem. [EOS]
Lyra reisde naar de rand van het domein om verder onderzoek te doen. De atmosfeer daar was vreemd; een mengeling van ozon en zachte, bioluminescente gloed. Het leek alsof de technologie en de natuur elkaar niet vervingen, maar complementeerden. [EOS]
De Oracle reageerde met terughoudendheid, want het systeem functioneerde al eeuwen perfect. Lyra overtuigde haar supervisors dat deze anomalie een kans was op fundamenteel nieuwe kennis, niet alleen een storing. [EOS]
Zij vond in Domein 7 artefacten van een verloren beschaving, technologie die veel ouder en organischer dan de huidige zonne-maan energie. Dit suggereerde een cyclisch patroon, waarbij oude technieken werden geheractiveerd door ecologische noodzaak. [EOS]
De ontdekking leidde tot een herziening van het Aethel-principe: technologie dient niet alleen stabiliteit, maar ook evolutionaire groei. De cyclus was dus niet statisch, maar dynamisch en adaptief. [EOS]
`;

// --- Helper Functies ---
function generateInputTensor(tokenSequence, embeddingMatrix, positionalEncodingMatrix) {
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

        // CRUCIAAL: Gebruik MathUtils voor element-wise optellen (E + PE)
        const combinedVector = addVectors(embeddingVector, peVector);
        if (combinedVector === null) return null; // Foutafhandeling van MathUtils
        inputTensorX.push(combinedVector);
    }
    return inputTensorX;
}

// --- Configuratie ---
const MAX_LEN = 100;
const D_MODEL = 64;

// --- Pipeline Uitvoering ---
function runPOC() {
    console.log("=======================================");
    console.log("🚀 START POC PIPELINE");
    console.log("=======================================");

    // 1. Tokenisatie (Leidt tot vocabulaire en tokenreeks)
    const tokenizer = new BPETokenizer(CORPUS, 1200);
    tokenizer.train(CORPUS, 2);
    const testText = "De blauwe bal ligt op het grasveld.";
    const tokenSequence = tokenizer.tokenizeText(tokenizer.finalTokenSet, testText);

    // 2. Initialisatie van Embeddings en PE Matrix
    const vocabulary = Array.from(tokenizer.finalTokenSet);
    console.log("\n--- Initialisatie ---");
    const embeddingMatrix = initializeEmbeddingMatrix(vocabulary, D_MODEL);
    const positionalEncodingMatrix = createPositionalEncoding(MAX_LEN, D_MODEL);

    // 3. Genereren van de Input Tensor X (E + PE)
    console.log("\n--- Input Voorbereiding ---");
    const inputTensorX = generateInputTensor(tokenSequence, embeddingMatrix, positionalEncodingMatrix);

    if (inputTensorX) {
        console.log("✅ Succesvol! De input tensor X is gegenereerd.");
        // Toon de eerste rij van de uiteindelijke input vector (E + PE)
        console.log("   -> Eerste Input Vector (E+PE) (Eerste 5 dims):", inputTensorX[0].slice(0, 5));

        // 4. Model Forward Pass (Simulatie)
        const model = new LLMModel(D_MODEL, vocabulary.length);
        console.log("\n--- Model Forward Pass ---");
        const { logits, probabilities } = model.forwardPass(inputTensorX);

        if (probabilities) {
            // 1. Bepaal de ware token indices voor de testsequentie
            //    Gebruik de tokenizer-API (getTokenIndex) i.p.v. internals.
            const trueTokenIndices = tokenSequence.map(token => tokenizer.getTokenIndex(token));

            // De output is een waarschijnlijkheidsverdeling over het gehele vocabulaire voor elke positie in de sequentie.
            console.log("✅ Succesvol! Forward pass voltooid.");
            console.log(`   -> Waarschijnlijkheid van Eerste Token (Softmax): ${probabilities[0].slice(0, 5)}...`);

            // 2. Bereken de Loss met de ware indices en waarschijnlijkheden
            const loss = crossEntropyLoss(probabilities, trueTokenIndices);
            console.log(`\n--- METING ---`);
            console.log(`✅ Cross-Entropy Loss: ${loss.toFixed(4)} (Laag is beter)`);

        } else {
             console.error("Fout bij de forward pass.");
        }
    } else {
        console.log("❌ Fout: Pipeline kon niet voltooid worden door tokenisatie- of vocabulairefouten.");
    }
}

runPOC();
