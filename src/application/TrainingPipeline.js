/**
 * TrainingPipeline.js - DE SPELMAN: STAPPEN VAN EEN KLEIN TAALMODEL.
 *
 * DIT BESTAND IS DE "USE CASE" LAAG (in DDD-termen: de applicatielaag).
 * Het orkestreert de domein-onderdelen uit `src/domain/` tot een volledige run:
 *
 *   [Stap 1] Tekst → tokens          (domain/tokenizer/BpeTokenizer.js)
 *   [Stap 2] Tokens → vectoren        (domain/model/Embedding.js)
 *   [Stap 3] Posities-info toevoegen  (domain/model/PositionalEncoder.js)
 *   [Stap 4] Input + PE → X-vector    (domain/model/InputTensor.js)
 *   [Stap 5] X → attention → X + O    (domain/model/Attention.js + residual)
 *   [Stap 6] X_attn → logit-scores    (domain/model/LLMModel.js)
 *   [Stap 7] Scores → waarschijnlijkheden (domain/math/Softmax.js)
 *   [Stap 8] Beoordeling: hoe goed was de voorspelling? (domain/model/Loss.js)
 *
 * TWEE MODI (via `trainedModel`):
 *   - Zonder artifact: zoals altijd — BPE training op de corpus + willekeurige
 *     initialisatie (structuur-demo; de loss is dan toeval).
 *   - Met artifact (geladen door ModelRepository, opgeslagen door `npm run train`):
 *     het vocabulaire, de embeddings, W, b én de attention-gewichten Wq/Wk/Wv
 *     komen uit het JSON-bestand. De pipeline toont dan de werkelijke,
 *     getrainde prestatie van het model.
 *
 * WAAROM APART? Zo blijft "de theorie" (domain) los van "de run" (application)
 * en "de output" (presentation). Je kunt de pipeline draaien zonder de output
 * aan te passen, en de domein-code testen zonder een run te starten.
 */

import { BPETokenizer, greedyLongestMatch } from '../domain/tokenizer/BpeTokenizer.js';
import { Vocabulary } from '../domain/tokenizer/Vocabulary.js';
import { createPositionalEncoding } from '../domain/model/PositionalEncoder.js';
import { initializeEmbeddingMatrix, createEmbeddingsFromRecord } from '../domain/model/Embedding.js';
import { generateInputTensor } from '../domain/model/InputTensor.js';
import { LLMModel } from '../domain/model/LLMModel.js';
import { createAttentionWeights, attentionForward } from '../domain/model/Attention.js';
import { addMatrices } from '../domain/math/Matrix.js';
import { crossEntropyLoss } from '../domain/model/Loss.js';

/**
 * Voert de volledige mini-LLM-pipeline uit op de gegeven corpus en testtekst.
 *
 * @param {Object} options
 * @param {string} options.corpus - De trainingscorpus (tekst). Alleen nodig in
 *        de fallback-modus (geen `trainedModel`); in de getrainde-modus wordt
 *        het vocabulaire uit het artifact gebruikt.
 * @param {string} options.testText - De tekst die getokeniseerd en beoordeeld wordt.
 * @param {number} options.dModel - Dimensie van de embeddings (even getal).
 * @param {number} options.maxSequenceLength - Maximale sequentie-lengte.
 * @param {number} options.maxVocabSize - Maximum vocabulairegrootte (BPE).
 * @param {number} options.bpeMinimalMaxCount - Minimale paar-frequentie om door te mergen.
 * @param {Object|null} [options.trainedModel=null] - Optioneel: een door
 *        `ModelRepository.loadTrainedModel` geladen artifact
 *        ({dModel, vocabulary, embeddings, weights, bias, attentionWeights}).
 *        Bij opgave gebruikt de pipeline dat in plaats van BPE-training +
 *        willekeurige initialisatie.
 * @returns {{ loss: number|NaN, tokenSequence: string[] }} Resultaat voor de caller.
 */
export function runPipeline({ corpus, testText, dModel = 64, maxSequenceLength = 100, maxVocabSize = 1200, bpeMinimalMaxCount = 2, trainedModel = null }) {
    console.log("=======================================");
    console.log("🚀 START POC PIPELINE");
    console.log("=======================================");
    if (trainedModel) {
        console.log("   → MODUS: GETRAINDEMODEL (artifact geladen uit JSON)");
    } else {
        console.log("   → MODUS: willekeurige initialisatie (alleen structuur-demo)");
    }

    // 1. Tokenisatie — met het geladen vocabulaire, of door BPE te trainen.
    let vocabulary;
    let tokenSequence;
    if (trainedModel) {
        console.log("\n--- Stap 1: Tokenisatie (geladen vocabulaire) ---");
        vocabulary = new Vocabulary(trainedModel.vocabulary);
        tokenSequence = greedyLongestMatch(vocabulary.toArray(), testText);
    } else {
        console.log("\n--- Stap 1: Tokenisatie (BPE-training op de corpus) ---");
        const tokenizer = new BPETokenizer(corpus, maxVocabSize);
        tokenizer.train(corpus, bpeMinimalMaxCount);
        vocabulary = tokenizer.getVocabulary();
        tokenSequence = tokenizer.tokenizeText(vocabulary.toArray(), testText);
    }

    // 2. Initialisatie van Embeddings en PE Matrix
    console.log("\n--- Initialisatie ---");
    let embeddingMatrix;
    if (trainedModel) {
        embeddingMatrix = createEmbeddingsFromRecord(vocabulary.toArray(), dModel, trainedModel.embeddings);
        console.log(`   → Getrainde embeddings geladen: ${embeddingMatrix.size} tokens × ${dModel} dimensies`);
    } else {
        embeddingMatrix = initializeEmbeddingMatrix(vocabulary.toArray(), dModel);
    }
    const positionalEncodingMatrix = createPositionalEncoding(maxSequenceLength, dModel);

    // ATTENTIE-GEWICHTEN (Wq, Wk, Wv): uit het artifact (getrainde modus) of
    // willekeurig geïnitieerd (demo-modus). Zelfde vorm als in TrainingLoop.js.
    let attentionWeights;
    if (trainedModel) {
        attentionWeights = trainedModel.attentionWeights;
        console.log(`   → Attention-gewichten (Wq, Wk, Wv) geladen: elk ${dModel} × ${dModel}`);
    } else {
        attentionWeights = createAttentionWeights(dModel);
        console.log("   → Attention-gewichten willekeurig geïnitieerd (structuur-demo).");
    }

    // 3. Genereren van de Input Tensor X (E + PE). Het domein gooit bij
    //    ongeldige invoer; de applicatielaag beslist hoe te reageren.
    console.log("\n--- Input Voorbereiding ---");
    let inputTensorX;
    try {
        inputTensorX = generateInputTensor(tokenSequence, embeddingMatrix, positionalEncodingMatrix);
    } catch (err) {
        console.error(`❌ Fout: input-tensor kon niet gegenereerd worden: ${err.message}`);
        return { loss: NaN, tokenSequence };
    }

    console.log("✅ Succesvol! De input tensor X is gegenereerd.");
    console.log("   -> Eerste Input Vector (E+PE) (Eerste 5 dims):", inputTensorX[0].slice(0, 5));

    // 4. ATTENTIE-LAAG: elke positie kijkt alleen naar eerdere posities
    //    (causaal masker), en de RESIDUAL X + O zorgt dat de eigen embedding
    //    en positie-info nooit verloren gaan.
    console.log("\n--- Attention-Laag ---");
    const { output: attnOutput, attention } = attentionForward(inputTensorX, attentionWeights);
    if (!attnOutput || !attention) {
        console.error("❌ Fout: attention forward pass mislukt.");
        return { loss: NaN, tokenSequence };
    }
    const xAttn = addMatrices(inputTensorX, attnOutput);
    if (!xAttn) {
        console.error("❌ Fout: residual (X + O) kon niet berekend worden.");
        return { loss: NaN, tokenSequence };
    }
    console.log("✅ Succesvol! Attention berekend (causaal masker toegepast).");
    // Educative blik: naar welke positie kijkt de LAATSTE positie het meest?
    // Dat is precies de positie die het volgende token voorspelt.
    const lastRow = attention[attention.length - 1];
    const lastMax = Math.max(...lastRow);
    console.log(`   -> Laatste positie kijkt het meest naar positie ${lastRow.indexOf(lastMax)} (kans ${lastMax.toFixed(3)})`);

    // 5. Model Forward Pass — met getrainde W/b indien aanwezig.
    let model;
    if (trainedModel) {
        model = new LLMModel(dModel, vocabulary.size, Math.random, {
            weights: trainedModel.weights,
            bias: trainedModel.bias
        });
        console.log("\n--- Model Forward Pass ---");
        console.log("   → Gewichten (W, b) geladen uit het opgeslagen model.");
    } else {
        model = new LLMModel(dModel, vocabulary.size);
        console.log("\n--- Model Forward Pass ---");
    }
    const { probabilities } = model.forwardPass(xAttn);

    if (!probabilities) {
        console.error("Fout bij de forward pass.");
        return { loss: NaN, tokenSequence };
    }

    console.log("✅ Succesvol! Forward pass voltooid.");
    console.log(`   -> Waarschijnlijkheid van Eerste Token (Softmax): ${probabilities[0].slice(0, 5)}...`);

    // 6. Bereken de Loss: NEXT-TOKEN prediction — op positie i voorspelt het
    //    model het token tᵢ₊₁ (targets 1 opgeschoven). Dat is exact dezelfde
    //    meting als de leer-lus in TrainingLoop.js gebruikt, zodat "npm start"
    //    en "npm run train" over dezelfde schaal praten. De laatste positie
    //    heeft geen volgend token en telt dus niet mee.
    if (tokenSequence.length < 2) {
        console.error("❌ Fout: testtekst levert minder dan 2 tokens op — geen (input, target)-paar.");
        return { loss: NaN, tokenSequence };
    }
    const lossProbabilities = probabilities.slice(0, -1);
    const trueTokenIndices = tokenSequence.slice(1).map(token => vocabulary.indexOf(token));
    const loss = crossEntropyLoss(lossProbabilities, trueTokenIndices);
    console.log(`\n--- METING ---`);
    console.log(`✅ Cross-Entropy Loss: ${loss.toFixed(4)} (Laag is beter)`);

    return { loss, tokenSequence };
}