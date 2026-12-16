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
 *   [Stap 5] X → transformer-blok     (domain/model/TransformerBlock.js:
 *            LN₁ → attention → + → LN₂ → FFN → +)
 *   [Stap 6] h₂ → logit-scores        (domain/model/LLMModel.js)
 *   [Stap 7] Scores → waarschijnlijkheden (domain/math/Softmax.js)
 *   [Stap 8] Beoordeling: hoe goed was de voorspelling? (domain/model/Loss.js)
 *
 * TWEE MODI (via `trainedModel`):
 *   - Zonder artifact: zoals altijd — BPE training op de corpus + willekeurige
 *     initialisatie (structuur-demo; de loss is dan toeval).
 *   - Met artifact (geladen door ModelRepository, opgeslagen door `npm run train`):
 *     het vocabulaire, de embeddings, W, b én het transformer-blok (LN₁/LN₂,
 *     attention Wq/Wk/Wv en feed-forward W₁/W₂) komen uit het JSON-bestand.
 *     De pipeline toont dan de werkelijke, getrainde prestatie van het model.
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
import { createBlockParams, blockForward } from '../domain/model/TransformerBlock.js';
import { crossEntropyLoss } from '../domain/model/Loss.js';

/**
 * Voert de volledige mini-LLM-pipeline uit op de gegeven corpus en testteksten.
 *
 * @param {Object} options
 * @param {string} options.corpus - De trainingscorpus (tekst). Alleen nodig in
 *        de fallback-modus (geen `trainedModel`); in de getrainde-modus wordt
 *        het vocabulaire uit het artifact gebruikt.
 * @param {string[]} options.testTexts - De onziene teksten (één of meer) die
 *        getokeniseerd en beoordeeld worden. De EERSTE tekst doorloopt de
 *        volledige acht-staps-walkthrough; alle teksten worden geëvalueerd
 *        (testResults) en het gepoolde gemiddelde (testLoss) gerapporteerd.
 * @param {number} options.dModel - Dimensie van de embeddings (even getal).
 * @param {number} [options.dHidden=128] - Grootte van de verborgen FFN-laag
 *        (alleen relevant in de demo-modus; in de getrainde-modus komt
 *        dHidden uit het artifact).
 * @param {number} options.maxSequenceLength - Maximale sequentie-lengte.
 * @param {number} options.maxVocabSize - Maximum vocabulairegrootte (BPE).
 * @param {number} options.bpeMinimalMaxCount - Minimale paar-frequentie om door te mergen.
 * @param {Object|null} [options.trainedModel=null] - Optioneel: een door
 *        `ModelRepository.loadTrainedModel` geladen artifact
 *        ({dModel, dHidden, vocabulary, embeddings, weights, bias,
 *          attentionWeights, layerNorm1, layerNorm2, feedForward}).
 *        Bij opgave gebruikt de pipeline dat in plaats van BPE-training +
 *        willekeurige initialisatie.
 * @returns {{ loss: number|NaN, tokenSequence: string[],
 *             testResults: Array<{text: string, loss: number, positions: number}>,
 *             testLoss: number|NaN }} Resultaat voor de caller. `loss` en
 *        `tokenSequence` horen bij de eerste testtekst; `testLoss` is het
 *        gepoolde (posities-gewogen) gemiddelde over alle testteksten.
 */
export function runPipeline({ corpus, testTexts, dModel = 64, dHidden = 128, maxSequenceLength = 100, maxVocabSize = 1200, bpeMinimalMaxCount = 2, trainedModel = null }) {
    console.log("=======================================");
    console.log("🚀 START POC PIPELINE");
    console.log("=======================================");

    // Fail-fast op de testteksten: zonder bruikbare tekst is er niets te tonen.
    if (!Array.isArray(testTexts) || testTexts.length === 0 ||
        !testTexts.every(text => typeof text === 'string' && text.trim().length > 0)) {
        console.error("❌ Fout: testTexts moet een niet-lege array zijn van niet-lege teksten.");
        return { loss: NaN, tokenSequence: [], testResults: [], testLoss: NaN };
    }
    if (trainedModel) {
        console.log("   → MODUS: GETRAINDEMODEL (artifact geladen uit JSON)");
    } else {
        console.log("   → MODUS: willekeurige initialisatie (alleen structuur-demo)");
    }

    // 1. Tokenisatie — met het geladen vocabulaire, of door BPE te trainen.
    //    De walkthrough (stap 2-6) draait op de EERSTE testtekst; de overige
    //    testteksten worden onderaan (TESTSET) geëvalueerd.
    const walkthroughText = testTexts[0];
    let vocabulary;
    let tokenSequence;
    if (trainedModel) {
        console.log("\n--- Stap 1: Tokenisatie (geladen vocabulaire) ---");
        vocabulary = new Vocabulary(trainedModel.vocabulary);
        tokenSequence = greedyLongestMatch(vocabulary.toArray(), walkthroughText);
    } else {
        console.log("\n--- Stap 1: Tokenisatie (BPE-training op de corpus) ---");
        const tokenizer = new BPETokenizer(corpus, maxVocabSize);
        tokenizer.train(corpus, bpeMinimalMaxCount);
        vocabulary = tokenizer.getVocabulary();
        tokenSequence = tokenizer.tokenizeText(vocabulary.toArray(), walkthroughText);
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

    // TRANSFORMER-BLOK: uit het artifact (getrainde modus) of willekeurig
    // geïnitieerd (demo-modus). Zelfde structuur als in TrainingLoop.js:
    // LN₁ + attention + LN₂ + feed-forward, met twee residual-paden.
    let block;
    if (trainedModel) {
        block = {
            layerNorm1: trainedModel.layerNorm1,
            layerNorm2: trainedModel.layerNorm2,
            attention: trainedModel.attentionWeights,
            feedForward: trainedModel.feedForward
        };
        const loadedDHidden = trainedModel.dHidden ?? dHidden;
        console.log(`   → Transformer-blok geladen: LN₁/LN₂, attention (${dModel} × ${dModel}) en feed-forward (dHidden = ${loadedDHidden}).`);
    } else {
        block = createBlockParams(dModel, dHidden);
        console.log(`   → Transformer-blok willekeurig geïnitieerd (structuur-demo, dHidden = ${dHidden}).`);
    }

    // 3. Genereren van de Input Tensor X (E + PE). Het domein gooit bij
    //    ongeldige invoer; de applicatielaag beslist hoe te reageren.
    console.log("\n--- Input Voorbereiding ---");
    let inputTensorX;
    try {
        inputTensorX = generateInputTensor(tokenSequence, embeddingMatrix, positionalEncodingMatrix);
    } catch (err) {
        console.error(`❌ Fout: input-tensor kon niet gegenereerd worden: ${err.message}`);
        return { loss: NaN, tokenSequence, testResults: [], testLoss: NaN };
    }

    console.log("✅ Succesvol! De input tensor X is gegenereerd.");
    console.log("   -> Eerste Input Vector (E+PE) (Eerste 5 dims):", inputTensorX[0].slice(0, 5));

    // 4. TRANSFORMER-BLOK (het pre-LN blok uit stap C): elke positie kijkt
    //    alleen naar eerdere posities (causaal masker), de residuals h₁ = X + O
    //    en h₂ = h₁ + f zorgen dat de eigen embedding en positie-info nooit
    //    verloren gaan, en de feed-forward-laag verwerkt de verzamelde context
    //    per positie NON-LINEAIR (GELU).
    console.log("\n--- Transformer-Blok (LN₁ → attention → + → LN₂ → FFN → +) ---");
    const { output: h2, attention } = blockForward(inputTensorX, block);
    if (!h2 || !attention) {
        console.error("❌ Fout: transformer-blok forward pass mislukt.");
        return { loss: NaN, tokenSequence, testResults: [], testLoss: NaN };
    }
    console.log("✅ Succesvol! Transformer-blok berekend (causaal masker + twee residuals + non-lineaire FFN).");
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
    const { probabilities } = model.forwardPass(h2);

    if (!probabilities) {
        console.error("Fout bij de forward pass.");
        return { loss: NaN, tokenSequence, testResults: [], testLoss: NaN };
    }

    console.log("✅ Succesvol! Forward pass voltooid.");
    console.log(`   -> Waarschijnlijkheid van Eerste Token (Softmax): ${probabilities[0].slice(0, 5)}...`);

    // 6. Bereken de Loss: NEXT-TOKEN prediction — op positie i voorspelt het
    //    model het token tᵢ₊₁ (targets 1 opgeschoven). Dat is exact dezelfde
    //    meting als de leer-lus in TrainingLoop.js gebruikt (evaluateNextTokenLoss),
    //    zodat "npm start" en "npm run train" over dezelfde schaal praten: alleen
    //    posities met een BEKEND target-token tellen mee; de laatste positie
    //    heeft geen volgend token en telt dus niet mee.

    // Van probabilities + tokens naar de (gefilterde) next-token loss.
    function lossFromProbabilities(probs, tokens) {
        const lossProbabilities = probs.slice(0, -1);
        const allTargets = tokens.slice(1).map(token => vocabulary.indexOf(token));
        const validProbs = [];
        const validTargets = [];
        for (let i = 0; i < lossProbabilities.length; i++) {
            const target = allTargets[i];
            if (Number.isInteger(target) && target >= 0 && target < lossProbabilities[i].length) {
                validProbs.push(lossProbabilities[i]);
                validTargets.push(target);
            }
        }
        if (validProbs.length === 0) {
            return { loss: NaN, positions: 0 };
        }
        return { loss: crossEntropyLoss(validProbs, validTargets), positions: validProbs.length };
    }

    // Volledige forward-pass + loss voor een willekeurige tokenreeks (voor de
    // extra testteksten; de eerste tekst is hierboven stap-voor-stap doorlopen).
    function measureTokenSequence(tokens) {
        if (tokens.length < 2) {
            return { loss: NaN, positions: 0 };
        }
        let inputX;
        try {
            inputX = generateInputTensor(tokens.slice(0, tokens.length - 1), embeddingMatrix, positionalEncodingMatrix);
        } catch {
            return { loss: NaN, positions: 0 };
        }
        const { output: h2 } = blockForward(inputX, block);
        if (!h2) {
            return { loss: NaN, positions: 0 };
        }
        const { probabilities: probs } = model.forwardPass(h2);
        if (!probs) {
            return { loss: NaN, positions: 0 };
        }
        return lossFromProbabilities(probs, tokens);
    }

    if (tokenSequence.length < 2) {
        console.error("❌ Fout: eerste testtekst levert minder dan 2 tokens op — geen (input, target)-paar.");
        return { loss: NaN, tokenSequence, testResults: [], testLoss: NaN };
    }

    const walkthroughMeasurement = lossFromProbabilities(probabilities, tokenSequence);
    console.log(`\n--- METING ---`);
    console.log(`✅ Cross-Entropy Loss: ${walkthroughMeasurement.loss.toFixed(4)} (Laag is beter — ${walkthroughMeasurement.positions} bekende posities)`);

    // 7. DE TESTSET: alle testteksten evalueren met dezelfde meting. De eerste
    //    tekst is hierboven al doorlopen; de rest gaat door measureTokenSequence.
    const testResults = [{ text: walkthroughText, ...walkthroughMeasurement }];
    for (let i = 1; i < testTexts.length; i++) {
        const tokens = greedyLongestMatch(vocabulary.toArray(), testTexts[i]);
        testResults.push({ text: testTexts[i], ...measureTokenSequence(tokens) });
    }

    let weightedLoss = 0;
    let totalPositions = 0;
    for (const { loss, positions } of testResults) {
        if (Number.isFinite(loss) && positions > 0) {
            weightedLoss += loss * positions;
            totalPositions += positions;
        }
    }
    const testLoss = totalPositions > 0 ? weightedLoss / totalPositions : NaN;

    console.log(`\n--- TESTSET (${testResults.length} testteksten) ---`);
    testResults.forEach(({ text, loss, positions }, index) => {
        const weergave = Number.isFinite(loss)
            ? `${loss.toFixed(4)} (${positions} posities)`
            : 'n.v.t. (geen bekende tokens)';
        console.log(`   ${index + 1}. "${text}" → ${weergave}`);
    });
    if (Number.isFinite(testLoss)) {
        console.log(`   → Gepoold gemiddelde: ${testLoss.toFixed(4)} (${totalPositions} posities)`);
    } else {
        console.log("   → Gepoold gemiddelde: n.v.t. (geen bekende tokens)");
    }

    return { loss: walkthroughMeasurement.loss, tokenSequence, testResults, testLoss };
}