/**
 * TrainingLoop.js - DE SPELMAN (2): ECHT LEREN MET BACKPROPAGATION + SGD.
 *
 * DIT BESTAND IS DE TRAINING-USE CASE (applicatielaag, zoals
 * TrainingPipeline.js). Waar `runPipeline` de 7-staps FORWARD-PASS toont,
 * doorloopt deze functie de volledige LEER-LUS:
 *
 *   per epoch:
 *     [Vooruit]  X → attention → X+O → logits → softmax → loss
 *     [Terug]    loss → gradiënten dW, db, dE, dWq, dWk, dWv  (Backpropagation.js)
 *     [Stap]     θ ← θ - lr · ∇θ                      (optimizer/SGD.js)
 *
 * HET TRAININGDOEL: NEXT-TOKEN PREDICTION.
 * De corpus wordt opgesplitst op `[EOS]` in segmenten (verhalen). Per
 * segment geld: input is tokens [t₀ … tₙ₋₂], het model voorspelt op elke
 * positie i het token tᵢ₊₁. Dus: "geven de eerste n tokens, wat volgt er?"
 *
 * WAT LEERT HET MODEL? Drie dingen tegelijk: (1) de *betekenis-representatie*
 * per token (embeddings — want X = embedding + PE en PE is constant, dus de
 * foutstroom stroomt volledig terug naar E), (2) de *mapping naar scores*
 * (W, b van de output-laag), en (3) *wie naar wie mag kijken* (Wq, Wk, Wv
 * van de attention-laag). Woorden in dezelfde context krijgen embeddings die
 * dicht bij elkaar liggen — en de attention leert welk woord bij welk ander
 * woord "kijkt".
 *
 * FULL-BATCH SGD: per epoch worden de gradiënten van ALLE segmenten
 * opgeteld (gewogen naar hun lengte) en één keer verwerkt. Het corpus is
 * klein; mini-batches zijn voor dit POC onnodige complexiteit.
 *
 * REPRODUCEERBAARHEID: met een vaste `seed` geeft elke run exact dezelfde
 * loss-curve (gesedeerde RNG uit domain/math/random.js).
 */

import { BPETokenizer } from '../domain/tokenizer/BpeTokenizer.js';
import { createPositionalEncoding } from '../domain/model/PositionalEncoder.js';
import { initializeEmbeddingMatrix } from '../domain/model/Embedding.js';
import { generateInputTensor } from '../domain/model/InputTensor.js';
import { LLMModel } from '../domain/model/LLMModel.js';
import { computeGradients, computeAttentionGradients } from '../domain/model/Backpropagation.js';
import { createAttentionWeights, attentionForward } from '../domain/model/Attention.js';
import { crossEntropyLoss } from '../domain/model/Loss.js';
import { sgdUpdateMatrix, sgdUpdateVector } from '../domain/optimizer/SGD.js';
import { addMatrices } from '../domain/math/Matrix.js';
import { createRng } from '../domain/math/random.js';

/**
 * Splits de ruwe corpus-tekst op `[EOS]` en tokeniseert elk segment.
 * Segmenten met minder dan 2 tokens leveren geen (input, target)-paar op
 * en worden overgeslagen.
 *
 * @param {BPETokenizer} tokenizer - De getrainde BPE-tokenizer.
 * @param {string} corpusText - De ruwe corpus-tekst.
 * @returns {Array<{tokens: string[]}>} De getokeniseerde segmenten (elk ≥ 2 tokens).
 */
function buildTrainingSegments(tokenizer, corpusText) {
    const segments = [];
    for (const rawSegment of corpusText.split('[EOS]')) {
        const trimmed = rawSegment.trim();
        if (trimmed.length === 0) continue;

        const tokens = tokenizer.tokenizeText(tokenizer.getVocabulary().toArray(), trimmed);
        if (tokens.length >= 2) {
            segments.push({ tokens });
        }
    }
    return segments;
}

/**
 * Voert de volledige LEER-LUS uit: tokenize → initialiseren → epochs van
 * (forward → backward → SGD-update) → evaluatie.
 *
 * @param {Object} options
 * @param {string} options.corpus - De trainingscorpus (tekst, met [EOS]-grenzen).
 * @param {string} options.testText - Ongeziene tekst om de getrainde loss te meten.
 * @param {number} options.dModel - Dimensie van de embeddings (even getal).
 * @param {number} options.maxSequenceLength - Maximum aantal (input, target)-paren per segment.
 * @param {number} options.maxVocabSize - Maximum vocabulairegrootte (BPE).
 * @param {number} options.bpeMinimalMaxCount - Minimale paar-frequentie om door te mergen.
 * @param {number} options.epochs - Aantal volledige doorlopen door de corpus.
 * @param {number} options.learningRate - De SGD-stapgrootte lr (> 0).
 * @param {number} options.seed - RNG-zade voor reproduceerbare initialisatie.
 * @returns {{ initialLoss: number, finalLoss: number, testLoss: number,
 *             lossHistory: number[], tokenSequence: string[],
 *             model: LLMModel, embeddings: Map<string, number[]>,
 *             attentionWeights: {wq: number[][], wk: number[][], wv: number[][]} }}
 *          De leerresultaten + de getrainde artifacts (voor latere generatie).
 */
export function trainModel({
    corpus,
    testText,
    dModel = 64,
    maxSequenceLength = 100,
    maxVocabSize = 1200,
    bpeMinimalMaxCount = 2,
    epochs = 200,
    learningRate = 0.1,
    seed = 42
}) {
    console.log("=======================================");
    console.log("🎓 START TRAININGSLOOP (BACKPROP + SGD)");
    console.log("=======================================");
    console.log(`   epochs=${epochs}, learningRate=${learningRate}, seed=${seed}`);

    // 1. Tokenisatie: BPE leert het vocabulaire uit de corpus.
    const tokenizer = new BPETokenizer(corpus, maxVocabSize);
    tokenizer.train(corpus, bpeMinimalMaxCount);
    const vocabulary = tokenizer.getVocabulary().toArray();

    // 2. Trainingsdata: segmenten opsplitten en (input, target)-paren bouwen
    //    met NEXT-TOKEN PREDICTION (targets 1 opgeschoven).
    const segments = buildTrainingSegments(tokenizer, corpus);
    if (segments.length === 0) {
        console.error("❌ Fout: corpus levert geen bruikbare segmenten op (≥ 2 tokens).");
        return { initialLoss: NaN, finalLoss: NaN, testLoss: NaN, lossHistory: [], tokenSequence: [], model: null, embeddings: null, attentionWeights: null };
    }

    // Per segment: input-tokens (alles behalve de laatste) en target-indices
    // (alles behalve de eerste). Afkappen op maxSequenceLength paren.
    const trainingData = segments.map(({ tokens }) => {
        const capped = tokens.slice(0, maxSequenceLength + 1);
        return {
            inputTokens: capped.slice(0, capped.length - 1),
            targetIndices: capped.slice(1).map(token => tokenizer.getTokenIndex(token))
        };
    });
    const totalPositions = trainingData.reduce((sum, seg) => sum + seg.inputTokens.length, 0);

    console.log("\n--- Initialisatie ---");
    console.log(`   -> Vocabulaire: ${vocabulary.length} tokens`);
    console.log(`   -> Trainingssegmenten: ${segments.length} (${totalPositions} posities)`);

    // 3. Initialiseren met GESEDEERDE willekeur (reproduceerbare run).
    const rng = createRng(seed);
    const embeddings = initializeEmbeddingMatrix(vocabulary, dModel, rng);
    const peMatrix = createPositionalEncoding(maxSequenceLength, dModel);
    const model = new LLMModel(dModel, vocabulary.length, rng);
    // ATTENTIE-INIT: bewust als LAATSTE — de RNG-orde (embeddings → W/b →
    // attention Wq/Wk/Wv) is een contract voor reproduceerbaarheid: zelfde
    // seed → zelfde initiële gewichten → zelfde loss-curve.
    const attentionWeights = createAttentionWeights(dModel, rng);

    // 4. De LEER-LUS.
    const lossHistory = [];
    let initialLoss = NaN;
    let finalLoss = NaN;
    const logEvery = Math.max(1, Math.floor(epochs / 10)); // ~10 voortgangsregels

    for (let epoch = 1; epoch <= epochs; epoch++) {
        // Accumulatoren voor de gradiënten over ALLE segmenten (full-batch).
        const dWeights = Array(dModel).fill(0).map(() => new Array(vocabulary.length).fill(0));
        const dBias = new Array(vocabulary.length).fill(0);
        const dEmbeddings = new Map(vocabulary.map(token => [token, new Array(dModel).fill(0)]));
        const zeros = () => Array(dModel).fill(0).map(() => new Array(dModel).fill(0));
        const dWq = zeros();
        const dWk = zeros();
        const dWv = zeros();

        let epochWeightedLoss = 0;

        for (const { inputTokens, targetIndices } of trainingData) {
            // [Vooruit] X = E + PE (embeddings veranderen per epoch — dus per
            // epoch opnieuw bouwen), dan logits → softmax. Het domein gooit
            // bij ongeldige invoer; de use case beslist hoe te reageren.
            let inputX;
            try {
                inputX = generateInputTensor(inputTokens, embeddings, peMatrix);
            } catch (err) {
                console.error(`❌ Fout: input-tensor kon niet gegenereerd worden: ${err.message}`);
                return { initialLoss: NaN, finalLoss: NaN, testLoss: NaN, lossHistory: [], tokenSequence: [], model: null, embeddings: null, attentionWeights: null };
            }

            // [Vooruit] De ATTENTIE-LAAG: elke positie mag alleen naar eerdere
            // posities kijken (causaal masker, Attention.js). De output O wordt
            // via de RESIDUAL opgeteld bij de input: X_attn = X + O, zodat
            // de eigen embedding + positie nooit verloren gaat.
            const { output: attnOutput, attention } = attentionForward(inputX, attentionWeights);
            if (!attnOutput || !attention) {
                console.error("❌ Fout: attention forward pass mislukt.");
                return { initialLoss: NaN, finalLoss: NaN, testLoss: NaN, lossHistory: [], tokenSequence: [], model: null, embeddings: null, attentionWeights: null };
            }
            const xAttn = addMatrices(inputX, attnOutput);
            if (!xAttn) {
                console.error("❌ Fout: residual (X + O) kon niet berekend worden.");
                return { initialLoss: NaN, finalLoss: NaN, testLoss: NaN, lossHistory: [], tokenSequence: [], model: null, embeddings: null, attentionWeights: null };
            }

            const { probabilities } = model.forwardPass(xAttn);
            if (!probabilities) {
                console.error("❌ Fout: forward pass mislukt.");
                return { initialLoss: NaN, finalLoss: NaN, testLoss: NaN, lossHistory: [], tokenSequence: [], model: null, embeddings: null, attentionWeights: null };
            }

            // [Beoordeling] Cross-entropy over dit segment (gemiddelde).
            const segmentLoss = crossEntropyLoss(probabilities, targetIndices);
            epochWeightedLoss += segmentLoss * inputX.length;

            // [Terug] Gradiënten van de output-laag. Let op: de input van de
            // head is nu X_attn (X + O), niet meer de rauwe inputX.
            const { dWeights: dW, dBias: db, dXInput: dXHead } = computeGradients({
                inputX: xAttn,
                probabilities,
                targets: targetIndices,
                weights: model.weights
            });
            if (!dW || !db || !dXHead) {
                console.error("❌ Fout: backpropagation mislukt.");
                return { initialLoss: NaN, finalLoss: NaN, testLoss: NaN, lossHistory: [], tokenSequence: [], model: null, embeddings: null, attentionWeights: null };
            }

            // [Terug] De attention-laag leert via dezelfde foutstroom: door de
            // residual is dXHead óók de foutstroom t.o.v. O (dO = dXHead), en
            // de attention-backward geeft dWq/dWk/dWv plus dX (zie
            // Backpropagation.js → computeAttentionGradients).
            const attnGrads = computeAttentionGradients({
                X: inputX,
                attention,
                dOutput: dXHead,
                weights: attentionWeights
            });
            if (!attnGrads.dWq || !attnGrads.dWk || !attnGrads.dWv || !attnGrads.dX) {
                console.error("❌ Fout: attention backpropagation mislukt.");
                return { initialLoss: NaN, finalLoss: NaN, testLoss: NaN, lossHistory: [], tokenSequence: [], model: null, embeddings: null, attentionWeights: null };
            }

            // [Accumulatie] Gewogen per segment-lengte: de global loss is het
            // gemiddelde over ALLE posities, dus elk segment draagt bij met
            // zijn aandeel (n_i / N) in de totale gradiënt.
            const share = inputX.length / totalPositions;
            for (let i = 0; i < dModel; i++) {
                for (let k = 0; k < vocabulary.length; k++) {
                    dWeights[i][k] += share * dW[i][k];
                }
            }
            for (let k = 0; k < vocabulary.length; k++) {
                dBias[k] += share * db[k];
            }
            for (let i = 0; i < dModel; i++) {
                for (let j = 0; j < dModel; j++) {
                    dWq[i][j] += share * attnGrads.dWq[i][j];
                    dWk[i][j] += share * attnGrads.dWk[i][j];
                    dWv[i][j] += share * attnGrads.dWv[i][j];
                }
            }
            // De totale foutstroom t.o.v. inputX is de som van TWEE takken:
            // de residual (dXHead gaat rechtstreeks terug naar X) en de
            // attention (attnGrads.dX via Wq/Wk/Wv). Want X = E + PE en PE is
            // constant: allebei stromen volledig terug naar de embeddings.
            for (let i = 0; i < inputTokens.length; i++) {
                const gradVector = dEmbeddings.get(inputTokens[i]);
                for (let j = 0; j < dModel; j++) {
                    gradVector[j] += share * (dXHead[i][j] + attnGrads.dX[i][j]);
                }
            }
        }

        // [Stap] SGD-update van alle lerende parameters: embeddings, W, b én
        // de attention-gewichten Wq/Wk/Wv.
        for (const [token, vector] of embeddings) {
            sgdUpdateVector(vector, dEmbeddings.get(token), learningRate);
        }
        sgdUpdateMatrix(model.weights, dWeights, learningRate);
        sgdUpdateVector(model.bias, dBias, learningRate);
        sgdUpdateMatrix(attentionWeights.wq, dWq, learningRate);
        sgdUpdateMatrix(attentionWeights.wk, dWk, learningRate);
        sgdUpdateMatrix(attentionWeights.wv, dWv, learningRate);

        const epochLoss = epochWeightedLoss / totalPositions;
        lossHistory.push(epochLoss);
        if (epoch === 1) initialLoss = epochLoss;
        finalLoss = epochLoss;

        if (epoch === 1 || epoch % logEvery === 0 || epoch === epochs) {
            console.log(`   Epoch ${String(epoch).padStart(String(epochs).length, ' ')}/${epochs} — loss: ${epochLoss.toFixed(4)}`);
        }
    }

    // 5. Evaluatie op de (ongeziene) testtekst: next-token prediction, alleen
    //    posities met een BEKEND target-token tellen mee (onbekende tokens
    //    krijgen geen zinvolle straf — zie Loss.js).
    const testTokens = tokenizer.tokenizeText(vocabulary, testText);
    const testResult = evaluateNextTokenLoss(model, embeddings, peMatrix, attentionWeights, testTokens, tokenizer);

    console.log("\n--- TRAINING VOLTOOID ---");
    console.log(`   -> Initiële loss:   ${initialLoss.toFixed(4)}`);
    console.log(`   -> Finale loss:     ${finalLoss.toFixed(4)}`);
    if (!Number.isNaN(testResult.loss)) {
        console.log(`   -> Testtekst loss:  ${testResult.loss.toFixed(4)} (${testResult.positions} bekende posities)`);
    } else {
        console.log("   -> Testtekst loss:  n.v.t. (geen bekende tokens)");
    }

    return {
        initialLoss,
        finalLoss,
        testLoss: testResult.loss,
        lossHistory,
        tokenSequence: testTokens,
        model,
        embeddings,
        attentionWeights
    };
}

/**
 * Evalueert de next-token prediction-loss van een (getraind) model op een
 * willekeurige tokenreeks. Alleen posities met een bekend target-token
 * (index ≥ 0) worden meegerekend. De evaluatie spiegelt de TRAINING-FORWARD:
 * X → attention → X + O (residual) → head.
 *
 * @param {LLMModel} model - Het (getrainde) model.
 * @param {Map<string, number[]>} embeddings - De (getrainde) embeddings.
 * @param {number[][]} peMatrix - De PE-matrix [maxLen x dModel].
 * @param {{wq: number[][], wk: number[][], wv: number[][]}} attentionWeights -
 *        De (getrainde) attention-gewichten.
 * @param {string[]} tokens - De te evalueren tokenreeks.
 * @param {BPETokenizer} tokenizer - Voor token → index.
 * @returns {{ loss: number, positions: number }} De gemiddelde loss en het
 *          aantal meegetelde posities (loss = NaN als er geen zijn).
 */
function evaluateNextTokenLoss(model, embeddings, peMatrix, attentionWeights, tokens, tokenizer) {
    if (tokens.length < 2) {
        return { loss: NaN, positions: 0 };
    }

    const inputTokens = tokens.slice(0, tokens.length - 1);
    const allTargets = tokens.slice(1).map(token => tokenizer.getTokenIndex(token));
    let inputX;
    try {
        inputX = generateInputTensor(inputTokens, embeddings, peMatrix);
    } catch {
        return { loss: NaN, positions: 0 };
    }

    // Dezelfde attention-stap als tijdens het trainen: anders zou de test-loss
    // een ánder model meten dan het eigenlijke getrainde model.
    const { output: attnOutput } = attentionForward(inputX, attentionWeights);
    if (!attnOutput) {
        return { loss: NaN, positions: 0 };
    }
    const xAttn = addMatrices(inputX, attnOutput);
    if (!xAttn) {
        return { loss: NaN, positions: 0 };
    }

    const { probabilities } = model.forwardPass(xAttn);
    if (!probabilities) {
        return { loss: NaN, positions: 0 };
    }

    // Filter op bekende targets, zodat crossEntropyLoss geen strafpenalty's
    // voor onbekende tokens uitrekent.
    const validProbs = [];
    const validTargets = [];
    for (let i = 0; i < probabilities.length; i++) {
        const target = allTargets[i];
        if (Number.isInteger(target) && target >= 0 && target < probabilities[i].length) {
            validProbs.push(probabilities[i]);
            validTargets.push(target);
        }
    }
    if (validProbs.length === 0) {
        return { loss: NaN, positions: 0 };
    }

    return { loss: crossEntropyLoss(validProbs, validTargets), positions: validProbs.length };
}