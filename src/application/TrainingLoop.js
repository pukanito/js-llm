/**
 * TrainingLoop.js - DE SPELMAN (2): ECHT LEREN MET BACKPROPAGATION + EEN OPTIMIZER.
 *
 * DIT BESTAND IS DE TRAINING-USE CASE (applicatielaag, zoals
 * TrainingPipeline.js). Waar `runPipeline` de acht-staps FORWARD-PASS toont,
 * doorloopt deze functie de volledige LEER-LUS:
 *
 *   per epoch:
 *     [Vooruit]  X → transformer-blok (LN₁ → attention → + → LN₂ → FFN → +)
 *                → logits → softmax → loss
 *     [Terug]    loss → gradiënten dW, db, dE, dWq, dWk, dWv, dW₁, dW₂,
 *                dγ₁, dβ₁, dγ₂, dβ₂  (Backpropagation.js)
 *     [Stap]     θ ← θ - lr · ∇θ   (SGD.js of Adam.js — zie optimizer hieronder)
 *
 * HET TRAININGDOEL: NEXT-TOKEN PREDICTION.
 * De corpus wordt opgesplitst op `[EOS]` in segmenten (verhalen). Per
 * segment geld: input is tokens [t₀ … tₙ₋₂], het model voorspelt op elke
 * positie i het token tᵢ₊₁. Dus: "geven de eerste n tokens, wat volgt er?"
 *
 * WAT LEERT HET MODEL? Vijf dingen tegelijk: (1) de *betekenis-representatie*
 * per token (embeddings — want X = embedding + PE en PE is constant, dus de
 * foutstroom stroomt volledig terug naar E), (2) de *mapping naar scores*
 * (W, b van de output-laag), (3) *wie naar wie mag kijken* (Wq, Wk, Wv van
 * de attention-laag), (4) *hoe de verzamelde context per positie verwerkt
 * wordt* (W₁, W₂ + GELU van de feed-forward-laag) en (5) *hoe de schaal per
 * positie mag zijn* (γ, β van de twee LayerNorms). Woorden in dezelfde
 * context krijgen embeddings die dicht bij elkaar liggen — de attention leert
 * welk woord bij welk ander woord "kijkt" — en de feed-forward-laag leert
 * NON-LINEAIR te combineren tot rijkere representaties.
 *
 * OPTIMIZER & BATCHES (allemaal instelbaar via de parameters hieronder):
 *   - optimizer: 'sgd' (vaste leergraad, SGD.js) of 'adam' (adaptieve
 *     leergraad per parameter, Adam.js). Standaard: 'sgd'.
 *   - batchSize: 0 = full-batch (alle segmenten in één accumulatie → één
 *     update per epoch). ≥ 1 = mini-batches (één update PER batch → veel
 *     meer updates per epoch, dus sneller leren). Standaard: 0.
 *   - validationSplit: fractie segmenten (0..1) die APART wordt gehouden
 *     voor validatie — per epoch een only-forward meting op onzichtbare
 *     segmenten. Zo zie je overfitting tijdens de training: de corpus-loss
 *     daalt terwijl de validatie-loss STIJGT. Standaard: 0 (uit).
 *   - earlyStoppingPatience: aantal opeenvolgende epochs ZONDER
 *     validatie-verbetering waarna de training stopt en het BESTE model
 *     (laagste validatie-loss) wordt teruggezet. 0 = uit. Alleen zinvol
 *     met validationSplit > 0. Standaard: 0 (uit).
 *
 * REPRODUCEERBAARHEID: met een vaste `seed` geeft elke run exact dezelfde
 * loss-curve (gesedeerde RNG uit domain/math/random.js; de RNG-orde —
 * embeddings → W/b → attention (Wq, Wk, Wv) → feed-forward (W₁, W₂) — is een
 * contract; de LayerNorm-parameters zijn deterministisch en kosten geen
 * rng-trekkingen).
 */

import { BPETokenizer } from '../domain/tokenizer/BpeTokenizer.js';
import { createPositionalEncoding } from '../domain/model/PositionalEncoder.js';
import { initializeEmbeddingMatrix } from '../domain/model/Embedding.js';
import { generateInputTensor } from '../domain/model/InputTensor.js';
import { LLMModel } from '../domain/model/LLMModel.js';
import { computeGradients, computeAttentionGradients, computeFeedForwardGradients, computeLayerNormGradients } from '../domain/model/Backpropagation.js';
import { createBlockParams, blockForward } from '../domain/model/TransformerBlock.js';
import { crossEntropyLoss } from '../domain/model/Loss.js';
import { sgdUpdateMatrix, sgdUpdateVector } from '../domain/optimizer/SGD.js';
import { createAdam } from '../domain/optimizer/Adam.js';
import { createRng } from '../domain/math/random.js';

/**
 * Het foutresultaat van een mislukte trainingsrun (fail-fast, maar netjes:
 * de aanroeper krijgt een herkenbaar object in plaats van een crash).
 */
function failResult() {
    return {
        initialLoss: NaN, finalLoss: NaN, testLoss: NaN,
        validationLoss: NaN, validationHistory: [],
        lossHistory: [], testResults: [],
        model: null, embeddings: null, block: null, attentionWeights: null
    };
}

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
 * [VOORUIT] Één segment volledig door de pipeliner:
 * X = E + PE → transformer-blok (LN₁ → attention → + → LN₂ → FFN → +)
 * → logits → softmax.
 *
 * @returns {{inputX: number[][], block: Object, probabilities: number[][]}|null}
 *          De tussenresultaten (nodig voor de backward pass), of null bij een fout.
 */
function forwardSegment(inputTokens, embeddings, peMatrix, block, model) {
    let inputX;
    try {
        inputX = generateInputTensor(inputTokens, embeddings, peMatrix);
    } catch (err) {
        console.error(`❌ Fout: input-tensor kon niet gegenereerd worden: ${err.message}`);
        return null;
    }

    // TRANSFORMER-BLOK (het pre-LN blok uit stap C):
    //   ln1 = LN₁(X) → o = Attention(ln1) → h₁ = X + o (residual 1)
    //   ln2 = LN₂(h₁) → f = FFN(ln2) → h₂ = h₁ + f (residual 2)
    const blockResult = blockForward(inputX, block);
    if (!blockResult.output) {
        console.error("❌ Fout: transformer-blok forward pass mislukt.");
        return null;
    }

    const { probabilities } = model.forwardPass(blockResult.h2);
    if (!probabilities) {
        console.error("❌ Fout: forward pass mislukt.");
        return null;
    }

    return { inputX, block: blockResult, probabilities };
}

/**
 * [TERUG] De backward pass voor één segment: de complete kettingregel door
 * het transformer-blok, in de volgorde die de afgeleide voorschrijft:
 *
 *   head (computeGradients) → FFN (computeFeedForwardGradients)
 *   → LN₂ (computeLayerNormGradients) → attention (computeAttentionGradients)
 *   → LN₁ (computeLayerNormGradients) → X.
 *
 * Residual-paden verdelen de foutstroom: dXHead (t.o.v. h₂) gaat DEELS
 * rechtstreeks terug naar h₁ en h₁ naar X (residuals), DEELS via LN₂/FFN
 * en LN₁/attention.
 *
 * @returns {Object|null} Alle gradiënten (dW, db, dWq, dWk, dWv, dW₁, dW₂,
 *          dγ₁, dβ₁, dγ₂, dβ₂, dX) — of null bij fout.
 */
function backwardSegment(forward, targetIndices, block, model) {
    // 1. OUTPUT-LAAG (head): de input van de head is h₂ (blok-uit met beide
    //    residuals), niet de rauwe inputX.
    const { dWeights: dW, dBias: db, dXInput: dXHead } = computeGradients({
        inputX: forward.block.h2,
        probabilities: forward.probabilities,
        targets: targetIndices,
        weights: model.weights
    });
    if (!dW || !db || !dXHead) {
        console.error("❌ Fout: backpropagation (head) mislukt.");
        return null;
    }

    // 2. FEED-FORWARD-LAAG: h₂ = h₁ + f, dus de foutstroom dXHead is óók de
    //    foutstroom t.o.v. f. Input van de FFN was ln2Out (de LN₂-uit).
    const ffnGrads = computeFeedForwardGradients({
        input: forward.block.ln2Out,
        dOutput: dXHead,
        weights: block.feedForward
    });
    if (!ffnGrads.dW1 || !ffnGrads.dW2 || !ffnGrads.dX) {
        console.error("❌ Fout: feed-forward backpropagation mislukt.");
        return null;
    }

    // 3. LN₂: de FFN-foutstroom (ffnGrads.dX = foutstroom t.o.v. ln2) terug
    //    via LN₂ naar h₁ — én de gradiënten van γ₂/β₂.
    const ln2Grads = computeLayerNormGradients({
        X: forward.block.h1,
        params: block.layerNorm2,
        dOutput: ffnGrads.dX
    });
    if (!ln2Grads.dGamma || !ln2Grads.dBeta || !ln2Grads.dX) {
        console.error("❌ Fout: LayerNorm₂ backpropagation mislukt.");
        return null;
    }

    // 4. ATTENTIE-LAAG: h₁ = X + o, dus dXHead is óók de foutstroom t.o.v.
    //    o. Input van de attention was ln1Out (de LN₁-uit).
    const attnGrads = computeAttentionGradients({
        X: forward.block.ln1Out,
        attention: forward.block.attention,
        dOutput: dXHead,
        weights: block.attention
    });
    if (!attnGrads.dWq || !attnGrads.dWk || !attnGrads.dWv || !attnGrads.dX) {
        console.error("❌ Fout: attention backpropagation mislukt.");
        return null;
    }

    // 5. LN₁: de attention-foutstroom (attnGrads.dX = foutstroom t.o.v. ln1)
    //    terug via LN₁ naar X — én de gradiënten van γ₁/β₁.
    const ln1Grads = computeLayerNormGradients({
        X: forward.inputX,
        params: block.layerNorm1,
        dOutput: attnGrads.dX
    });
    if (!ln1Grads.dGamma || !ln1Grads.dBeta || !ln1Grads.dX) {
        console.error("❌ Fout: LayerNorm₁ backpropagation mislukt.");
        return null;
    }

    // 6. Totale foutstroom t.o.v. X: de residual-tak (dXHead rechtstreeks)
    //    plus de LN₁-tak. Want X = E + PE en PE is constant: allebei stromen
    //    volledig terug naar de embeddings.
    const dX = ln1Grads.dX.map((row, i) => row.map((value, j) => value + dXHead[i][j]));

    return {
        dW, db,
        dWq: attnGrads.dWq, dWk: attnGrads.dWk, dWv: attnGrads.dWv,
        dW1: ffnGrads.dW1, dW2: ffnGrads.dW2,
        dGamma1: ln1Grads.dGamma, dBeta1: ln1Grads.dBeta,
        dGamma2: ln2Grads.dGamma, dBeta2: ln2Grads.dBeta,
        dX
    };
}

/**
 * [EARLY STOPPING] Maakt een DIEPE kopie van alle lerende parameters:
 * embeddings (Map), de output-head (W, b), het transformer-blok (LN₁/LN₂
 * γ/β, attention Wq/Wk/Wv en feed-forward W₁/W₂). Wordt gebruikt om het
 * beste epoch later terug te zetten.
 *
 * @param {Map<string, number[]>} embeddings
 * @param {LLMModel} model
 * @param {Object} block - Het transformer-blok (createBlockParams).
 * @returns {Object} Snapshot met onafhankelijke kopieën (geen verwijzingen
 *          naar de live parameters).
 */
function takeSnapshot(embeddings, model, block) {
    return {
        embeddings: new Map([...embeddings].map(([token, vector]) => [token, [...vector]])),
        weights: model.weights.map(row => [...row]),
        bias: [...model.bias],
        ln1Gamma: [...block.layerNorm1.gamma],
        ln1Beta: [...block.layerNorm1.beta],
        ln2Gamma: [...block.layerNorm2.gamma],
        ln2Beta: [...block.layerNorm2.beta],
        wq: block.attention.wq.map(row => [...row]),
        wk: block.attention.wk.map(row => [...row]),
        wv: block.attention.wv.map(row => [...row]),
        w1: block.feedForward.w1.map(row => [...row]),
        w2: block.feedForward.w2.map(row => [...row])
    };
}

/**
 * [EARLY STOPPING] Zet een snapshot IN-PLACE terug (object-identiteit blijft
 * bewaard — de aanroeper krijgt dezelfde embeddings-Map en model-/blok-objecten
 * terug, maar met de waarden van het beste epoch). Het vocabarium verandert
 * niet tijdens de training, dus de dimensies matchen altijd.
 *
 * @param {Object} snapshot - Resultaat van takeSnapshot().
 * @param {Map<string, number[]>} embeddings
 * @param {LLMModel} model
 * @param {Object} block - Het transformer-blok (createBlockParams).
 */
function restoreSnapshot(snapshot, embeddings, model, block) {
    for (const [token, vector] of snapshot.embeddings) {
        const target = embeddings.get(token);
        for (let j = 0; j < vector.length; j++) target[j] = vector[j];
    }
    for (let i = 0; i < model.weights.length; i++) {
        for (let j = 0; j < model.weights[i].length; j++) model.weights[i][j] = snapshot.weights[i][j];
    }
    for (let k = 0; k < model.bias.length; k++) model.bias[k] = snapshot.bias[k];
    for (let j = 0; j < block.layerNorm1.gamma.length; j++) {
        block.layerNorm1.gamma[j] = snapshot.ln1Gamma[j];
        block.layerNorm1.beta[j] = snapshot.ln1Beta[j];
        block.layerNorm2.gamma[j] = snapshot.ln2Gamma[j];
        block.layerNorm2.beta[j] = snapshot.ln2Beta[j];
    }
    for (const name of ['wq', 'wk', 'wv']) {
        const source = snapshot[name];
        const target = block.attention[name];
        for (let i = 0; i < target.length; i++) {
            for (let j = 0; j < target[i].length; j++) target[i][j] = source[i][j];
        }
    }
    for (const name of ['w1', 'w2']) {
        const source = snapshot[name];
        const target = block.feedForward[name];
        for (let i = 0; i < target.length; i++) {
            for (let j = 0; j < target[i].length; j++) target[i][j] = source[i][j];
        }
    }
}

/**
 * Voert de volledige LEER-LUS uit: tokenize → initialiseren → epochs van
 * (batches van vooruit → backward → optimizer-stap) → evaluatie.
 *
 * @param {Object} options
 * @param {string} options.corpus - De trainingscorpus (tekst, met [EOS]-grenzen).
 * @param {string[]} options.testTexts - Onziene teksten om de getrainde loss op
 *        te meten (één of meer; per-tekst meting zie testResults hieronder).
 * @param {number} options.dModel - Dimensie van de embeddings (even getal).
 * @param {number} [options.dHidden=128] - Grootte van de verborgen FFN-laag
 *        (non-lineaire verwerking per positie — stap C uit het roadmap).
 * @param {number} options.maxSequenceLength - Maximum aantal (input, target)-paren per segment.
 * @param {number} options.maxVocabSize - Maximum vocabulairegrootte (BPE).
 * @param {number} options.bpeMinimalMaxCount - Minimale paar-frequentie om door te mergen.
 * @param {number} options.epochs - Aantal volledige doorlopen door de corpus.
 * @param {string} [options.optimizer='sgd'] - 'sgd' (vaste lr) of 'adam' (adaptieve lr).
 * @param {number} options.learningRate - De optimizer-stapgrootte lr (> 0).
 * @param {number} [options.batchSize=0] - 0 = full-batch; ≥ 1 = mini-batches van
 *        dit aantal segmenten (één optimizer-stap per batch).
 * @param {number} [options.validationSplit=0] - Fractie segmenten (0..1) apart
 *        gehouden voor validatie (per epoch een only-forward meting).
 * @param {number} [options.earlyStoppingPatience=0] - Stop na dit aantal
 *        opeenvolgende epochs zonder validatie-verbetering en zet het beste
 *        model terug (0 = uit; vereist validationSplit > 0).
 * @param {number} options.seed - RNG-zade voor reproduceerbare initialisatie.
 * @returns {{ initialLoss: number, finalLoss: number, testLoss: number,
 *             testResults: Array<{text: string, loss: number, positions: number}>,
 *             validationLoss: number, validationHistory: number[],
 *             bestEpoch: number, bestValidationLoss: number,
 *             lossHistory: number[],
 *             model: LLMModel, embeddings: Map<string, number[]>,
 *             block: Object, attentionWeights: {wq: number[][], wk: number[][], wv: number[][]} }}
 *          De leerresultaten + de getrainde artifacts (voor latere generatie).
 *          `block` bevat ALLE transformer-blok-parameters (layerNorm1/2,
 *          attention, feedForward); `attentionWeights` is een shortcut naar
 *          block.attention (behouden voor backwards compatibiliteit).
 *          testLoss is het GEPOOLDE (posities-gewogen) gemiddelde over alle
 *          testteksten; testResults bevat de meting per tekst (loss NaN +
 *          positions 0 als een tekst geen bruikbare posities heeft).
 *          validationLoss/validationHistory zijn NaN/leeg als validationSplit = 0;
 *          bestEpoch/bestValidationLoss dan 0/NaN. Met early stopping is het
 *          teruggegeven model het model van bestEpoch (niet dat van het
 *          laatste epoch).
 */
export function trainModel({
    corpus,
    testTexts,
    dModel = 64,
    dHidden = 128,
    maxSequenceLength = 100,
    maxVocabSize = 1200,
    bpeMinimalMaxCount = 2,
    epochs = 200,
    optimizer = 'sgd',
    learningRate = 0.1,
    batchSize = 0,
    validationSplit = 0,
    earlyStoppingPatience = 0,
    seed = 42
}) {
    // 0. Configuratie fail-fast valideren (vóórdat er iets expensive is).
    if (optimizer !== 'sgd' && optimizer !== 'adam') {
        console.error(`❌ Fout: onbekende optimizer '${optimizer}' — gebruik 'sgd' of 'adam'.`);
        return failResult();
    }
    if (!Number.isInteger(batchSize) || batchSize < 0) {
        console.error(`❌ Fout: batchSize moet een heel getal ≥ 0 zijn, kreeg ${batchSize}.`);
        return failResult();
    }
    if (!Number.isFinite(validationSplit) || validationSplit < 0 || validationSplit >= 1) {
        console.error(`❌ Fout: validationSplit moet in [0, 1) liggen, kreeg ${validationSplit}.`);
        return failResult();
    }
    if (!Number.isInteger(earlyStoppingPatience) || earlyStoppingPatience < 0) {
        console.error(`❌ Fout: earlyStoppingPatience moet een heel getal ≥ 0 zijn, kreeg ${earlyStoppingPatience}.`);
        return failResult();
    }
    if (!Number.isInteger(dHidden) || dHidden <= 0) {
        console.error(`❌ Fout: dHidden moet een positief geheel getal zijn, kreeg ${dHidden}.`);
        return failResult();
    }
    if (earlyStoppingPatience > 0 && validationSplit <= 0) {
        console.error("❌ Fout: earlyStoppingPatience heeft validationSplit > 0 nodig — zonder validatie-metingen is er niets om op te stoppen.");
        return failResult();
    }
    if (!Array.isArray(testTexts) || testTexts.length === 0 ||
        !testTexts.every(text => typeof text === 'string' && text.trim().length > 0)) {
        console.error("❌ Fout: testTexts moet een niet-lege array van niet-lege teksten zijn — zonder testteksten is er niets te meten.");
        return failResult();
    }

    console.log("=======================================");
    console.log(`🎓 START TRAININGSLOOP (BACKPROP + ${optimizer.toUpperCase()})`);
    console.log("=======================================");
    console.log(`   epochs=${epochs}, learningRate=${learningRate}, seed=${seed}`);
    console.log(`   dModel=${dModel}, dHidden=${dHidden} (verborgen FFN-laag)`);
    console.log(`   optimizer=${optimizer}, batchSize=${batchSize === 0 ? '0 (full-batch)' : batchSize}, validationSplit=${validationSplit}, earlyStoppingPatience=${earlyStoppingPatience}`);

    // 1. Tokenisatie: BPE leert het vocabulaire uit de corpus.
    const tokenizer = new BPETokenizer(corpus, maxVocabSize);
    tokenizer.train(corpus, bpeMinimalMaxCount);
    const vocabulary = tokenizer.getVocabulary().toArray();

    // 2. Trainingsdata: segmenten opsplitsen en (input, target)-paren bouwen
    //    met NEXT-TOKEN PREDICTION (targets 1 opgeschoven).
    const segments = buildTrainingSegments(tokenizer, corpus);
    if (segments.length === 0) {
        console.error("❌ Fout: corpus levert geen bruikbare segmenten op (≥ 2 tokens).");
        return failResult();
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

    // 2b. VALIDATIE-SPLIT: houd segmenten op GELIJKE AFSTANDEN apart (geen
    //     positie-bias — niet de laatste verhalen, maar door elkaar). Deze
    //     segmenten worden NOOIT getraind, alleen per epoch geëvalueerd.
    let trainData = trainingData;
    let validationData = [];
    if (validationSplit > 0) {
        const stride = Math.max(2, Math.round(1 / validationSplit));
        validationData = trainingData.filter((_, i) => i % stride === stride - 1);
        trainData = trainingData.filter((_, i) => i % stride !== stride - 1);
        if (trainData.length === 0) {
            console.error("❌ Fout: validationSplit laat geen trainingssegmenten over — verlaag de fractie of gebruik meer segmenten.");
            return failResult();
        }
    }

    const trainPositions = trainData.reduce((sum, seg) => sum + seg.inputTokens.length, 0);
    const totalPositions = trainingData.reduce((sum, seg) => sum + seg.inputTokens.length, 0);

    // 2c. BATCHES: batchSize ≥ 1 snijdt de trainingssegmenten in opeenvolgende
    //     groepen; batchSize 0 = één full-batch (oud gedrag, backwards compat).
    const batches = [];
    if (batchSize >= 1) {
        for (let i = 0; i < trainData.length; i += batchSize) {
            batches.push(trainData.slice(i, i + batchSize));
        }
    } else {
        batches.push(trainData);
    }

    console.log("\n--- Initialisatie ---");
    console.log(`   -> Vocabulaire: ${vocabulary.length} tokens`);
    if (validationData.length > 0) {
        console.log(`   -> Trainingssegmenten: ${trainData.length} (${trainPositions} posities) — ${validationData.length} segmenten apart voor validatie`);
    } else {
        console.log(`   -> Trainingssegmenten: ${trainData.length} (${totalPositions} posities)`);
    }
    console.log(`   -> Batches per epoch: ${batches.length} (${batchSize === 0 ? 'full-batch' : `max ${batchSize} segmenten`})`);

    // 3. Initialiseren met GESEDEERDE willekeur (reproduceerbare run).
    const rng = createRng(seed);
    const embeddings = initializeEmbeddingMatrix(vocabulary, dModel, rng);
    const peMatrix = createPositionalEncoding(maxSequenceLength, dModel);
    const model = new LLMModel(dModel, vocabulary.length, rng);
    // TRANSFORMER-BLOK-INIT: de RNG-orde (embeddings → W/b → attention
    // Wq/Wk/Wv → feed-forward W₁/W₂) is een contract voor reproduceerbaarheid:
    // zelfde seed → zelfde initiële gewichten → zelfde loss-curve. De
    // LayerNorm-parameters (γ=1, β=0) zijn deterministisch en kosten GEEN
    // rng-trekkingen (zie LayerNorm.js).
    const block = createBlockParams(dModel, dHidden, rng);

    // Optimizer: Adam heeft interne state (momenten) die over ALLE batches en
    // epochs heen bewaard moet worden — daarom één keer vóór de lus aanmaken.
    const adam = optimizer === 'adam' ? createAdam() : null;

    /**
     * [STAP] Eén optimizer-stap over alle lerende parameters: embeddings, W,
     * b én het volledige transformer-blok (LN₁/LN₂ γ/β, attention Wq/Wk/Wv,
     * feed-forward W₁/W₂). SGD en Adam delen dezelfde gradiënt-accumulators;
     * alleen de update-formule verschilt.
     */
    const applyStep = (grads) => {
        const { dWeights, dBias, dEmbeddings, dWq, dWk, dWv, dW1, dW2, dGamma1, dBeta1, dGamma2, dBeta2 } = grads;
        if (adam) {
            adam.beginStep(); // t ← t + 1: ÉÉN keer per stap (bias-correctie)
            for (const [token, vector] of embeddings) {
                adam.updateVector(`embedding:${token}`, vector, dEmbeddings.get(token), learningRate);
            }
            adam.updateMatrix('weights', model.weights, dWeights, learningRate);
            adam.updateVector('bias', model.bias, dBias, learningRate);
            adam.updateMatrix('wq', block.attention.wq, dWq, learningRate);
            adam.updateMatrix('wk', block.attention.wk, dWk, learningRate);
            adam.updateMatrix('wv', block.attention.wv, dWv, learningRate);
            adam.updateMatrix('w1', block.feedForward.w1, dW1, learningRate);
            adam.updateMatrix('w2', block.feedForward.w2, dW2, learningRate);
            adam.updateVector('ln1_gamma', block.layerNorm1.gamma, dGamma1, learningRate);
            adam.updateVector('ln1_beta', block.layerNorm1.beta, dBeta1, learningRate);
            adam.updateVector('ln2_gamma', block.layerNorm2.gamma, dGamma2, learningRate);
            adam.updateVector('ln2_beta', block.layerNorm2.beta, dBeta2, learningRate);
        } else {
            for (const [token, vector] of embeddings) {
                sgdUpdateVector(vector, dEmbeddings.get(token), learningRate);
            }
            sgdUpdateMatrix(model.weights, dWeights, learningRate);
            sgdUpdateVector(model.bias, dBias, learningRate);
            sgdUpdateMatrix(block.attention.wq, dWq, learningRate);
            sgdUpdateMatrix(block.attention.wk, dWk, learningRate);
            sgdUpdateMatrix(block.attention.wv, dWv, learningRate);
            sgdUpdateMatrix(block.feedForward.w1, dW1, learningRate);
            sgdUpdateMatrix(block.feedForward.w2, dW2, learningRate);
            sgdUpdateVector(block.layerNorm1.gamma, dGamma1, learningRate);
            sgdUpdateVector(block.layerNorm1.beta, dBeta1, learningRate);
            sgdUpdateVector(block.layerNorm2.gamma, dGamma2, learningRate);
            sgdUpdateVector(block.layerNorm2.beta, dBeta2, learningRate);
        }
    };

    // 4. De LEER-LUS.
    const lossHistory = [];
    const validationHistory = [];
    let initialLoss = NaN;
    let finalLoss = NaN;
    const logEvery = Math.max(1, Math.floor(epochs / 10)); // ~10 voortgangsregels

    // [EARLY STOPPING] State voor het beste model tot nu toe: de laagste
    // validatie-loss, het bijbehorende epoch, een diepe kopie van alle
    // parameters op dat moment, en een teller voor opeenvolgende epochs
    // ZONDER verbetering.
    let bestValidationLoss = Infinity;
    let bestEpoch = 0;
    let bestSnapshot = null;
    let epochsWithoutImprovement = 0;

    for (let epoch = 1; epoch <= epochs; epoch++) {
        let epochWeightedLoss = 0;

        for (const batch of batches) {
            // Accumulatoren voor de gradiënten over dit BATCH (per batch een
            // eigen optimizer-stap — vandaar per batch opnieuw nullen).
            const dWeights = Array(dModel).fill(0).map(() => new Array(vocabulary.length).fill(0));
            const dBias = new Array(vocabulary.length).fill(0);
            const dEmbeddings = new Map(vocabulary.map(token => [token, new Array(dModel).fill(0)]));
            const zeros = (rows, cols = rows) => Array(rows).fill(0).map(() => new Array(cols).fill(0));
            const dWq = zeros(dModel);
            const dWk = zeros(dModel);
            const dWv = zeros(dModel);
            const dW1 = zeros(dModel, dHidden);
            const dW2 = zeros(dHidden, dModel);
            const dGamma1 = new Array(dModel).fill(0);
            const dBeta1 = new Array(dModel).fill(0);
            const dGamma2 = new Array(dModel).fill(0);
            const dBeta2 = new Array(dModel).fill(0);

            // De batch-loss is het gewogen gemiddelde over de posities IN DEZE
            // batch: elk segment draagt bij met zijn aandeel n_i / n_batch.
            const batchPositions = batch.reduce((sum, seg) => sum + seg.inputTokens.length, 0);

            for (const { inputTokens, targetIndices } of batch) {
                const forward = forwardSegment(inputTokens, embeddings, peMatrix, block, model);
                if (!forward) return failResult();

                // [Beoordeling] Cross-entropy over dit segment (gemiddelde).
                const segmentLoss = crossEntropyLoss(forward.probabilities, targetIndices);
                epochWeightedLoss += segmentLoss * forward.inputX.length;

                const backward = backwardSegment(forward, targetIndices, block, model);
                if (!backward) return failResult();

                // [Accumulatie] Gewogen per segment-lengte binnen de batch.
                const share = forward.inputX.length / batchPositions;
                for (let i = 0; i < dModel; i++) {
                    for (let k = 0; k < vocabulary.length; k++) {
                        dWeights[i][k] += share * backward.dW[i][k];
                    }
                }
                for (let k = 0; k < vocabulary.length; k++) {
                    dBias[k] += share * backward.db[k];
                }
                for (let i = 0; i < dModel; i++) {
                    for (let j = 0; j < dModel; j++) {
                        dWq[i][j] += share * backward.dWq[i][j];
                        dWk[i][j] += share * backward.dWk[i][j];
                        dWv[i][j] += share * backward.dWv[i][j];
                    }
                }
                for (let i = 0; i < dModel; i++) {
                    for (let k = 0; k < dHidden; k++) {
                        dW1[i][k] += share * backward.dW1[i][k];
                    }
                }
                for (let k = 0; k < dHidden; k++) {
                    for (let i = 0; i < dModel; i++) {
                        dW2[k][i] += share * backward.dW2[k][i];
                    }
                }
                for (let j = 0; j < dModel; j++) {
                    dGamma1[j] += share * backward.dGamma1[j];
                    dBeta1[j] += share * backward.dBeta1[j];
                    dGamma2[j] += share * backward.dGamma2[j];
                    dBeta2[j] += share * backward.dBeta2[j];
                }
                // De totale foutstroom t.o.v. inputX (beide residual-takken al
                // opgeteld in backwardSegment). Want X = E + PE en PE is
                // constant: allebei stroomt volledig terug naar de embeddings.
                for (let i = 0; i < inputTokens.length; i++) {
                    const gradVector = dEmbeddings.get(inputTokens[i]);
                    for (let j = 0; j < dModel; j++) {
                        gradVector[j] += share * backward.dX[i][j];
                    }
                }
            }

            applyStep({ dWeights, dBias, dEmbeddings, dWq, dWk, dWv, dW1, dW2, dGamma1, dBeta1, dGamma2, dBeta2 });
        }

        // De epoch-loss is het gewogen gemiddelde over alle TRAININGSposities
        // (validatie-segmenten tellen hier niet in — die zijn er immers voor
        // onafhankelijk meten).
        const epochLoss = epochWeightedLoss / trainPositions;
        lossHistory.push(epochLoss);
        if (epoch === 1) initialLoss = epochLoss;
        finalLoss = epochLoss;

        // [Validatie] Only-forward meting op de apart gehouden segmenten —
        // NOOIT een backward pass hier (dan zou het model leeren van de
        // validatiedata en is de meting nutteloos).
        let epochValidationLoss = NaN;
        if (validationData.length > 0) {
            let weighted = 0;
            let positions = 0;
            for (const { inputTokens, targetIndices } of validationData) {
                const forward = forwardSegment(inputTokens, embeddings, peMatrix, block, model);
                if (!forward) return failResult();
                weighted += crossEntropyLoss(forward.probabilities, targetIndices) * forward.inputX.length;
                positions += forward.inputX.length;
            }
            epochValidationLoss = weighted / positions;
            validationHistory.push(epochValidationLoss);

            // [EARLY STOPPING] Is dit de beste validatie-loss tot nu toe? zo
            // ja: bewaar een snapshot van alle parameters. Nee: tel mee en
            // stop de training als de patience is uitgeput.
            if (epochValidationLoss < bestValidationLoss) {
                bestValidationLoss = epochValidationLoss;
                bestEpoch = epoch;
                bestSnapshot = takeSnapshot(embeddings, model, block);
                epochsWithoutImprovement = 0;
            } else {
                epochsWithoutImprovement++;
                if (earlyStoppingPatience >= 1 && epochsWithoutImprovement >= earlyStoppingPatience) {
                    console.log(`   ⏹ Early stopping: ${earlyStoppingPatience} epochs zonder validatie-verbetering — training stop hier.`);
                    break;
                }
            }
        }

        if (epoch === 1 || epoch % logEvery === 0 || epoch === epochs) {
            const validatie = Number.isFinite(epochValidationLoss)
                ? ` — validatie: ${epochValidationLoss.toFixed(4)}`
                : '';
            console.log(`   Epoch ${String(epoch).padStart(String(epochs).length, ' ')}/${epochs} — loss: ${epochLoss.toFixed(4)}${validatie}`);
        }
    }

    // [EARLY STOPPING] Zet het beste model terug: de artifacts die hieronder
    // worden teruggegeven (en door train.js worden opgeslagen) zijn dan die
    // van bestEpoch — niet die van het laatste epoch.
    if (bestSnapshot) {
        restoreSnapshot(bestSnapshot, embeddings, model, block);
    }

    // 5. Evaluatie op de (ongeziene) TESTTEKSTEN: next-token prediction per
    //    tekst, alleen posities met een BEKEND target-token tellen mee
    //    (onbekende tokens krijgen geen zinvolle straf — zie Loss.js). De
    //    gepoolde testLoss is het posities-gewogen gemiddelde over alle
    //    testteksten; testResults bevat de meting per tekst.
    const testResults = testTexts.map(text => {
        const tokens = tokenizer.tokenizeText(vocabulary, text);
        const { loss, positions } = evaluateNextTokenLoss(model, embeddings, peMatrix, block, tokens, tokenizer);
        return { text, loss, positions };
    });

    let weightedTestLoss = 0;
    let totalTestPositions = 0;
    for (const { loss, positions } of testResults) {
        if (Number.isFinite(loss) && positions > 0) {
            weightedTestLoss += loss * positions;
            totalTestPositions += positions;
        }
    }
    const testLoss = totalTestPositions > 0 ? weightedTestLoss / totalTestPositions : NaN;

    const validationLoss = validationHistory.length > 0
        ? validationHistory[validationHistory.length - 1]
        : NaN;

    console.log("\n--- TRAINING VOLTOOID ---");
    console.log(`   -> Initiële loss:   ${initialLoss.toFixed(4)}`);
    console.log(`   -> Finale loss:     ${finalLoss.toFixed(4)}`);
    if (Number.isFinite(validationLoss)) {
        console.log(`   -> Validatie loss:  ${validationLoss.toFixed(4)} (${validationData.length} onzichtbare segmenten)`);
    }
    if (bestEpoch > 0) {
        console.log(`   -> Best epoch:     ${bestEpoch}/${epochs} — validatie-loss ${bestValidationLoss.toFixed(4)}${bestEpoch < epochs ? ' (early stopping actief)' : ''}`);
    }
    if (Number.isFinite(testLoss)) {
        console.log(`   -> Testteksten loss: ${testLoss.toFixed(4)} (${totalTestPositions} bekende posities over ${testResults.length} testteksten)`);
        testResults.forEach(({ text, loss, positions }, index) => {
            const weergave = Number.isFinite(loss)
                ? `${loss.toFixed(4)} (${positions} posities)`
                : 'n.v.t. (geen bekende tokens)';
            console.log(`      ${index + 1}. "${text}" → ${weergave}`);
        });
    } else {
        console.log("   -> Testteksten loss: n.v.t. (geen bekende tokens in de testteksten)");
    }

    return {
        initialLoss,
        finalLoss,
        testLoss,
        testResults,
        validationLoss,
        validationHistory,
        bestEpoch,
        bestValidationLoss: bestSnapshot ? bestValidationLoss : NaN,
        lossHistory,
        model,
        embeddings,
        block,
        // Backwards-compat-shortcut: ouder artifact-formaat gebruikte alleen
        // de attention-gewichten (v2); newer code uses `block`.
        attentionWeights: block.attention
    };
}

/**
 * Evalueert de next-token prediction-loss van een (getraind) model op een
 * willekeurige tokenreeks. Alleen posities met een bekend target-token
 * (index ≥ 0) worden meegerekend. De evaluatie spiegelt de TRAINING-FORWARD:
 * X → transformer-blok (LN₁ → attention → + → LN₂ → FFN → +) → head.
 *
 * @param {LLMModel} model - Het (getrainde) model.
 * @param {Map<string, number[]>} embeddings - De (getrainde) embeddings.
 * @param {number[][]} peMatrix - De PE-matrix [maxLen x dModel].
 * @param {Object} block - Het (getrainde) transformer-blok.
 * @param {string[]} tokens - De te evalueren tokenreeks.
 * @param {BPETokenizer} tokenizer - Voor token → index.
 * @returns {{ loss: number, positions: number }} De gemiddelde loss en het
 *          aantal meegetelde posities (loss = NaN als er geen zijn).
 */
function evaluateNextTokenLoss(model, embeddings, peMatrix, block, tokens, tokenizer) {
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

    // Dezelfde transformer-blok-stap als tijdens het trainen: anders zou de
    // test-loss een ánder model meten dan het eigenlijke getrainde model.
    const { output: h2 } = blockForward(inputX, block);
    if (!h2) {
        return { loss: NaN, positions: 0 };
    }

    const { probabilities } = model.forwardPass(h2);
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