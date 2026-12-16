import { test, describe } from 'node:test';
import assert from 'node:assert';
import { trainModel } from '../../src/application/TrainingLoop.js';

describe('TrainingLoop (application)', () => {

    // Klein, sterk repetitief corpus: het model kan hier gemakkelijk
    // bigram-statistiek uit leren ("na 'de' komt 'bal'", etc.), dus de
    // loss MOET dalen.
    const corpus = [
        "de bal ligt op de mat. de bal is blauw.",
        "op de mat ligt de bal. de mat is groen.",
        "de bal is op de mat. de mat is op de bal."
    ].join(' [EOS] ');

    test('de loss daalt over de epochs (backpropagation + SGD werkt)', () => {
        const result = trainModel({
            corpus,
            testTexts: ["de bal"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 150,
            learningRate: 0.5,
            seed: 7
        });

        assert.ok(Number.isFinite(result.initialLoss), 'Initiële loss finite');
        assert.ok(Number.isFinite(result.finalLoss), 'Finale loss finite');
        assert.strictEqual(result.lossHistory.length, 150, 'Eén loss-waarde per epoch');
        assert.ok(
            result.lossHistory.every(Number.isFinite),
            'Alle waarden in de loss-curve finite'
        );
        assert.ok(
            result.finalLoss < result.initialLoss,
            `Loss moet dalen: initieel ${result.initialLoss}, finaal ${result.finalLoss}`
        );
    });

    test('trainModel levert de getrainde artifacts en een test-loss', () => {
        const result = trainModel({
            corpus,
            testTexts: ["de bal"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 30,
            learningRate: 0.5,
            seed: 7
        });

        assert.ok(result.model !== null, 'Model teruggegeven');
        assert.ok(result.embeddings instanceof Map, 'Embeddings teruggegeven');
        assert.ok(result.embeddings.size > 0, 'Embeddings-map niet leeg');
        assert.ok(Array.isArray(result.testResults), 'Testresultaten teruggegeven');
        assert.strictEqual(result.testResults.length, 1, 'Eén meting per testtekst');
        // "de" en "bal" komen voor in het corpus → bekende targets → finite loss.
        assert.ok(Number.isFinite(result.testLoss), `Test-loss finite, kreeg ${result.testLoss}`);
        // Attention-artifact (v2+): drie vierkante matrices [dModel × dModel].
        assert.ok(result.attentionWeights, 'Attention-gewichten teruggegeven');
        for (const name of ['wq', 'wk', 'wv']) {
            const matrix = result.attentionWeights[name];
            assert.ok(Array.isArray(matrix), `${name}: matrix teruggegeven`);
            assert.strictEqual(matrix.length, 8, `${name}: rij-lengte = dModel`);
            assert.ok(matrix.every(row => row.length === 8), `${name}: kolom-lengte = dModel`);
        }

        // Transformer-blok (v3, stap C): LN₁/LN₂ (γ/β per laag) + feed-forward
        // W₁ [dModel × dHidden], W₂ [dHidden × dModel]. dHidden default 128.
        assert.ok(result.block, 'Transformer-blok teruggegeven');
        assert.ok(result.block.layerNorm1 && result.block.layerNorm2, 'LayerNorm-parameters teruggegeven');
        assert.strictEqual(result.block.layerNorm1.gamma.length, 8, 'LN₁ γ: lengte = dModel');
        assert.strictEqual(result.block.layerNorm1.beta.length, 8, 'LN₁ β: lengte = dModel');
        assert.strictEqual(result.block.layerNorm2.gamma.length, 8, 'LN₂ γ: lengte = dModel');
        assert.strictEqual(result.block.layerNorm2.beta.length, 8, 'LN₂ β: lengte = dModel');
        // Na training zijn γ/β bijgewerkt door de optimizer (niet meer exact de
        // initwaarde γ=1/β=0), maar ze moeten finite blijven en nabij de init
        // hangen: LayerNorm mag niet divergeren. (De exacte initwaarden
        //  γ=1/β=0 worden apart gecontroleerd in de domein-tests.)
        for (const gamma of [result.block.layerNorm1.gamma, result.block.layerNorm2.gamma]) {
            assert.ok(gamma.every(v => Number.isFinite(v)), 'γ: alle waarden finite');
            assert.ok(gamma.every(v => v > 0.5 && v < 2), 'γ: nabij initwaarde 1 (geen divergentie)');
        }
        for (const beta of [result.block.layerNorm1.beta, result.block.layerNorm2.beta]) {
            assert.ok(beta.every(v => Number.isFinite(v)), 'β: alle waarden finite');
            assert.ok(beta.every(v => v > -1 && v < 1), 'β: nabij initwaarde 0 (geen divergentie)');
        }
        assert.strictEqual(result.block.feedForward.w1.length, 8, 'W₁: rij-lengte = dModel');
        assert.ok(result.block.feedForward.w1.every(row => row.length === 128), 'W₁: kolom-lengte = dHidden (default 128)');
        assert.strictEqual(result.block.feedForward.w2.length, 128, 'W₂: rij-lengte = dHidden');
        assert.ok(result.block.feedForward.w2.every(row => row.length === 8), 'W₂: kolom-lengte = dModel');
        // Backwards-compat: attentionWeights is een shortcut naar block.attention.
        assert.strictEqual(result.attentionWeights, result.block.attention, 'attentionWeights = shortcut naar block.attention');
    });

    test('dHidden: aangepaste grootte + ongeldige waarde → fail-fast', () => {
        const base = {
            corpus,
            testTexts: ["de bal"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 2,
            learningRate: 0.5,
            seed: 5
        };

        // Geldige dHidden: het blok bouwt met de opgegeven verborgen grootte.
        const geldig = trainModel({ ...base, dHidden: 16 });
        assert.strictEqual(geldig.block.feedForward.w1[0].length, 16, 'dHidden=16: W₁-verborgen grootte');

        // Ongeldige dHidden: fail-fast met netjes fail-resultaat (geen crash).
        const originalError = console.error;
        console.error = () => {};
        try {
            const nul = trainModel({ ...base, dHidden: 0 });
            assert.ok(Number.isNaN(nul.finalLoss), 'dHidden=0: fail-resultaat');
            const fractie = trainModel({ ...base, dHidden: 3.5 });
            assert.ok(Number.isNaN(fractie.finalLoss), 'dHidden=3.5: fail-resultaat');
        } finally {
            console.error = originalError;
        }
    });

    test('testTexts: per-tekst meting + gepoold (posities-gewogen) gemiddelde', () => {
        const result = trainModel({
            corpus,
            testTexts: ["de bal", "op de mat"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 20,
            learningRate: 0.5,
            seed: 7
        });

        assert.strictEqual(result.testResults.length, 2, 'Eén meting per testtekst');
        assert.strictEqual(result.testResults[0].text, 'de bal', 'Teksten in de opgegeven volgorde');
        assert.strictEqual(result.testResults[1].text, 'op de mat');
        for (const { text, loss, positions } of result.testResults) {
            assert.ok(Number.isFinite(loss), `"${text}": loss finite`);
            assert.ok(positions > 0, `"${text}": minstens één bekende positie`);
        }

        // Gepoold gemiddelde = som(loss × posities) / som(posities) — niet het
        // simpele gemiddelde per tekst.
        const expected = result.testResults.reduce((som, r) => som + r.loss * r.positions, 0)
            / result.testResults.reduce((som, r) => som + r.positions, 0);
        assert.ok(
            Math.abs(result.testLoss - expected) < 1e-9,
            `testLoss moet het posities-gewogen gemiddelde zijn: ${result.testLoss} vs ${expected}`
        );
    });

    test('testtekst zonder bekende tokens: NaN-meetwaarde, uit de pooling gehouden', () => {
        const result = trainModel({
            corpus,
            testTexts: ["de bal", "zzz"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 10,
            learningRate: 0.5,
            seed: 7
        });

        assert.ok(Number.isNaN(result.testResults[1].loss), '"zzz": geen bekende tokens → loss NaN');
        assert.strictEqual(result.testResults[1].positions, 0, '"zzz": nul meegetelde posities');
        // De pooling negeert deze tekst volledig: testLoss = de meting van "de bal".
        assert.strictEqual(result.testLoss, result.testResults[0].loss, 'Pooling overslaat tekst zonder posities');
    });

    test('dezelfde seed geeft exact dezelfde loss-curve (reproduceerbaarheid)', () => {
        const options = {
            corpus,
            testTexts: ["de bal"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 20,
            learningRate: 0.5,
            seed: 99
        };

        const run1 = trainModel({ ...options });
        const run2 = trainModel({ ...options });

        assert.deepStrictEqual(run1.lossHistory, run2.lossHistory, 'Curves moeten identiek zijn');
        assert.strictEqual(run1.finalLoss, run2.finalLoss);
    });

    // Groter corpus (dezelfde segmenten herhaald) zodat mini-batches zinvol
    // zijn: > batchSize segmenten → > 1 batch per epoch.
    const bigCorpus = Array.from(
        { length: 8 },
        () => corpus
    ).join(' [EOS] ');

    test('mini-batches: Adam leert en de loss daalt over de epochs', () => {
        const result = trainModel({
            corpus: bigCorpus,
            testTexts: ["de bal"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 60,
            optimizer: 'adam',
            learningRate: 0.05,
            batchSize: 8,
            seed: 11
        });

        assert.ok(Number.isFinite(result.finalLoss), 'Finale loss finite');
        assert.strictEqual(result.lossHistory.length, 60, 'Eén loss-waarde per epoch (niet per batch)');
        assert.ok(
            result.finalLoss < result.initialLoss,
            `Loss moet dalen: initieel ${result.initialLoss}, finaal ${result.finalLoss}`
        );
    });

    test('validationSplit: validatiehistorie gevuld en los van de corpus-loss', () => {
        const result = trainModel({
            corpus: bigCorpus,
            testTexts: ["de bal"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 15,
            learningRate: 0.5,
            batchSize: 4,
            validationSplit: 0.25,
            seed: 13
        });

        assert.strictEqual(result.validationHistory.length, 15, 'Eén validatie-waarde per epoch');
        assert.ok(
            result.validationHistory.every(Number.isFinite),
            'Alle validatie-waarden finite'
        );
        assert.strictEqual(
            result.validationLoss,
            result.validationHistory[result.validationHistory.length - 1],
            'validationLoss = laatste validatie-meting'
        );
    });

    test('validationSplit 0: validatiehistorie leeg en validatieLoss NaN', () => {
        const result = trainModel({
            corpus,
            testTexts: ["de bal"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 5,
            learningRate: 0.5,
            batchSize: 0,
            validationSplit: 0,
            seed: 17
        });

        assert.deepStrictEqual(result.validationHistory, [], 'Geen validatie-metingen');
        assert.ok(Number.isNaN(result.validationLoss), 'validationLoss NaN zonder validatie-split');
    });

    test('onbekende optimizer of ongeldige batchSize/validationSplit → fail-fast', () => {
        const base = {
            corpus,
            testTexts: ["de bal"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 3,
            learningRate: 0.5,
            seed: 5
        };

        // De verwachte foutmeldingen naar console.error vangen: de test hoort
        // te slagen, en de testoutput wordt er niet vuiler van.
        const originalError = console.error;
        console.error = () => {};
        try {
            const badOptimizer = trainModel({ ...base, optimizer: 'momentum' });
            assert.ok(Number.isNaN(badOptimizer.finalLoss), 'Onbekende optimizer: fail-resultaat');

            const badBatchSize = trainModel({ ...base, batchSize: -1 });
            assert.ok(Number.isNaN(badBatchSize.finalLoss), 'Negatieve batchSize: fail-resultaat');

            const badSplit = trainModel({ ...base, validationSplit: 1 });
            assert.ok(Number.isNaN(badSplit.finalLoss), 'validationSplit ≥ 1: fail-resultaat');
        } finally {
            console.error = originalError;
        }
    });

    test('ongeldige testTexts → fail-fast', () => {
        const base = {
            corpus,
            testTexts: ["de bal"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 3,
            learningRate: 0.5,
            seed: 5
        };

        const originalError = console.error;
        console.error = () => {};
        try {
            const leeg = trainModel({ ...base, testTexts: [] });
            assert.ok(Number.isNaN(leeg.finalLoss), 'Lege testTexts: fail-resultaat');

            const geenArray = trainModel({ ...base, testTexts: 'de bal' });
            assert.ok(Number.isNaN(geenArray.finalLoss), 'String i.p.v. array: fail-resultaat');

            const witteTekst = trainModel({ ...base, testTexts: ["   "] });
            assert.ok(Number.isNaN(witteTekst.finalLoss), 'Witte tekst: fail-resultaat');
        } finally {
            console.error = originalError;
        }
    });

    test('mini-batches + Adam: zelfde seed geeft exact dezelfde run (reproduceerbaarheid)', () => {
        const options = {
            corpus: bigCorpus,
            testTexts: ["de bal"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 25,
            optimizer: 'adam',
            learningRate: 0.05,
            batchSize: 6,
            validationSplit: 0.2,
            seed: 23
        };

        const run1 = trainModel({ ...options });
        const run2 = trainModel({ ...options });

        assert.deepStrictEqual(run1.lossHistory, run2.lossHistory, 'Curves moeten identiek zijn');
        assert.deepStrictEqual(
            run1.validationHistory,
            run2.validationHistory,
            'Validatie-curves moeten identiek zijn'
        );
    });

    // Corpus met UNIEKE woorden per segment: het model kan hier niet mee
    // generaliseren, alleen memoriseren — dus de validatie-loss MOET stijgen
    // zodra het model begint te memoriseren. Perfect om early stopping af te
    // dwingen (een herhalend corpus zoals `corpus`/`bigCorpus` niet: daarop
    // "generaliseert" memoriseren verrassend goed).
    const variedCorpus = Array.from({ length: 16 }, (_, s) =>
        Array.from({ length: 12 }, (_, w) => `woord${s}_${w}`).join(' ')
    ).join(' [EOS] ');

    const variedOptions = {
        corpus: variedCorpus,
        testTexts: ["woord0_0 woord0_1"],
        dModel: 8,
        maxSequenceLength: 20,
        maxVocabSize: 250,
        bpeMinimalMaxCount: 2,
        epochs: 60,
        optimizer: 'adam',
        learningRate: 0.05,
        batchSize: 4,
        validationSplit: 0.25,
        earlyStoppingPatience: 4,
        seed: 31
    };

    test('early stopping: stopt vóór het einde en bewaart het beste model', () => {
        const result = trainModel({ ...variedOptions });

        assert.ok(
            result.lossHistory.length < 60,
            `Training moet stoppen vóór 60 epochs, kreeg ${result.lossHistory.length}`
        );
        assert.ok(result.bestEpoch >= 1, 'Beste epoch ≥ 1');
        assert.strictEqual(
            result.bestValidationLoss,
            Math.min(...result.validationHistory),
            'bestValidationLoss = minimum van de validatiehistorie'
        );
        assert.strictEqual(
            result.bestEpoch,
            result.validationHistory.indexOf(result.bestValidationLoss) + 1,
            'bestEpoch hoort bij de beste validatie-meting'
        );
    });

    test('early stopping is reproduceerbaar (zelfde seed → zelfde stoppunt)', () => {
        const run1 = trainModel({ ...variedOptions });
        const run2 = trainModel({ ...variedOptions });

        assert.strictEqual(run1.bestEpoch, run2.bestEpoch, 'Zelfde stoppunt');
        assert.deepStrictEqual(run1.lossHistory, run2.lossHistory, 'Zelfde curve');
        assert.deepStrictEqual(run1.validationHistory, run2.validationHistory, 'Zelfde validatiehistorie');
    });

    test('earlyStoppingPatience zonder validationSplit → fail-fast', () => {
        const base = {
            corpus,
            testTexts: ["de bal"],
            dModel: 8,
            maxSequenceLength: 20,
            maxVocabSize: 25,
            bpeMinimalMaxCount: 2,
            epochs: 3,
            learningRate: 0.5,
            seed: 5
        };

        const originalError = console.error;
        console.error = () => {};
        try {
            const result = trainModel({ ...base, validationSplit: 0, earlyStoppingPatience: 5 });
            assert.ok(Number.isNaN(result.finalLoss), 'Fail-resultaat zonder validatie-metingen');
        } finally {
            console.error = originalError;
        }
    });
});