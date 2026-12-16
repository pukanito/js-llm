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
            testText: "de bal",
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
            testText: "de bal",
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
        assert.ok(Array.isArray(result.tokenSequence), 'Testtekst-getokens teruggegeven');
        // "de" en "bal" komen voor in het corpus → bekende targets → finite loss.
        assert.ok(Number.isFinite(result.testLoss), `Test-loss finite, kreeg ${result.testLoss}`);
        // Attention-artifact (v2): drie vierkante matrices [dModel × dModel].
        assert.ok(result.attentionWeights, 'Attention-gewichten teruggegeven');
        for (const name of ['wq', 'wk', 'wv']) {
            const matrix = result.attentionWeights[name];
            assert.ok(Array.isArray(matrix), `${name}: matrix teruggegeven`);
            assert.strictEqual(matrix.length, 8, `${name}: rij-lengte = dModel`);
            assert.ok(matrix.every(row => row.length === 8), `${name}: kolom-lengte = dModel`);
        }
    });

    test('dezelfde seed geeft exact dezelfde loss-curve (reproduceerbaarheid)', () => {
        const options = {
            corpus,
            testText: "de bal",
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
            testText: "de bal",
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
            testText: "de bal",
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
            testText: "de bal",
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
            testText: "de bal",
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

    test('mini-batches + Adam: zelfde seed geeft exact dezelfde run (reproduceerbaarheid)', () => {
        const options = {
            corpus: bigCorpus,
            testText: "de bal",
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
        testText: "woord0_0 woord0_1",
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
            testText: "de bal",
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