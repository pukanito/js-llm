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
});