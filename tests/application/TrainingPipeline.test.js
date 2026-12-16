import { test, describe } from 'node:test';
import assert from 'node:assert';
import { runPipeline } from '../../src/application/TrainingPipeline.js';

describe('TrainingPipeline (application)', () => {

    test('runPipeline runs and returns a numeric loss', () => {
        const corpus = "aabbcc aabbcc aabbcc";
        const result = runPipeline({
            corpus,
            // "abc" → 3 tokens ('a','b','c'): genoeg (input, target)-paren
            // voor next-token loss. ("aab" is in dit vocabulaire 1 token.)
            testTexts: ["abc"],
            dModel: 8,
            maxSequenceLength: 10,
            maxVocabSize: 10,
            bpeMinimalMaxCount: 1
        });

        assert.ok(Array.isArray(result.tokenSequence));
        assert.ok(result.tokenSequence.length > 0);
        assert.strictEqual(typeof result.loss, 'number');
        assert.ok(!Number.isNaN(result.loss), 'Loss should not be NaN');
    });

    test('runPipeline geeft NaN-loss als de testtekst < 2 tokens levert', () => {
        const corpus = "aabbcc aabbcc aabbcc";
        const result = runPipeline({
            corpus,
            testTexts: ["aab"], // 1 token → geen (input, target)-paar
            dModel: 8,
            maxSequenceLength: 10,
            maxVocabSize: 10,
            bpeMinimalMaxCount: 1
        });

        assert.ok(Number.isNaN(result.loss), 'Zonder volgend token is er geen next-token loss');
    });

    test('runPipeline gebruikt een geladen (getraind) model-artifact', () => {
        const vocabulary = ['de', 'bal', 'ligt', 'op', 'mat', ' '];
        const dModel = 4;
        const dHidden = 5;
        const trainedModel = {
            version: 3,
            dModel,
            dHidden,
            vocabSize: vocabulary.length,
            vocabulary,
            embeddings: Object.fromEntries(
                vocabulary.map(token => [token, [0.1, 0.2, 0.3, 0.4]])
            ),
            weights: Array.from({ length: dModel }, () => new Array(vocabulary.length).fill(0.05)),
            bias: new Array(vocabulary.length).fill(0.01),
            // Attention-gewichten: elk [dModel × dModel].
            attentionWeights: {
                wq: Array.from({ length: dModel }, () => new Array(dModel).fill(0.02)),
                wk: Array.from({ length: dModel }, () => new Array(dModel).fill(-0.02)),
                wv: Array.from({ length: dModel }, () => new Array(dModel).fill(0.01))
            },
            // Transformer-blok (v3): LN-parameters + feed-forward-gewichten.
            layerNorm1: {
                gamma: new Array(dModel).fill(1),
                beta: new Array(dModel).fill(0)
            },
            layerNorm2: {
                gamma: new Array(dModel).fill(1),
                beta: new Array(dModel).fill(0)
            },
            feedForward: {
                w1: Array.from({ length: dModel }, () => new Array(dHidden).fill(0.03)),
                w2: Array.from({ length: dHidden }, () => new Array(dModel).fill(-0.03))
            },
            metadata: {}
        };

        // Corpus mag nonsense zijn: in de getrainde-modus wordt het niet
        // gebruikt (het vocabulaire komt uit het artifact).
        const result = runPipeline({
            corpus: "nonsens",
            testTexts: ["de bal"],
            dModel,
            maxSequenceLength: 10,
            maxVocabSize: 10,
            bpeMinimalMaxCount: 1,
            trainedModel
        });

        // 'de' + ' ' + 'bal' → greedy longest match met het geladen vocabulaire.
        assert.deepStrictEqual(result.tokenSequence, ['de', ' ', 'bal']);
        assert.strictEqual(typeof result.loss, 'number');
        assert.ok(!Number.isNaN(result.loss), 'Loss should not be NaN');
    });

    test('runPipeline evalueert ALLE testteksten (per tekst + gepoold gemiddelde)', () => {
        const vocabulary = ['de', 'bal', 'op', 'mat', ' '];
        const dModel = 4;
        const dHidden = 5;
        const trainedModel = {
            version: 3,
            dModel,
            dHidden,
            vocabSize: vocabulary.length,
            vocabulary,
            embeddings: Object.fromEntries(
                vocabulary.map(token => [token, [0.1, 0.2, 0.3, 0.4]])
            ),
            weights: Array.from({ length: dModel }, () => new Array(vocabulary.length).fill(0.05)),
            bias: new Array(vocabulary.length).fill(0.01),
            attentionWeights: {
                wq: Array.from({ length: dModel }, () => new Array(dModel).fill(0.02)),
                wk: Array.from({ length: dModel }, () => new Array(dModel).fill(-0.02)),
                wv: Array.from({ length: dModel }, () => new Array(dModel).fill(0.01))
            },
            layerNorm1: {
                gamma: new Array(dModel).fill(1),
                beta: new Array(dModel).fill(0)
            },
            layerNorm2: {
                gamma: new Array(dModel).fill(1),
                beta: new Array(dModel).fill(0)
            },
            feedForward: {
                w1: Array.from({ length: dModel }, () => new Array(dHidden).fill(0.03)),
                w2: Array.from({ length: dHidden }, () => new Array(dModel).fill(-0.03))
            },
            metadata: {}
        };

        const result = runPipeline({
            corpus: "nonsens",
            testTexts: ["de bal", "op mat"],
            dModel,
            maxSequenceLength: 10,
            maxVocabSize: 10,
            bpeMinimalMaxCount: 1,
            trainedModel
        });

        assert.strictEqual(result.testResults.length, 2, 'Eén meting per testtekst');
        assert.strictEqual(result.testResults[0].text, 'de bal');
        assert.strictEqual(result.testResults[1].text, 'op mat');
        assert.ok(Number.isFinite(result.testResults[0].loss), 'Eerste tekst: finite loss');
        assert.ok(Number.isFinite(result.testResults[1].loss), 'Tweede tekst: finite loss');

        // Gepoold gemiddelde = som(loss × posities) / som(posities).
        const expected = result.testResults.reduce((som, r) => som + r.loss * r.positions, 0)
            / result.testResults.reduce((som, r) => som + r.positions, 0);
        assert.ok(
            Math.abs(result.testLoss - expected) < 1e-9,
            `testLoss moet het posities-gewogen gemiddelde zijn: ${result.testLoss} vs ${expected}`
        );
    });

    test('runPipeline met ongeldige testTexts → fail-fast (NaN + lege testResults)', () => {
        const originalError = console.error;
        console.error = () => {};
        try {
            const result = runPipeline({
                corpus: "aabbcc",
                testTexts: [],
                dModel: 4,
                maxSequenceLength: 10,
                maxVocabSize: 10,
                bpeMinimalMaxCount: 1
            });
            assert.ok(Number.isNaN(result.loss), 'Lege testTexts: loss NaN');
            assert.deepStrictEqual(result.testResults, [], 'Lege testresultaten');
        } finally {
            console.error = originalError;
        }
    });
});