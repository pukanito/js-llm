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
            testText: "abc",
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
            testText: "aab", // 1 token → geen (input, target)-paar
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
        const trainedModel = {
            version: 2,
            dModel,
            vocabSize: vocabulary.length,
            vocabulary,
            embeddings: Object.fromEntries(
                vocabulary.map(token => [token, [0.1, 0.2, 0.3, 0.4]])
            ),
            weights: Array.from({ length: dModel }, () => new Array(vocabulary.length).fill(0.05)),
            bias: new Array(vocabulary.length).fill(0.01),
            // Attention-gewichten (v2-artifact): elk [dModel × dModel].
            attentionWeights: {
                wq: Array.from({ length: dModel }, () => new Array(dModel).fill(0.02)),
                wk: Array.from({ length: dModel }, () => new Array(dModel).fill(-0.02)),
                wv: Array.from({ length: dModel }, () => new Array(dModel).fill(0.01))
            },
            metadata: {}
        };

        // Corpus mag nonsense zijn: in de getrainde-modus wordt het niet
        // gebruikt (het vocabulaire komt uit het artifact).
        const result = runPipeline({
            corpus: "nonsens",
            testText: "de bal",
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
});