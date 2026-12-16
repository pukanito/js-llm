import { test, describe } from 'node:test';
import assert from 'node:assert';
import { runPipeline } from '../../src/application/TrainingPipeline.js';

describe('TrainingPipeline (application)', () => {

    test('runPipeline runs and returns a numeric loss', () => {
        const corpus = "aabbcc aabbcc aabbcc";
        const result = runPipeline({
            corpus,
            testText: "aab",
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
});