import { test, describe } from 'node:test';
import assert from 'node:assert';
import { matrixMultiply, addVectors } from '../../src/domain/math/Matrix.js';
import { softmax } from '../../src/domain/math/Softmax.js';
import { crossEntropyLoss } from '../../src/domain/model/Loss.js';

describe('Matrix (domain/math)', () => {

    test('matrixMultiply works for simple matrices', () => {
        const A = [[1, 2], [3, 4]];
        const B = [[5, 6], [7, 8]];
        // Expected: [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]] = [[19, 22], [43, 50]]
        const result = matrixMultiply(A, B);
        assert.deepStrictEqual(result, [[19, 22], [43, 50]]);
    });

    test('addVectors handles dimension mismatch gracefully', () => {
        const v1 = [1, 2, 3];
        const v2 = [1, 2]; // Too short
        const result = addVectors(v1, v2);
        assert.strictEqual(result, null, 'Should return null on dimension mismatch');
    });
});

describe('Softmax (domain/math)', () => {

    test('softmax returns probabilities that sum to 1', () => {
        const logits = [1, 2, 3];
        const probs = softmax(logits);
        const sum = probs.reduce((a, b) => a + b, 0);
        assert.ok(Math.abs(sum - 1.0) < 0.0001, `Sum was ${sum}, expected ~1.0`);
        // Softmax of [1,2,3] should have the highest probability at index 2
        assert.ok(probs[2] > probs[1] && probs[1] > probs[0]);
    });
});

describe('Loss / CrossEntropy (domain/model)', () => {

    test('crossEntropyLoss returns lower loss for correct predictions', () => {
        // Probability matrix: 2 examples, 2 classes each
        const probs = [
            [0.9, 0.1], // Example 1: high prob for class 0
            [0.1, 0.9]  // Example 2: high prob for class 1
        ];
        // True indices: [0, 1] -> both correct
        const trueIdxCorrect = [0, 1];

        // True indices: [1, 0] -> both wrong
        const trueIdxWrong = [1, 0];

        const lossCorrect = crossEntropyLoss(probs, trueIdxCorrect);
        const lossWrong = crossEntropyLoss(probs, trueIdxWrong);

        assert.ok(lossCorrect < lossWrong, `Correct loss (${lossCorrect}) should be lower than wrong loss (${lossWrong})`);
    });
});