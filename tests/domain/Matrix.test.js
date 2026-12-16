import { test, describe } from 'node:test';
import assert from 'node:assert';
import { matrixMultiply, addVectors, matrixTranspose, addMatrices } from '../../src/domain/math/Matrix.js';
import { softmax } from '../../src/domain/math/Softmax.js';
import { crossEntropyLoss, crossEntropyGradient } from '../../src/domain/model/Loss.js';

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

    test('matrixTranspose swaps rows and columns', () => {
        const A = [[1, 2, 3], [4, 5, 6]];
        // Expected: 2x3 -> 3x2
        assert.deepStrictEqual(matrixTranspose(A), [[1, 4], [2, 5], [3, 6]]);
    });

    test('matrixTranspose of a transpose is the original', () => {
        const A = [[1, 2], [3, 4], [5, 6]];
        assert.deepStrictEqual(matrixTranspose(matrixTranspose(A)), A);
    });

    test('matrixTranspose returns null for empty input', () => {
        assert.strictEqual(matrixTranspose([]), null);
    });

    test('addMatrices telt twee matrices element-wise op', () => {
        const A = [[1, 2], [3, 4]];
        const B = [[10, 20], [30, 40]];
        // Expected: [[11, 22], [33, 44]]
        assert.deepStrictEqual(addMatrices(A, B), [[11, 22], [33, 44]]);
    });

    test('addMatrices returns null bij een vorm-mismatch', () => {
        const A = [[1, 2], [3, 4]];
        const B = [[1, 2, 3], [4, 5, 6]]; // andere breedte
        assert.strictEqual(addMatrices(A, B), null);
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

    test('crossEntropyGradient equals probabilities minus one-hot', () => {
        // Hand-berekend voorbeeld: 2 posities, 3 klassen.
        const probs = [
            [0.2, 0.7, 0.1], // target = 1 -> gradient [0.2, -0.3, 0.1]
            [0.5, 0.3, 0.2]  // target = 2 -> gradient [0.5, 0.3, -0.8]
        ];
        const targets = [1, 2];

        const gradient = crossEntropyGradient(probs, targets);

        // Regel: dLogits[i][j] = p[i][j] - onehot(j, target_i)
        assert.ok(Math.abs(gradient[0][0] - 0.2) < 1e-12);
        assert.ok(Math.abs(gradient[0][1] - (0.7 - 1)) < 1e-12);
        assert.ok(Math.abs(gradient[0][2] - 0.1) < 1e-12);
        assert.ok(Math.abs(gradient[1][0] - 0.5) < 1e-12);
        assert.ok(Math.abs(gradient[1][1] - 0.3) < 1e-12);
        assert.ok(Math.abs(gradient[1][2] - (0.2 - 1)) < 1e-12);

        // Elke rij telt op tot 0 (softmax-gradienten sommeren tot nul).
        for (const row of gradient) {
            const sum = row.reduce((a, b) => a + b, 0);
            assert.ok(Math.abs(sum) < 1e-12, `Row should sum to 0, got ${sum}`);
        }
    });

    test('crossEntropyGradient returns null on dimension mismatch', () => {
        const probs = [[0.5, 0.5]];
        assert.strictEqual(crossEntropyGradient(probs, [0, 1]), null);
    });
});