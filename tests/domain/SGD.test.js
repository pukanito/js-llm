import { test, describe } from 'node:test';
import assert from 'node:assert';
import { sgdUpdateMatrix, sgdUpdateVector } from '../../src/domain/optimizer/SGD.js';

describe('SGD (domain/optimizer)', () => {

    test('sgdUpdateVector beweegt elk element tegen de gradiënt in', () => {
        const vector = [1, 2, 3];
        const gradient = [0.5, -1, 2];
        const learningRate = 0.1;

        const ok = sgdUpdateVector(vector, gradient, learningRate);

        assert.ok(ok, 'Update moet succesvol zijn');
        // v[k] ← v[k] - lr * gradient[k]
        assert.ok(Math.abs(vector[0] - (1 - 0.1 * 0.5)) < 1e-12);  // 0.95
        assert.ok(Math.abs(vector[1] - (2 - 0.1 * -1)) < 1e-12);   // 2.1
        assert.ok(Math.abs(vector[2] - (3 - 0.1 * 2)) < 1e-12);    // 2.8
    });

    test('sgdUpdateVector verandert niets bij een nul-gradiënt', () => {
        const vector = [1.5, -2.5];
        const gradient = [0, 0];

        sgdUpdateVector(vector, gradient, 0.5);

        assert.deepStrictEqual(vector, [1.5, -2.5]);
    });

    test('sgdUpdateVector returned false bij lengte-mismatch', () => {
        const vector = [1, 2, 3];
        const gradient = [0.1, 0.2]; // te kort

        assert.strictEqual(sgdUpdateVector(vector, gradient, 0.1), false);
        assert.deepStrictEqual(vector, [1, 2, 3], 'Vector mag niet aangepast zijn');
    });

    test('sgdUpdateMatrix beweegt elk element tegen de gradiënt in', () => {
        const matrix = [[1, 2], [3, 4]];
        const gradient = [[0.5, -1], [2, 0.5]];
        const learningRate = 0.2;

        const ok = sgdUpdateMatrix(matrix, gradient, learningRate);

        assert.ok(ok, 'Update moet succesvol zijn');
        // M[i][j] ← M[i][j] - lr * gradient[i][j]
        assert.ok(Math.abs(matrix[0][0] - (1 - 0.2 * 0.5)) < 1e-12);  // 0.9
        assert.ok(Math.abs(matrix[0][1] - (2 - 0.2 * -1)) < 1e-12);   // 2.2
        assert.ok(Math.abs(matrix[1][0] - (3 - 0.2 * 2)) < 1e-12);    // 2.6
        assert.ok(Math.abs(matrix[1][1] - (4 - 0.2 * 0.5)) < 1e-12);  // 3.9
    });

    test('sgdUpdateMatrix returned false bij dimensie-mismatch', () => {
        const matrix = [[1, 2], [3, 4]];
        const gradient = [[0.1, 0.2]]; // maar 1 rij

        assert.strictEqual(sgdUpdateMatrix(matrix, gradient, 0.1), false);
        assert.deepStrictEqual(matrix, [[1, 2], [3, 4]], 'Matrix mag niet aangepast zijn');
    });

    test('een SGD-stap met lr=0 verandert de parameters niet', () => {
        const vector = [7, 8];
        sgdUpdateVector(vector, [100, -100], 0);
        assert.deepStrictEqual(vector, [7, 8]);
    });
});