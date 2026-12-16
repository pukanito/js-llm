import { test, describe } from 'node:test';
import assert from 'node:assert';
import { generateInputTensor } from '../../src/domain/model/InputTensor.js';

describe('InputTensor (domain/model)', () => {

    // Kleine fixture: 3 tokens, dModel = 4, PE-matrix van 3 posities.
    const embeddings = new Map([
        ['a', [0.1, 0.2, 0.3, 0.4]],
        ['b', [1.0, -1.0, 0.5, 0.0]],
        ['c', [0.0, 0.0, 0.0, 0.5]]
    ]);
    const peMatrix = [
        [10, 0, 10, 0],
        [0, 10, 0, 10],
        [10, 0, 10, 0]
    ];

    test('bouwt X met de juiste vorm: [sequentie-lengte x dModel]', () => {
        const X = generateInputTensor(['a', 'b', 'c'], embeddings, peMatrix);

        assert.strictEqual(X.length, 3, 'rij-lengte = sequentie-lengte');
        assert.strictEqual(X[0].length, 4, 'kolom-lengte = dModel');
        assert.ok(X.every(row => row.every(Number.isFinite)), 'alle waarden finite');
    });

    test('X[i] = embedding(token i) + PE(i), element per element', () => {
        const X = generateInputTensor(['b'], embeddings, peMatrix);

        // b = [1.0, -1.0, 0.5, 0.0] + PE(0) = [10, 0, 10, 0]
        assert.deepStrictEqual(X[0], [11.0, -1.0, 10.5, 0.0]);
    });

    test('werpt RangeError als de sequentie langer is dan de PE-matrix', () => {
        assert.throws(
            () => generateInputTensor(['a', 'b', 'c'], embeddings, peMatrix.slice(0, 2)),
            RangeError
        );
    });

    test('werpt Error als een token geen embedding heeft', () => {
        assert.throws(
            () => generateInputTensor(['a', 'xyz'], embeddings, peMatrix),
            /xyz/
        );
    });
});
