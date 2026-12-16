import { test, describe } from 'node:test';
import assert from 'node:assert';
import { createAdam } from '../../src/domain/optimizer/Adam.js';

describe('Adam (domain/optimizer)', () => {

    // De standaard-hyperparameters uit de Adam-paper (Kingma & Ba, 2015).
    const B1 = 0.9;
    const B2 = 0.999;
    const EPS = 1e-8;

    test('beginStep() is verplicht vóór de eerste update (bias-correctie)', () => {
        const adam = createAdam();

        // Zonder beginStep() mag de update níét plaatsvinden (t = 0 zou
        // door 1 - beta^0 = 0 delen → oneindig).
        const vector = [1, 2];
        const ok = adam.updateVector('bias', vector, [0.5, -1], 0.1);

        assert.strictEqual(ok, false, 'Update zonder beginStep() moet false zijn');
        assert.deepStrictEqual(vector, [1, 2], 'Vector mag ongewijzigd zijn');
        assert.strictEqual(adam.getStep(), 0, 'Stand-teller blijft op 0');
    });

    test('eerste stap is een "sign-stap": grootte ≈ lr, onafhankelijk van gradiëntgrootte', () => {
        // Met t = 1: m̂ = g en v̂ = g² (bias-correctie heft de (1-β)-factoren
        // weg), dus de stap = lr · g / (|g| + ε) ≈ lr · sign(g). Zelfs een
        // gradiënt van 1000 levert dus maar één lr-stap — dat is precies het
        // "afplatten" dat Adam stabiliseert.
        const adam = createAdam();
        adam.beginStep();

        const vector = [0, 0];
        adam.updateVector('bias', vector, [1000, -0.001], 0.1);

        assert.ok(Math.abs(vector[0] - (-0.1)) < 1e-3, `Element 0: ≈ -lr, kreeg ${vector[0]}`);
        assert.ok(Math.abs(vector[1] - (0.1)) < 1e-3, `Element 1: ≈ +lr, kreeg ${vector[1]}`);
    });

    test('een nul-gradiënt verandert de parameters niet', () => {
        const adam = createAdam();
        adam.beginStep();

        const vector = [1.5, -2.5];
        adam.updateVector('bias', vector, [0, 0], 0.5);

        assert.deepStrictEqual(vector, [1.5, -2.5]);
    });

    test('de state (momenten) blijft bewaard: tegengestelde gradiënten dempen de tweede stap', () => {
        // t=1 met g=+1 → stap ≈ lr. t=2 met g=-1: m is dan nog (deels) +1,
        // dus de update wordt klein (momentum dempt de ommekeer). Dit bewijst
        // dat Adam WEL state heeft — het verschil met stateless SGD.
        const adam = createAdam();

        const vector = [0];
        adam.beginStep();
        adam.updateVector('s', vector, [1], 0.1);
        const firstChange = Math.abs(vector[0]);

        adam.beginStep();
        adam.updateVector('s', vector, [-1], 0.1);
        const secondChange = Math.abs(vector[0] + firstChange);

        assert.ok(firstChange > 0.05, `Eerste stap ≈ lr, kreeg ${firstChange}`);
        assert.ok(secondChange < firstChange / 5, `Tweede stap moet gedempt zijn: ${secondChange} vs ${firstChange}`);
        assert.strictEqual(adam.getStep(), 2, 'Twee stappen geteld');
    });

    test('updateMatrix past elk element aan en werkt in-place', () => {
        const adam = createAdam();
        adam.beginStep();

        const matrix = [[0, 0], [0, 0]];
        const ok = adam.updateMatrix('weights', matrix, [[1000, 0.001], [2, -2]], 0.1);

        assert.ok(ok, 'Matrix-update moet succesvol zijn');
        for (const row of matrix) {
            for (const value of row) {
                // Sign-stap: elke update is ≈ ±lr, ongeacht de gradiëntgrootte.
                assert.ok(Math.abs(Math.abs(value) - 0.1) < 1e-3, `≈ lr, kreeg ${value}`);
            }
        }
        assert.ok(matrix[0][0] < 0, 'Gradiënt +1000 → negatieve stap');
        assert.ok(matrix[1][1] > 0, 'Gradiënt -2 → positieve stap');
    });

    test('updateMatrix returned false bij rij-lengte-mismatch', () => {
        const adam = createAdam();
        adam.beginStep();

        const matrix = [[1, 2], [3, 4]];
        const gradient = [[0.1, 0.2]]; // maar 1 rij

        assert.strictEqual(adam.updateMatrix('weights', matrix, gradient, 0.1), false);
        assert.deepStrictEqual(matrix, [[1, 2], [3, 4]], 'Matrix mag niet aangepast zijn');
    });

    test('updateMatrix returned false bij kolom-mismatch binnen een rij', () => {
        const adam = createAdam();
        adam.beginStep();

        const matrix = [[1, 2], [3, 4]];
        const gradient = [[0.1, 0.2, 0.3], [0.4, 0.5]]; // rij 0 heeft 3 kolommen

        assert.strictEqual(adam.updateMatrix('weights', matrix, gradient, 0.1), false);
        assert.deepStrictEqual(matrix, [[1, 2], [3, 4]], 'Matrix mag niet aangepast zijn');
    });

    test('ongeldige hyperparameters gooien een duidelijke RangeError (fail-fast)', () => {
        assert.throws(() => createAdam({ beta1: 1 }), RangeError, /beta1/);
        assert.throws(() => createAdam({ beta1: -0.1 }), RangeError, /beta1/);
        assert.throws(() => createAdam({ beta2: 1 }), RangeError, /beta2/);
        assert.throws(() => createAdam({ epsilon: 0 }), RangeError, /epsilon/);
        assert.throws(() => createAdam({ epsilon: -1e-8 }), RangeError, /epsilon/);
    });
});