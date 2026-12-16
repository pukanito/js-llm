import { test, describe } from 'node:test';
import assert from 'node:assert';
import { gelu, geluDerivative, createFeedForwardWeights, feedForwardForward } from '../../src/domain/model/FeedForward.js';
import { computeFeedForwardGradients } from '../../src/domain/model/Backpropagation.js';
import { createRng } from '../../src/domain/math/random.js';

/**
 * Helper: een SCALAIRE "loss" die alleen afhangt van de FFN-output:
 *
 *   L(O) = sommen van O[i][j] * dOut[i][j]
 *
 * Lineair in O, dus de exacte foutstroom t.o.v. O is dOut — precies wat
 * computeFeedForwardGradients verwacht. Zelfde techniek als Attention.test.js.
 */
function feedForwardLoss(output, dOut) {
    let total = 0;
    for (let i = 0; i < output.length; i++) {
        for (let j = 0; j < output[i].length; j++) {
            total += output[i][j] * dOut[i][j];
        }
    }
    return total;
}

describe('FeedForward (domain/model)', () => {

    // Klein, volledig deterministisch setje: dModel=3, dHidden=4, seq=3.
    const dModel = 3;
    const dHidden = 4;
    const seqLen = 3;
    const rng = createRng(77);

    const X = Array.from({ length: seqLen }, () =>
        Array.from({ length: dModel }, () => rng() * 2 - 1)
    );
    const weights = createFeedForwardWeights(dModel, dHidden, createRng(123));
    const dOut = Array.from({ length: seqLen }, () =>
        Array.from({ length: dModel }, () => rng() * 2 - 1)
    );

    test('gelu: eigenschappen van de non-linealiteit', () => {
        assert.ok(Math.abs(gelu(0)) < 1e-12, 'gelu(0) = 0');
        // Grote positieve waarden: GELU(x) ≈ x (bijna lineair).
        assert.ok(Math.abs(gelu(5) - 5) < 0.01, 'gelu(5) ≈ 5');
        // Grote negatieve waarden: zachtjes afgesloten richting 0.
        assert.ok(Math.abs(gelu(-5)) < 0.01, 'gelu(-5) ≈ 0');
        // Zachte "knie": kleine negatieve waarden komen ZACHT door (ReLU zou
        // hier hard op 0 kappen), en de output blijft begrensd rond de knie.
        assert.ok(gelu(-0.5) > -0.5 && gelu(-0.5) < 0, 'gelu(-0.5) is een klein negatief getal');
        // Voor x ≥ 0 is GELU strikt monotoon groeiend (de "hockey stick"-kant).
        let previous = -Infinity;
        for (let x = 0; x <= 4; x += 0.1) {
            const value = gelu(x);
            assert.ok(value > previous, `gelu moet monotoon zijn bij x=${x}`);
            previous = value;
        }
        // Ver voor links: zachtjes afgesloten richting 0 (begrensd, geen explosie).
        for (const x of [-2, -3, -5, -10]) {
            assert.ok(Math.abs(gelu(x)) < 0.05, `gelu(${x}) moet ~0 zijn, kreeg ${gelu(x)}`);
        }
    });

    test('geluDerivative: ≈ centrale differentie van gelu', () => {
        const epsilon = 1e-6;
        for (const x of [-3, -1, -0.3, 0, 0.7, 2, 5]) {
            const numerical = (gelu(x + epsilon) - gelu(x - epsilon)) / (2 * epsilon);
            assert.ok(
                Math.abs(numerical - geluDerivative(x)) < 1e-5,
                `geluDerivative(${x}): analytisch ${geluDerivative(x)}, numeriek ${numerical}`
            );
        }
    });

    test('createFeedForwardWeights: juiste vormen, kleine waarden, reproduceerbaar', () => {
        const w = createFeedForwardWeights(dModel, dHidden, createRng(5));
        assert.strictEqual(w.w1.length, dModel, 'w1: rij-lengte = dModel');
        assert.ok(w.w1.every(row => row.length === dHidden), 'w1: kolom-lengte = dHidden');
        assert.strictEqual(w.w2.length, dHidden, 'w2: rij-lengte = dHidden');
        assert.ok(w.w2.every(row => row.length === dModel), 'w2: kolom-lengte = dModel');
        assert.ok(
            [...w.w1, ...w.w2].every(row => row.every(v => Number.isFinite(v) && Math.abs(v) <= 0.1)),
            'Waarden binnen de init-stijl [-0.1, 0.1]'
        );

        // Zelfde seed → zelfde gewichten (het RNG-orde-contract: w₁ vóór w₂).
        const a = createFeedForwardWeights(dModel, dHidden, createRng(9));
        const b = createFeedForwardWeights(dModel, dHidden, createRng(9));
        assert.deepStrictEqual(a, b, 'Gedeelde seed moet identieke initiële gewichten geven');
    });

    test('createFeedForwardWeights gooit een RangeError bij ongeldige maten', () => {
        assert.throws(() => createFeedForwardWeights(0, dHidden), RangeError);
        assert.throws(() => createFeedForwardWeights(dModel, 0), RangeError);
        assert.throws(() => createFeedForwardWeights(dModel, 2.5), RangeError);
    });

    test('feedForwardForward: juiste vormen en finite waarden', () => {
        const { output } = feedForwardForward(X, weights);
        assert.ok(Array.isArray(output), 'output is een matrix');
        assert.strictEqual(output.length, seqLen, 'output: rij-lengte = sequentie-lengte');
        assert.strictEqual(output[0].length, dModel, 'output: kolom-lengte = dModel');
        assert.ok(output.every(row => row.every(Number.isFinite)), 'Alle output-waarden finite');
    });

    test('feedForwardForward: nul-gewichten → nul-output (de residual alleen toont de input)', () => {
        const zeroWeights = {
            w1: Array.from({ length: dModel }, () => new Array(dHidden).fill(0)),
            w2: Array.from({ length: dHidden }, () => new Array(dModel).fill(0))
        };
        const { output } = feedForwardForward(X, zeroWeights);
        assert.ok(output, 'Forward pass moet slagen');
        for (const row of output) {
            assert.ok(row.every(v => Math.abs(v) < 1e-12), 'Nul-gewichten moeten nul-output geven');
        }
    });

    test('feedForwardForward geeft output null bij lege X of verkeerde gewichtsvorm', () => {
        assert.strictEqual(feedForwardForward([], weights).output, null, 'Lege X');
        assert.strictEqual(feedForwardForward([[]], weights).output, null, 'Rij met lengte 0');
        assert.strictEqual(feedForwardForward(X, null).output, null, 'Gewichten ontbreken');

        const w1TeLang = {
            w1: weights.w1.map(row => [...row, 0.05]), // kolom-lengte ≠ dHidden
            w2: weights.w2
        };
        assert.strictEqual(feedForwardForward(X, w1TeLang).output, null, 'w1 met verkeerde verborgen breedte');

        const w2Verkeerd = { w1: weights.w1, w2: weights.w2.map(row => row.slice(0, 2)) };
        assert.strictEqual(feedForwardForward(X, w2Verkeerd).output, null, 'w2 met verkeerde vorm');
    });

    test('NUMERICAL GRADIENT CHECK: analytische gradients ≈ centrale differenties', () => {
        // Dezelfde techniek als Attention.test.js: als de analytische formule
        // fout is, komt de numerieke differentie nooit overeen.
        const epsilon = 1e-6;
        const tol = 1e-5;

        const { output } = feedForwardForward(X, weights);
        assert.ok(output, 'Forward pass moet slagen voor de gradient-check');

        const grads = computeFeedForwardGradients({ input: X, dOutput: dOut, weights });
        assert.ok(grads.dW1 && grads.dW2 && grads.dX,
            'computeFeedForwardGradients moet slagen voor de gradient-check');

        // -- Check dW1/dW2: perturbeer elk gewicht-element ± epsilon --
        for (const [name, analytical] of [['w1', grads.dW1], ['w2', grads.dW2]]) {
            for (let j = 0; j < analytical.length; j++) {
                for (let k = 0; k < analytical[j].length; k++) {
                    const original = weights[name][j][k];

                    weights[name][j][k] = original + epsilon;
                    const lossPlus = feedForwardLoss(feedForwardForward(X, weights).output, dOut);

                    weights[name][j][k] = original - epsilon;
                    const lossMinus = feedForwardLoss(feedForwardForward(X, weights).output, dOut);

                    weights[name][j][k] = original; // herstellen

                    const numerical = (lossPlus - lossMinus) / (2 * epsilon);
                    assert.ok(
                        Math.abs(numerical - analytical[j][k]) < tol,
                        `d${name}[${j}][${k}]: analytisch ${analytical[j][k]}, numeriek ${numerical}`
                    );
                }
            }
        }

        // -- Check dX: perturbeer elke input-waarde X[i][j] --
        for (let i = 0; i < seqLen; i++) {
            for (let j = 0; j < dModel; j++) {
                const original = X[i][j];

                X[i][j] = original + epsilon;
                const lossPlus = feedForwardLoss(feedForwardForward(X, weights).output, dOut);

                X[i][j] = original - epsilon;
                const lossMinus = feedForwardLoss(feedForwardForward(X, weights).output, dOut);

                X[i][j] = original;

                const numerical = (lossPlus - lossMinus) / (2 * epsilon);
                assert.ok(
                    Math.abs(numerical - grads.dX[i][j]) < tol,
                    `dX[${i}][${j}]: analytisch ${grads.dX[i][j]}, numeriek ${numerical}`
                );
            }
        }
    });

    test('computeFeedForwardGradients geeft nulls bij verkeerde vormen', () => {
        const fout = { w1: weights.w1.map(row => row.slice(0, 2)), w2: weights.w2 };
        const grads = computeFeedForwardGradients({ input: X, dOutput: dOut, weights: fout });
        assert.strictEqual(grads.dW1, null);
        assert.strictEqual(grads.dW2, null);
        assert.strictEqual(grads.dX, null);
    });
});