import { test, describe } from 'node:test';
import assert from 'node:assert';
import { createAttentionWeights, attentionForward } from '../../src/domain/model/Attention.js';
import { computeAttentionGradients } from '../../src/domain/model/Backpropagation.js';
import { createRng } from '../../src/domain/math/random.js';

/**
 * Helper: een SCALAIRE "loss" die alleen afhangt van de attention-output O:
 *
 *   L(O) = sommen(i,j) van O[i][j] * dOut[i][j]
 *
 * Dit is een lineaire functie in O, dus de exacte foutstroom t.o.v. O is
 * dOut — precies wat computeAttentionGradients verwacht. Met deze hulp kan
 * de analytische backward (uit Backpropagation.js) onafhankelijk gecontroleerd
 * worden met centrale differenties, zonder de volledige trainings-lus.
 */
function attentionLoss(output, dOut) {
    let total = 0;
    for (let i = 0; i < output.length; i++) {
        for (let j = 0; j < output[i].length; j++) {
            total += output[i][j] * dOut[i][j];
        }
    }
    return total;
}

describe('Attention (domain/model)', () => {

    // Klein, volledig deterministisch setje: dModel=3, seq=3.
    const dModel = 3;
    const seqLen = 3;
    const rng = createRng(77);

    const X = Array.from({ length: seqLen }, () =>
        Array.from({ length: dModel }, () => rng() * 2 - 1)
    );
    const weights = createAttentionWeights(dModel, createRng(123));
    const dOut = Array.from({ length: seqLen }, () =>
        Array.from({ length: dModel }, () => rng() * 2 - 1)
    );

    test('createAttentionWeights: juiste vormen en kleine,finite waarden', () => {
        const w = createAttentionWeights(dModel, createRng(5));
        for (const name of ['wq', 'wk', 'wv']) {
            assert.strictEqual(w[name].length, dModel, `${name}: rij-lengte = dModel`);
            assert.ok(w[name].every(row => row.length === dModel), `${name}: kolom-lengte = dModel`);
            assert.ok(
                w[name].every(row => row.every(v => Number.isFinite(v) && Math.abs(v) <= 0.1)),
                `${name}: waarden binnen de init-stijl [-0.1, 0.1]`
            );
        }
    });

    test('createAttentionWeights: zelfde seed → zelfde gewichten (reproduceerbaar)', () => {
        const a = createAttentionWeights(dModel, createRng(9));
        const b = createAttentionWeights(dModel, createRng(9));
        assert.deepStrictEqual(a, b, 'Gedeelde seed moet identieke initiële gewichten geven');
    });

    test('createAttentionWeights gooit een RangeError bij ongeldige dModel', () => {
        assert.throws(() => createAttentionWeights(0), RangeError);
        assert.throws(() => createAttentionWeights(-4), RangeError);
        assert.throws(() => createAttentionWeights(2.5), RangeError);
    });

    test('attentionForward: juiste vormen van output en attention-matrix', () => {
        const { output, attention } = attentionForward(X, weights);

        assert.ok(Array.isArray(output), 'output is een matrix');
        assert.strictEqual(output.length, seqLen, 'output: rij-lengte = sequentie-lengte');
        assert.strictEqual(output[0].length, dModel, 'output: kolom-lengte = dModel');
        assert.ok(output.every(row => row.every(Number.isFinite)), 'Alle output-waarden finite');

        assert.strictEqual(attention.length, seqLen, 'attention: rij-lengte = sequentie-lengte');
        assert.ok(attention.every(row => row.length === seqLen), 'attention: kolom-lengte = sequentie-lengte');
        assert.ok(attention.every(row => row.every(Number.isFinite)), 'Alle attention-waarden finite');
    });

    test('CAUSAAL MASKER: positie i kijkt niet naar de toekomst (j > i)', () => {
        const { attention } = attentionForward(X, weights);

        for (let i = 0; i < seqLen; i++) {
            for (let j = i + 1; j < seqLen; j++) {
                // Softmax(-Infinity) is exact 0 — geen future-information.
                assert.strictEqual(attention[i][j], 0,
                    `attention[${i}][${j}] moet 0 zijn (toekomst onzichtbaar)`);
            }
        }
    });

    test('attention-matrix: elke rij somt op tot 1 (kansverdeling)', () => {
        const { attention } = attentionForward(X, weights);

        for (let i = 0; i < seqLen; i++) {
            const sum = attention[i].reduce((acc, v) => acc + v, 0);
            assert.ok(Math.abs(sum - 1) < 1e-12,
                `Rij ${i} somt op tot ${sum}, verwacht 1.0`);
            // En de diagonaal (zichzelf) is altijd zichtbaar: kans > 0.
            assert.ok(attention[i][i] > 0, `Rij ${i}: eigen positie moet zichtbaar zijn`);
        }
    });

    test('attentionForward geeft {output: null, attention: null} bij verkeerde gewichtsvorm', () => {
        const fout = { wq: weights.wq, wk: weights.wk, wv: [weights.wv[0]] }; // te kort
        const { output, attention } = attentionForward(X, fout);
        assert.strictEqual(output, null);
        assert.strictEqual(attention, null);
    });

    test('NUMERICAL GRADIENT CHECK: analytische gradients ≈ centrale differenties', () => {
        // Dezelfde techniek als Backpropagation.test.js: als de analytische
        // formule fout is, komt de numerieke differentie nooit overeen.
        const epsilon = 1e-6;
        const tol = 1e-5;

        const { output, attention } = attentionForward(X, weights);
        assert.ok(output, 'Forward pass moet slagen voor de gradient-check');

        const grads = computeAttentionGradients({
            X,
            attention,
            dOutput: dOut,
            weights
        });
        assert.ok(grads.dWq && grads.dWk && grads.dWv && grads.dX,
            'computeAttentionGradients moet slagen voor de gradient-check');

        // -- Check dWq/dWk/dWv: perturbeer elk gewicht-element +- epsilon --
        for (const [name, analytical] of [['wq', grads.dWq], ['wk', grads.dWk], ['wv', grads.dWv]]) {
            for (let j = 0; j < dModel; j++) {
                for (let k = 0; k < dModel; k++) {
                    const original = weights[name][j][k];

                    weights[name][j][k] = original + epsilon;
                    const lossPlus = attentionLoss(attentionForward(X, weights).output, dOut);

                    weights[name][j][k] = original - epsilon;
                    const lossMinus = attentionLoss(attentionForward(X, weights).output, dOut);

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
                const lossPlus = attentionLoss(attentionForward(X, weights).output, dOut);

                X[i][j] = original - epsilon;
                const lossMinus = attentionLoss(attentionForward(X, weights).output, dOut);

                X[i][j] = original;

                const numerical = (lossPlus - lossMinus) / (2 * epsilon);
                assert.ok(
                    Math.abs(numerical - grads.dX[i][j]) < tol,
                    `dX[${i}][${j}]: analytisch ${grads.dX[i][j]}, numeriek ${numerical}`
                );
            }
        }
    });

    test('computeAttentionGradients geeft nulls bij een attention-matrix met de verkeerde vorm', () => {
        const grads = computeAttentionGradients({
            X,
            attention: [[0.5, 0.5], [0.5, 0.5]], // 2×2 i.p.v. 3×3
            dOutput: dOut,
            weights
        });
        assert.strictEqual(grads.dWq, null);
        assert.strictEqual(grads.dWk, null);
        assert.strictEqual(grads.dWv, null);
        assert.strictEqual(grads.dX, null);
    });
});
