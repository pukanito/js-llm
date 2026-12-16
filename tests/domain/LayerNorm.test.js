import { test, describe } from 'node:test';
import assert from 'node:assert';
import { createLayerNormParams, layerNormForward } from '../../src/domain/model/LayerNorm.js';
import { computeLayerNormGradients } from '../../src/domain/model/Backpropagation.js';
import { createRng } from '../../src/domain/math/random.js';

/**
 * Helper: een SCALAIRE "loss" die alleen afhangt van de LayerNorm-output:
 *
 *   L(O) = sommen van O[i][j] * dOut[i][j]
 *
 * Lineair in O, dus de exacte foutstroom t.o.v. O is dOut — precies wat
 * computeLayerNormGradients verwacht. Zelfde techniek als Attention.test.js:
 * de analytische backward kan onafhankelijk gecontroleerd worden met centrale
 * differenties.
 */
function layerNormLoss(output, dOut) {
    let total = 0;
    for (let i = 0; i < output.length; i++) {
        for (let j = 0; j < output[i].length; j++) {
            total += output[i][j] * dOut[i][j];
        }
    }
    return total;
}

describe('LayerNorm (domain/model)', () => {

    // Klein, volledig deterministisch setje: dModel=3, seq=3.
    const dModel = 3;
    const seqLen = 3;
    const rng = createRng(77);

    const X = Array.from({ length: seqLen }, () =>
        Array.from({ length: dModel }, () => rng() * 2 - 1)
    );
    // Bewust NIET-standaard-init: γ ≠ 1 en β ≠ 0, zodat de test ook de
    // schaal/shift-deel van de formule checked.
    const params = { gamma: [0.8, 1.5, 1.0], beta: [0.2, -0.1, 0.3] };
    const dOut = Array.from({ length: seqLen }, () =>
        Array.from({ length: dModel }, () => rng() * 2 - 1)
    );

    test('createLayerNormParams: γ = 1 en β = 0 (deterministisch, geen rng)', () => {
        const p = createLayerNormParams(dModel);
        assert.deepStrictEqual(p.gamma, [1, 1, 1], 'γ initieel overal 1');
        assert.deepStrictEqual(p.beta, [0, 0, 0], 'β initieel overal 0');
    });

    test('createLayerNormParams gooit een RangeError bij ongeldige dModel', () => {
        assert.throws(() => createLayerNormParams(0), RangeError);
        assert.throws(() => createLayerNormParams(-4), RangeError);
        assert.throws(() => createLayerNormParams(2.5), RangeError);
    });

    test('layerNormForward: met γ=1/β=0 heeft elke rij gemiddelde ≈ 0 en variantie ≈ 1', () => {
        const identityParams = createLayerNormParams(dModel);
        const { output } = layerNormForward(X, identityParams);
        assert.ok(output, 'Forward pass moet slagen');

        for (let i = 0; i < seqLen; i++) {
            const mean = output[i].reduce((s, v) => s + v, 0) / dModel;
            const variance = output[i].reduce((s, v) => s + (v - mean) ** 2, 0) / dModel;
            assert.ok(Math.abs(mean) < 1e-6, `Rij ${i}: gemiddelde ≈ 0, kreeg ${mean}`);
            assert.ok(Math.abs(variance - 1) < 1e-3, `Rij ${i}: variantie ≈ 1, kreeg ${variance}`);
        }
    });

    test('layerNormForward: toepast γ · x̂ + β (schaal/shift werkt)', () => {
        const { output } = layerNormForward(X, params);
        assert.ok(output, 'Forward pass moet slagen');

        // Handmatig: normaliseer rij 0 met de standaardformule en check of
        // γ/β erbovenop precies de output geven.
        const row = X[0];
        const mean = row.reduce((s, v) => s + v, 0) / dModel;
        const variance = row.reduce((s, v) => s + (v - mean) ** 2, 0) / dModel;
        const rstd = 1 / Math.sqrt(variance + 1e-5);
        for (let j = 0; j < dModel; j++) {
            const verwacht = params.gamma[j] * (row[j] - mean) * rstd + params.beta[j];
            assert.ok(
                Math.abs(output[0][j] - verwacht) < 1e-12,
                `output[0][${j}]: ${output[0][j]} ≠ verwacht ${verwacht}`
            );
        }
    });

    test('RIJ-ONAFHANKELIJKHEID: een andere positie beïnvloedt deze niet', () => {
        const { output: origineel } = layerNormForward(X, params);
        // Rij 1 veranderen: de andere rijen moeten exact hetzelfde blijven.
        const gewijzigd = X.map(row => [...row]);
        gewijzigd[1] = gewijzigd[1].map(v => v + 5);
        const { output } = layerNormForward(gewijzigd, params);

        for (const i of [0, 2]) {
            for (let j = 0; j < dModel; j++) {
                assert.strictEqual(
                    output[i][j], origineel[i][j],
                    `Rij ${i} mag niet beïnvloed worden door wijziging in rij 1`
                );
            }
        }
    });

    test('constante rij (variantie 0): geen NaN dankzij ε', () => {
        const constant = [[2, 2, 2], [2, 2, 2]];
        const { output } = layerNormForward(constant, createLayerNormParams(3));
        assert.ok(output, 'Forward pass moet slagen');
        for (const row of output) {
            assert.ok(row.every(Number.isFinite), `Geen NaN/Inf bij constante rij: ${row}`);
        }
    });

    test('layerNormForward geeft output null bij lege X of verkeerde parameters', () => {
        assert.strictEqual(layerNormForward([], params).output, null, 'Lege X');
        assert.strictEqual(layerNormForward([[]], params).output, null, 'Rij met lengte 0');
        assert.strictEqual(
            layerNormForward(X, { gamma: [1, 1], beta: [0, 0] }).output, null,
            'γ/β te kort (niet dModel)'
        );
        assert.strictEqual(
            layerNormForward(X, { gamma: [1, NaN, 1], beta: [0, 0, 0] }).output, null,
            'Niet-finite γ'
        );
    });

    test('NUMERICAL GRADIENT CHECK: analytische gradients ≈ centrale differenties', () => {
        // Dezelfde techniek als Attention.test.js: als de analytische formule
        // fout is, komt de numerieke differentie nooit overeen.
        const epsilon = 1e-6;
        const tol = 1e-4;

        const { output } = layerNormForward(X, params);
        assert.ok(output, 'Forward pass moet slagen voor de gradient-check');

        const grads = computeLayerNormGradients({ X, params, dOutput: dOut });
        assert.ok(grads.dGamma && grads.dBeta && grads.dX,
            'computeLayerNormGradients moet slagen voor de gradient-check');

        // -- Check dGamma/dBeta: perturbeer elk parameter-element ± epsilon --
        for (const [name, analytical] of [['gamma', grads.dGamma], ['beta', grads.dBeta]]) {
            for (let j = 0; j < dModel; j++) {
                const original = params[name][j];

                params[name][j] = original + epsilon;
                const lossPlus = layerNormLoss(layerNormForward(X, params).output, dOut);

                params[name][j] = original - epsilon;
                const lossMinus = layerNormLoss(layerNormForward(X, params).output, dOut);

                params[name][j] = original; // herstellen

                const numerical = (lossPlus - lossMinus) / (2 * epsilon);
                assert.ok(
                    Math.abs(numerical - analytical[j]) < tol,
                    `d${name}[${j}]: analytisch ${analytical[j]}, numeriek ${numerical}`
                );
            }
        }

        // -- Check dX: perturbeer elke input-waarde X[i][j] --
        for (let i = 0; i < seqLen; i++) {
            for (let j = 0; j < dModel; j++) {
                const original = X[i][j];

                X[i][j] = original + epsilon;
                const lossPlus = layerNormLoss(layerNormForward(X, params).output, dOut);

                X[i][j] = original - epsilon;
                const lossMinus = layerNormLoss(layerNormForward(X, params).output, dOut);

                X[i][j] = original;

                const numerical = (lossPlus - lossMinus) / (2 * epsilon);
                assert.ok(
                    Math.abs(numerical - grads.dX[i][j]) < tol,
                    `dX[${i}][${j}]: analytisch ${grads.dX[i][j]}, numeriek ${numerical}`
                );
            }
        }
    });

    test('computeLayerNormGradients geeft nulls bij verkeerde vormen', () => {
        const grads = computeLayerNormGradients({
            X,
            params: { gamma: [1, 1], beta: [0, 0] }, // te kort
            dOutput: dOut
        });
        assert.strictEqual(grads.dGamma, null);
        assert.strictEqual(grads.dBeta, null);
        assert.strictEqual(grads.dX, null);
    });
});