import { test, describe } from 'node:test';
import assert from 'node:assert';
import { computeGradients } from '../../src/domain/model/Backpropagation.js';
import { softmax } from '../../src/domain/math/Softmax.js';
import { createRng } from '../../src/domain/math/random.js';

/**
 * Helper: de volledige forward loss (gemiddelde cross-entropy) voor een klein
 * model, ZONDER de domein-functies — puur inline, zodat de gradient-check
 * onafhankelijk is van de implementatie die hij controleert.
 *
 * logits[i][k] = bias[k] + som_j inputX[i][j] * weights[j][k]
 * L = gemiddelde over i van -log(softmax(logits[i])[targets[i]])
 */
function forwardLoss(inputX, weights, bias, targets) {
    const n = inputX.length;
    const vocab = weights[0].length;
    let total = 0;

    for (let i = 0; i < n; i++) {
        const logits = new Array(vocab);
        for (let k = 0; k < vocab; k++) {
            let sum = bias[k];
            for (let j = 0; j < inputX[i].length; j++) {
                sum += inputX[i][j] * weights[j][k];
            }
            logits[k] = sum;
        }
        const probs = softmax(logits);
        total -= Math.log(probs[targets[i]]);
    }
    return total / n;
}

/** Helper: softmax van (X @ W + b) per input-rij — "de forward pass, inline". */
function forwardProbabilities(inputX, weights, bias) {
    return inputX.map(row => {
        const logits = new Array(weights[0].length).fill(0);
        for (let k = 0; k < logits.length; k++) {
            let sum = bias[k];
            for (let j = 0; j < row.length; j++) sum += row[j] * weights[j][k];
            logits[k] = sum;
        }
        return softmax(logits);
    });
}

describe('Backpropagation (domain/model)', () => {

    // Klein, volledig deterministisch model: dModel=3, vocab=4, seq=2.
    const dModel = 3;
    const vocabSize = 4;
    const seqLen = 2;
    const rng = createRng(123);

    const inputX = Array.from({ length: seqLen }, () =>
        Array.from({ length: dModel }, () => rng() * 2 - 1)
    );
    const weights = Array.from({ length: dModel }, () =>
        Array.from({ length: vocabSize }, () => rng() * 2 - 1)
    );
    const bias = Array.from({ length: vocabSize }, () => rng() * 2 - 1);
    const targets = [1, 3];

    test('computeGradients returns gradients with correct shapes', () => {
        const probabilities = forwardProbabilities(inputX, weights, bias);
        const { dWeights, dBias, dXInput } = computeGradients({
            inputX,
            probabilities,
            targets,
            weights
        });

        assert.ok(Array.isArray(dWeights), 'dWeights moet een array zijn');
        assert.strictEqual(dWeights.length, dModel, 'dWeights: rij-lengte = dModel');
        assert.strictEqual(dWeights[0].length, vocabSize, 'dWeights: kolom-lengte = vocabSize');
        assert.strictEqual(dBias.length, vocabSize, 'dBias: lengte = vocabSize');
        assert.strictEqual(dXInput.length, seqLen, 'dXInput: rij-lengte = sequentie-lengte');
        assert.strictEqual(dXInput[0].length, dModel, 'dXInput: kolom-lengte = dModel');
        assert.ok(dWeights.every(row => row.every(Number.isFinite)), 'Alle dW-waarden finite');
        assert.ok(dBias.every(Number.isFinite), 'Alle db-waarden finite');
        assert.ok(dXInput.every(row => row.every(Number.isFinite)), 'Alle dX-waarden finite');
    });

    test('NUMERICAL GRADIENT CHECK: analytische gradients ≈ centrale differenties', () => {
        // De klassieke bugsprayker: als de analytische formule fout is, komt
        // de numerieke differentie (discrete benadering van de afgeleide)
        // nooit overeen. Centrale differentie: (L(θ+ε) - L(θ-ε)) / 2ε.
        const epsilon = 1e-6;
        const tol = 1e-5;
        const probabilities = forwardProbabilities(inputX, weights, bias);

        const { dWeights, dBias, dXInput } = computeGradients({
            inputX,
            probabilities,
            targets,
            weights
        });

        // -- Check dWeights: perturbeer elk gewicht W[j][k] +- epsilon --
        for (let j = 0; j < dModel; j++) {
            for (let k = 0; k < vocabSize; k++) {
                const original = weights[j][k];

                weights[j][k] = original + epsilon;
                const lossPlus = forwardLoss(inputX, weights, bias, targets);

                weights[j][k] = original - epsilon;
                const lossMinus = forwardLoss(inputX, weights, bias, targets);

                weights[j][k] = original; // herstellen

                const numerical = (lossPlus - lossMinus) / (2 * epsilon);
                assert.ok(
                    Math.abs(numerical - dWeights[j][k]) < tol,
                    `dW[${j}][${k}]: analytisch ${dWeights[j][k]}, numeriek ${numerical}`
                );
            }
        }

        // -- Check dBias: perturbeer elke bias b[k] --
        for (let k = 0; k < vocabSize; k++) {
            const original = bias[k];

            bias[k] = original + epsilon;
            const lossPlus = forwardLoss(inputX, weights, bias, targets);

            bias[k] = original - epsilon;
            const lossMinus = forwardLoss(inputX, weights, bias, targets);

            bias[k] = original;

            const numerical = (lossPlus - lossMinus) / (2 * epsilon);
            assert.ok(
                Math.abs(numerical - dBias[k]) < tol,
                `db[${k}]: analytisch ${dBias[k]}, numeriek ${numerical}`
            );
        }

        // -- Check dXInput: perturbeer elke input-waarde X[i][j] --
        for (let i = 0; i < seqLen; i++) {
            for (let j = 0; j < dModel; j++) {
                const original = inputX[i][j];

                inputX[i][j] = original + epsilon;
                const lossPlus = forwardLoss(inputX, weights, bias, targets);

                inputX[i][j] = original - epsilon;
                const lossMinus = forwardLoss(inputX, weights, bias, targets);

                inputX[i][j] = original;

                const numerical = (lossPlus - lossMinus) / (2 * epsilon);
                assert.ok(
                    Math.abs(numerical - dXInput[i][j]) < tol,
                    `dX[${i}][${j}]: analytisch ${dXInput[i][j]}, numeriek ${numerical}`
                );
            }
        }
    });

    test('een SGD-stap in de tegengestelde gradiënt-richting verlaagt de loss', () => {
        // Verwantschap met de training loop: als de gradients kloppen, moet
        // θ ← θ - lr·∇θ de loss (in één stap) laten dalen.
        const probabilities = forwardProbabilities(inputX, weights, bias);
        const before = forwardLoss(inputX, weights, bias, targets);
        const { dWeights, dBias } = computeGradients({
            inputX,
            probabilities,
            targets,
            weights
        });

        const lr = 0.1;
        for (let j = 0; j < dModel; j++) {
            for (let k = 0; k < vocabSize; k++) {
                weights[j][k] -= lr * dWeights[j][k];
            }
        }
        for (let k = 0; k < vocabSize; k++) {
            bias[k] -= lr * dBias[k];
        }
        const after = forwardLoss(inputX, weights, bias, targets);

        assert.ok(after < before, `Loss moet dalen: was ${before}, nu ${after}`);
    });

    test('computeGradients returned nulls bij lengte-mismatch tussen targets en inputX', () => {
        const mismatch = computeGradients({
            inputX: [[1, 2, 3]],
            probabilities: forwardProbabilities([[1, 2, 3]], [[1], [2], [3]], [0, 0, 0]),
            targets: [0, 1], // lengte 2 != inputX-lengte 1
            weights: [[1], [2], [3]]
        });
        assert.strictEqual(mismatch.dWeights, null);
        assert.strictEqual(mismatch.dBias, null);
        assert.strictEqual(mismatch.dXInput, null);
    });
});