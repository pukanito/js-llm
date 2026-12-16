import { test, describe } from 'node:test';
import assert from 'node:assert';
import { createBlockParams, blockForward } from '../../src/domain/model/TransformerBlock.js';
import { createRng } from '../../src/domain/math/random.js';

describe('TransformerBlock (domain/model)', () => {

    // Klein, volledig deterministisch setje: dModel=3, dHidden=4, seq=3.
    const dModel = 3;
    const dHidden = 4;
    const seqLen = 3;
    const rng = createRng(77);

    const X = Array.from({ length: seqLen }, () =>
        Array.from({ length: dModel }, () => rng() * 2 - 1)
    );

    test('createBlockParams: alle vier de sublagen met de juiste vormen', () => {
        const block = createBlockParams(dModel, dHidden, createRng(5));

        // LayerNorms: deterministische init (γ=1, β=0), lengte dModel.
        for (const name of ['layerNorm1', 'layerNorm2']) {
            assert.deepStrictEqual(block[name].gamma, new Array(dModel).fill(1), `${name}.gamma initieel 1`);
            assert.deepStrictEqual(block[name].beta, new Array(dModel).fill(0), `${name}.beta initieel 0`);
        }
        // Attention: drie vierkante matrices [dModel × dModel].
        for (const name of ['wq', 'wk', 'wv']) {
            const matrix = block.attention[name];
            assert.strictEqual(matrix.length, dModel, `attention.${name}: rij-lengte = dModel`);
            assert.ok(matrix.every(row => row.length === dModel), `attention.${name}: kolom-lengte = dModel`);
        }
        // Feed-forward: W₁ [dModel × dHidden], W₂ [dHidden × dModel].
        assert.strictEqual(block.feedForward.w1.length, dModel, 'feedForward.w1: rij-lengte = dModel');
        assert.ok(block.feedForward.w1.every(row => row.length === dHidden), 'feedForward.w1: kolom-lengte = dHidden');
        assert.strictEqual(block.feedForward.w2.length, dHidden, 'feedForward.w2: rij-lengte = dHidden');
        assert.ok(block.feedForward.w2.every(row => row.length === dModel), 'feedForward.w2: kolom-lengte = dModel');
    });

    test('createBlockParams: zelfde seed → zelfde blok (reproduceerbaar)', () => {
        const a = createBlockParams(dModel, dHidden, createRng(9));
        const b = createBlockParams(dModel, dHidden, createRng(9));
        assert.deepStrictEqual(a, b, 'Gedeelde seed moet identieke initiële blokken geven');
    });

    test('createBlockParams gooit een RangeError bij ongeldige maten', () => {
        assert.throws(() => createBlockParams(0, dHidden), RangeError);
        assert.throws(() => createBlockParams(dModel, 0), RangeError);
        assert.throws(() => createBlockParams(dModel, 2.5), RangeError);
    });

    test('IDENTITEIT: blok met nullen overal is een doorlaat (residuals doen hun werk)', () => {
        // Alle gewichten nul → attention-output O = 0 (v = 0) en FFN-output
        // f = 0 (W₁ = W₂ = 0). Met beide residuals blijft h₂ = X + 0 + 0 = X:
        // een vers blok "doet nog niets", precies de bedoeling van residuals.
        const nulBlock = {
            layerNorm1: { gamma: new Array(dModel).fill(1), beta: new Array(dModel).fill(0) },
            layerNorm2: { gamma: new Array(dModel).fill(1), beta: new Array(dModel).fill(0) },
            attention: {
                wq: Array.from({ length: dModel }, () => new Array(dModel).fill(0)),
                wk: Array.from({ length: dModel }, () => new Array(dModel).fill(0)),
                wv: Array.from({ length: dModel }, () => new Array(dModel).fill(0))
            },
            feedForward: {
                w1: Array.from({ length: dModel }, () => new Array(dHidden).fill(0)),
                w2: Array.from({ length: dHidden }, () => new Array(dModel).fill(0))
            }
        };

        const result = blockForward(X, nulBlock);
        assert.ok(result.output, 'Forward pass moet slagen');
        for (let i = 0; i < seqLen; i++) {
            for (let j = 0; j < dModel; j++) {
                assert.ok(
                    Math.abs(result.output[i][j] - X[i][j]) < 1e-12,
                    `output[${i}][${j}] = ${result.output[i][j]} ≠ input ${X[i][j]} (identiteitsblok)`
                );
                assert.ok(
                    Math.abs(result.h1[i][j] - X[i][j]) < 1e-12,
                    `h1[${i}][${j}] = ${result.h1[i][j]} ≠ input ${X[i][j]} (identiteitsblok)`
                );
            }
        }
    });

    test('blockForward: tussenresultaten met de juiste vormen (educatieve blik)', () => {
        const block = createBlockParams(dModel, dHidden, createRng(123));
        const result = blockForward(X, block);

        assert.ok(result.output, 'output is teruggegeven');
        assert.ok(result.ln1Out, 'ln1Out is teruggegeven (LN₁-uit = input van attention)');
        assert.ok(result.attention, 'attention is teruggegeven (causaliteits-controle)');
        assert.ok(result.h1, 'h1 is teruggegeven (X + O)');
        assert.ok(result.ln2Out, 'ln2Out is teruggegeven (LN₂-uit = input van FFN)');
        assert.ok(result.h2, 'h2 is teruggegeven (h₁ + f)');

        // De output (h2) is [n × dModel] — klaar voor de head.
        assert.strictEqual(result.output.length, seqLen, 'output: rij-lengte = sequentie-lengte');
        assert.strictEqual(result.output[0].length, dModel, 'output: kolom-lengte = dModel');
        assert.ok(result.output.every(row => row.every(Number.isFinite)), 'Alle output-waarden finite');

        // tUSSENSTappen: ln1Out/ln2Out/h1/h2 zijn [n × dModel], attention [n × n].
        for (const name of ['ln1Out', 'ln2Out', 'h1', 'h2']) {
            assert.strictEqual(result[name].length, seqLen, `${name}: rij-lengte = sequentie-lengte`);
            assert.strictEqual(result[name][0].length, dModel, `${name}: kolom-lengte = dModel`);
        }
        assert.strictEqual(result.attention.length, seqLen, 'attention: rij-lengte = sequentie-lengte');
        assert.ok(result.attention.every(row => row.length === seqLen), 'attention: kolom-lengte = sequentie-lengte');
    });

    test('blockForward respecteert het causaliteitsmasker (via de attention-matrix)', () => {
        const block = createBlockParams(dModel, dHidden, createRng(55));
        const { attention } = blockForward(X, block);

        for (let i = 0; i < seqLen; i++) {
            for (let j = i + 1; j < seqLen; j++) {
                assert.strictEqual(attention[i][j], 0,
                    `attention[${i}][${j}] moet 0 zijn (de toekomst blijft onzichtbaar)`);
            }
        }
    });

    test('blockForward is deterministisch (dezelfde input → dezelfde output)', () => {
        const block = createBlockParams(dModel, dHidden, createRng(7));
        const run1 = blockForward(X, block);
        const run2 = blockForward(X, block);
        assert.deepStrictEqual(run1.output, run2.output, 'Tweede run moet exact hetzelfde opleveren');
    });

    test('blockForward geeft alle velden null bij lege input of een stukken blok', () => {
        const fail = blockForward([], createBlockParams(dModel, dHidden, createRng(5)));
        for (const value of Object.values(fail)) {
            assert.strictEqual(value, null, 'Lege X: elk veld null');
        }

        const fail2 = blockForward(X, null);
        for (const value of Object.values(fail2)) {
            assert.strictEqual(value, null, 'null blok: elk veld null');
        }

        // Een blok met een te korte W₂: de FFN-stap faalt → alles null.
        const stukBlok = createBlockParams(dModel, dHidden, createRng(5));
        stukBlok.feedForward.w2 = stukBlok.feedForward.w2.map(row => row.slice(0, 2));
        const fail3 = blockForward(X, stukBlok);
        for (const value of Object.values(fail3)) {
            assert.strictEqual(value, null, 'Verkeerde W₂-vorm: elk veld null');
        }
    });
});