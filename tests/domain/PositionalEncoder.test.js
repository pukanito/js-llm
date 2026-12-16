import { test, describe } from 'node:test';
import assert from 'node:assert';
import { createPositionalEncoding, testPositionalEncoding } from '../../src/domain/model/PositionalEncoder.js';

describe('PositionalEncoder (domain/model)', () => {

    test('PE at position 0 should be [0, 1, 0, 1, ...]', () => {
        const dModel = 8;
        const pe = createPositionalEncoding(5, dModel);

        // Check first position (index 0)
        for (let i = 0; i < dModel; i += 2) {
            assert.ok(Math.abs(pe[0][i]) < 1e-10, `sin(0) at dim ${i} should be 0, got ${pe[0][i]}`);
            assert.ok(Math.abs(pe[0][i + 1] - 1) < 1e-10, `cos(0) at dim ${i+1} should be 1, got ${pe[0][i + 1]}`);
        }
    });

    test('createPositionalEncoding throws on odd dModel', () => {
        assert.throws(() => createPositionalEncoding(10, 7), RangeError);
    });

    test('createPositionalEncoding throws on non-positive lengths', () => {
        assert.throws(() => createPositionalEncoding(0, 8), RangeError);
        assert.throws(() => createPositionalEncoding(-5, 8), RangeError);
        assert.throws(() => createPositionalEncoding(10, 0), RangeError);
    });

    test('sanity check testPositionalEncoding passes', () => {
        const result = testPositionalEncoding(20, 16);
        assert.strictEqual(result, true);
    });
});