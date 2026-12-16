import { test, describe } from 'node:test';
import assert from 'node:assert';
import { createRng } from '../../src/domain/math/random.js';

describe('random (domain/math)', () => {

    test('dezelfde seed geeft dezelfde rij getallen', () => {
        const rng1 = createRng(42);
        const rng2 = createRng(42);

        for (let i = 0; i < 100; i++) {
            assert.strictEqual(rng1(), rng2(), `Rij ${i} moet identical zijn`);
        }
    });

    test('verschillende seeds geven verschillende rijen', () => {
        const rng1 = createRng(1);
        const rng2 = createRng(2);

        let allEqual = true;
        for (let i = 0; i < 10; i++) {
            if (rng1() !== rng2()) allEqual = false;
        }
        assert.ok(!allEqual, 'Andere seeds moeten (bijna) altijd andere getallen geven');
    });

    test('alle waarden liggen in [0, 1)', () => {
        const rng = createRng(123);
        for (let i = 0; i < 1000; i++) {
            const value = rng();
            assert.ok(value >= 0 && value < 1, `Waarden ${value} buiten [0, 1)`);
        }
    });
});