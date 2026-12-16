/**
 * PositionalEncoder.js - STAP 3 VAN DE LLM-PIPELINE: Posities herkenbaar maken.
 *
 * WAT DOET DIT BESTAND?
 * Het model ziet input als een *set* vectoren, niet als een *volgorde*. Om te
 * weten welk woord op welke positie staat, krijg elke positie een extra
 * "positie-vector" (positionele encoding, PE) mee. In dit project: sinus- en
 * cosinusgolven met verschillende frequenties — elke positie krijgt zo een
 * unieke "handtekening" van golven.
 *
 * WAAROM SINUSGOLVEN? Ze zijn goedkoop te berekenen,uniek per positie, en
 * laten het model relatieve posities zien (afstand tussen posities is altijd
 * weer te geven als een rotatie). Zie GLOSSARY.md onder "Positionele encoding".
 *
 * Formule uit "Attention Is All You Need" (Vaswani et al., 2017):
 *
 *   PE(pos, 2k)   = sin(pos / 10000^(2k / d_model))
 *   PE(pos, 2k+1) = cos(pos / 10000^(2k / d_model))
 *
 * waarbij `pos` de posititie in de sequentie is en `k = floor(i / 2)` de
 * frequentiepaar-index is (elk paar dimensies deelt dezelfde golfsnelheid).
 */

const BASE = 10000;

/**
 * Precompute de frequentie-termen per dimensie: rate[i] = 1 / BASE^(2*floor(i/2)/dModel).
 * Eenmalige berekening i.p.v. per (pos, i)-paar, wat de code significant vereenvoudigt
 * en Math.pow-aanroepen reduceert van O(maxLen * dModel) naar O(dModel / 2).
 */
function computeRates(dModel) {
    const rates = new Array(dModel);
    for (let i = 0; i < dModel; i += 2) {
        // Beide dimensies van het paar (2k en 2k+1) delen dezelfde exponent.
        const rate = 1 / Math.pow(BASE, i / dModel); // i/2 * 2 = i
        rates[i] = rate;
        rates[i + 1] = rate;
    }
    return rates;
}

/**
 * Genereert de sinusoidale positionele encoding-matrix van shape [maxSequenceLength, dModel].
 *
 * @param {number} maxSequenceLength - Maximum aantal posities in de sequentie.
 * @param {number} dModel - Dimensie van de embedding (moet even zijn).
 * @returns {number[][]} PE-matrix; pe[pos][i] = sin/cos(pos * rate[i]).
 */
export function createPositionalEncoding(maxSequenceLength, dModel) {
    if (!Number.isInteger(maxSequenceLength) || maxSequenceLength <= 0) {
        throw new RangeError(`maxSequenceLength moet een positief geheel getal zijn, kreeg: ${maxSequenceLength}`);
    }
    if (!Number.isInteger(dModel) || dModel <= 0 || dModel % 2 !== 0) {
        throw new RangeError(`dModel moet een positief even geheel getal zijn, kreeg: ${dModel}`);
    }

    const rates = computeRates(dModel);
    const pe = new Array(maxSequenceLength);

    for (let pos = 0; pos < maxSequenceLength; pos++) {
        pe[pos] = new Array(dModel);
        for (let i = 0; i < dModel; i += 2) {
            const phase = pos * rates[i]; // positie * frequentie-terim
            pe[pos][i] = Math.sin(phase);     // even dimensie  -> sin
            pe[pos][i + 1] = Math.cos(phase); // oneven dimensie -> cos
        }
    }
    return pe;
}

/**
 * Snelle sanity-check: op positie 0 moet PE [0, 1, 0, 1, ...] opleveren
 * (sin(0) = 0 en cos(0) = 1). Voorbeeld van gebruik:
 *
 *   import { testPositionalEncoding } from "./PositionalEncoder.js";
 *   testPositionalEncoding(100, 64);
 */
export function testPositionalEncoding(maxSequenceLength = 100, dModel = 64) {
    const pe = createPositionalEncoding(maxSequenceLength, dModel);
    for (let i = 0; i < dModel; i += 2) {
        const sinOk = Math.abs(pe[0][i] - 0) < 1e-10;
        const cosOk = Math.abs(pe[0][i + 1] - 1) < 1e-10;
        if (!sinOk || !cosOk) {
            console.error(`PE-test MISLUKT op positie 0, dimensie ${i}: sin=${pe[0][i]}, cos=${pe[0][i + 1]}`);
            return false;
        }
    }
    console.log(`PE-test OK: matrix ${maxSequenceLength} x ${dModel}, PE(0) correct.`);
    return true;
}
