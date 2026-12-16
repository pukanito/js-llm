/**
 * MathUtils.js - HULPMIDDEL-BOEKJE VOOR ALLES WISKUNDIGES.
 *
 * Dit bestand bevat de kleine bouwstenen waarmee het model rekent:
 * matrixvermenigvuldiging (de kern van elk neuraal netwerk), vectors optellen,
 * softmax (scores → waarschijnlijkheden) en cross-entropy (de "fout-score").
 *
 * ALLE FUNCTIES ZIJ PUUR: dezelfde input geeft altijd dezelfde output, en ze
 * hebben geen neveneffecten. Dat maakt ze makkelijk te testen.
 *
 * THEORIE: zie GLOSSARY.md onder "Softmax", "Logits" en "Cross-Entropy".
 */

/**
 * Voert matrixvermenigvuldiging uit (A @ B).
 * @param {Array<Array<number>>} A - De eerste matrix [m x k].
 * @param {Array<Array<number>>} B - De tweede matrix [k x n].
 * @returns {Array<Array<number>> | null} Het resultaatmatrix [m x n].
 */
export function matrixMultiply(A, B) {
    const m = A.length;
    const k_A = A[0] ? A[0].length : 0;
    const k_B = B.length;
    const n = B[0] ? B[0].length : 0;

    if (k_A !== k_B) {
        console.error("Fout: De inner product dimensies matchen niet.");
        return null;
    }

    // Initialiseer resultaatmatrix [m x n] met nullen
    const C = Array(m).fill(0).map(() => Array(n).fill(0));

    for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
            let sum = 0;
            for (let l = 0; l < k_A; l++) {
                sum += A[i][l] * B[l][j];
            }
            C[i][j] = sum;
        }
    }
    return C;
}

/**
 * Voegt twee vectoren element-wise op.
 * @param {Array<number>} v1 - De eerste vector.
 * @param {Array<number>} v2 - De tweede vector.
 * @returns {Array<number> | null} De somvector, of null als dimensies verschillen.
 */
export function addVectors(v1, v2) {
    if (v1.length !== v2.length) {
        console.error("Fout: Vectoren hebben verschillende lengtes.");
        return null;
    }
    return v1.map((val, index) => val + v2[index]);
}

/**
 * Softmax activatiefunctie voor een vector (logits).
 * @param {Array<number>} logits - De invoervector.
 * @returns {Array<number>} De waarschijnlijkheidsverdeling.
 */
export function softmax(logits) {
    // Stabilisatie: trek de max af om overflow te voorkomen
    const maxLogit = Math.max(...logits);
    const expValues = logits.map(logit => Math.exp(logit - maxLogit));
    const sumExp = expValues.reduce((a, b) => a + b, 0);

    return expValues.map(exp => exp / sumExp);
}

/**
 * Bereken de Cross-Entropy Loss.
 * @param {Array<Array<number>>} probabilities - Waarschijnlijkheid matrix (Softmax output): [SeqLen x VocabSize].
 * @param {Array<number>} trueTokenIndices - De werkelijke token ID's voor elke positie: [SeqLen].
 * @returns {number} De gemiddelde verlieswaarde over de sequentie.
 */
export function crossEntropyLoss(probabilities, trueTokenIndices) {
    if (probabilities.length !== trueTokenIndices.length) {
        console.error("Fout: Dimensies van waarschijnlijkheden en ware indices matchen niet.");
        return NaN;
    }

    let totalLoss = 0;
    const sequenceLength = probabilities.length;

    for (let i = 0; i < sequenceLength; i++) {
        const idx = trueTokenIndices[i];
        // Bescherming tegen onbekende tokens (indexOf levert -1) en log(0):
        if (!Number.isInteger(idx) || idx < 0 || idx >= probabilities[i].length) {
            console.warn(`Waarschuwing: ware index ${idx} op positie ${i} is buiten het bereik — overgeslagen als fout.`);
            totalLoss -= Math.log(1e-12);
            continue;
        }

        const p_i = probabilities[i][idx]; // Waarschijnlijkheid van de ware klasse
        if (p_i > 0) {
            totalLoss -= Math.log(p_i); // Negatieve log-waarschijnlijkheid
        } else {
            // Handelen tegen log(0) door een zeer kleine epsilon te gebruiken
            totalLoss -= Math.log(1e-12);
        }
    }

    return totalLoss / sequenceLength; // Gemiddelde over de sequentie
}