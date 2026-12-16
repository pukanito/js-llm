/**
 * Matrix.js - WISKUNDIGE BOUWSTENEN VOOR LINEAIRE ALGEBRA.
 *
 * WAT DOET DIT BESTAND?
 * Dit bestand bevat de kleine, pure bouwstenen waarmee het model rekent:
 * matrixvermenigvuldiging (de kern van elk neuraal netwerk) en vectors
 * optellen. Softmax en cross-entropy staan elders, omdat dat ML-domein-
 * concepten zijn (zie `domain/math/Softmax.js` en `domain/model/Loss.js`).
 *
 * ALLE FUNCTIES ZIJ PUUR: dezelfde input geeft altijd dezelfde output, en ze
 * hebben geen neveneffecten. Dat maakt ze makkelijk te testen.
 *
 * THEORIE: zie docs/GLOSSARY.md onder "Logits" en "Matrixvermenigvuldiging".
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
 * Telt twee matrices element-wise op (A + B).
 *
 * WAAROM NODIG? De RESIDUAL-CONNECTIE in de attention-laag (Attention.js):
 * X_attn = X + O, waarbij O de attention-output is. De residual laat de
 * oorspronkelijke input-vector ook rechtstreeks doorstromen — dat maakt het
 * netwerk veel trainbaarder (zie GLOSSARY.md onder "Residual connection").
 *
 * @param {Array<Array<number>>} A - De eerste matrix [m x n].
 * @param {Array<Array<number>>} B - De tweede matrix [m x n].
 * @returns {Array<Array<number>> | null} De sommatrix, of null als de vormen
 *          niet matchen.
 */
export function addMatrices(A, B) {
    if (A.length !== B.length) {
        console.error("Fout: Matrices hebben verschillende rij-lengtes.");
        return null;
    }
    for (let i = 0; i < A.length; i++) {
        if (!Array.isArray(A[i]) || !Array.isArray(B[i]) || A[i].length !== B[i].length) {
            console.error(`Fout: rij ${i} van de matrices hebben verschillende lengtes.`);
            return null;
        }
    }
    return A.map((row, i) => row.map((value, j) => value + B[i][j]));
}

/**
 * Keert een matrix om (transponeert): rijen en kolommen wisselen.
 * Een matrix [m x n] wordt een matrix [n x m], waarbij
 * transpose(A)[j][i] === A[i][j].
 *
 * WAAROM NODIG VOOR BACKPROPAGATION? De gradiënt van de gewichten
 * dW = X^T @ dLogits vereist de getransponeerde inputmatrix. Zonder deze
 * functie zou backpropagation niet kunnen rekenen.
 *
 * @param {Array<Array<number>>} A - De matrix [m x n] om te transponeren.
 * @returns {Array<Array<number>> | null} De getransponeerde matrix [n x m],
 *          of null als de matrix leeg is.
 */
export function matrixTranspose(A) {
    if (!Array.isArray(A) || A.length === 0) {
        console.error("Fout: matrixTranspose kreeg een lege of ongeldige matrix.");
        return null;
    }
    const m = A.length;
    const n = A[0] ? A[0].length : 0;

    // Nieuwe matrix [n x m]; vul transpose[j][i] met A[i][j].
    const T = Array(n).fill(0).map(() => Array(m).fill(0));
    for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
            T[j][i] = A[i][j];
        }
    }
    return T;
}