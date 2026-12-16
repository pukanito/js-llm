/**
 * Adam.js - OPTIMIZER 2: ADAPTIEVE LEERTEMPERAMENT (Adam = Adaptive Moment Estimation).
 *
 * WAT LOST ADAM OP?
 * SGD (SGD.js) gebruikt ÉÉN vaste learning rate voor alle parameters. In de
 * praktijk willen sommige parameters snel en andere voorzichtig bewegen.
 * Adam houdt per parameter twee "momenten" bij:
 *
 *   m (eerste moment):  exponentieel voortschrijdend gemiddelde van de
 *                       gradiënt — "hoe is de richting de laatste tijd?"
 *   v (tweede moment):  exponentieel gemiddelde van de gradiënt- kwadraten —
 *                       "hoe stabiel is de gradiënt?"
 *
 * De update deelt de richting door wortel(v) + epsilon: grote, ruisige
 * gradiënten worden afgeplat, kleine en consistente worden relatief versterkt.
 * Het resultaat is een ADAPTIEVE effectieve stapgrootte per parameter —
 * daarom leert Adam vaak sneller en stabieler dan plat SGD.
 *
 * BIAS-CORRECTIE: m en v starten als nul, dus in de eerste stappen zijn ze
 * systematisch te klein. Deling door (1 - beta^t) (met t = stapnummer)
 * corrigeert dat automatisch.
 *
 * FORMULE (Kingma & Ba, 2015 — de standaard-publicatie):
 *
 *   m ← beta1·m + (1 - beta1)·g
 *   v ← beta2·v + (1 - beta2)·g²
 *   m̂ = m / (1 - beta1^t)          v̂ = v / (1 - beta2^t)
 *   θ ← θ - learningRate · m̂ / (√v̂ + epsilon)
 *
 * STANDAARD-WAARDEN (uit de paper, werken verrassend goed overal):
 *   beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8.
 *
 * STATE — het grote verschil met SGD:
 *   SGD is stateless (alleen matrix + gradient + lr nodig). Adam is NIET
 *   stateless: de momenten (m, v) moet je onthouden over batches en epochs
 *   heen. createAdam() geeft daarom een optimizer-object terug met interne
 *   state. Gebruik per SGD-stap:
 *
 *     adam.beginStep();                          // t ← t + 1 (één keer!)
 *     adam.updateVector('bias', b, db, lr);      // per parametergroep
 *     adam.updateMatrix('weights', W, dW, lr);
 *
 *   beginStep() bestaat omdat de bias-correctie t EÉN keer per stap mag
 *   ophogen — niet per parametergroep.
 *
 * NEVENEFFECT: dit is (net als SGD.js) een "state-mutator": de parameters
 * worden IN-PLACE aangepast. Alle andere domein-functies zijn puur.
 *
 * THEORIE: zie docs/LLM_Theory.md ("Backpropagation en de optimizer") en
 * docs/GLOSSARY.md onder "Adam-optimizer".
 */

/**
 * Maakt een Adam-optimizer aan met eigen state (momenten per parameter).
 *
 * @param {Object} [hyperparameters] - De Adam-hyperparameters.
 * @param {number} [hyperparameters.beta1=0.9] - Vervaltraag voor het eerste moment.
 * @param {number} [hyperparameters.beta2=0.999] - Vervaltraag voor het tweede moment.
 * @param {number} [hyperparameters.epsilon=1e-8] - Numerieke stabiliteit (nooit exact 0).
 * @returns {{ beginStep: () => void, getStep: () => number,
 *             updateVector: (slot: string, vector: number[], gradient: number[], learningRate: number) => boolean,
 *             updateMatrix: (slot: string, matrix: number[][], gradient: number[][], learningRate: number) => boolean }}
 *          Het optimizer-object (zie het bestand-header voor gebruik).
 * @throws {RangeError} Bij ongeldige hyperparameters (fail-fast: een fout
 *         moment/epsilon gives een oneindige of NaN-update).
 */
export function createAdam({ beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8 } = {}) {
    if (!Number.isFinite(beta1) || beta1 < 0 || beta1 >= 1) {
        throw new RangeError(`Adam: beta1 moet in [0, 1) liggen, kreeg ${beta1}.`);
    }
    if (!Number.isFinite(beta2) || beta2 < 0 || beta2 >= 1) {
        throw new RangeError(`Adam: beta2 moet in [0, 1) liggen, kreeg ${beta2}.`);
    }
    if (!Number.isFinite(epsilon) || epsilon <= 0) {
        throw new RangeError(`Adam: epsilon moet > 0 zijn, kreeg ${epsilon}.`);
    }

    let step = 0;                          // teller voor de bias-correctie (t)
    const moments = new Map();             // slot → { m, v } (nul-op-vlag)

    /** Haalt (of maakt, bij eerste gebruik) de momenten voor één parameter. */
    const getMoments = (slot, length) => {
        let entry = moments.get(slot);
        if (!entry) {
            entry = { m: new Array(length).fill(0), v: new Array(length).fill(0) };
            moments.set(slot, entry);
        }
        return entry;
    };

    /** Idem, maar voor matrices: momenten per rij (m[i][j], v[i][j]). */
    const getMoments2D = (slot, rows, cols) => {
        let entry = moments.get(slot);
        if (!entry) {
            const zeroRow = () => new Array(cols).fill(0);
            entry = {
                m: Array.from({ length: rows }, zeroRow),
                v: Array.from({ length: rows }, zeroRow)
            };
            moments.set(slot, entry);
        }
        return entry;
    };

    return {
        /** Verhoogt het stapnummer t — ÉÉN keer per SGD-stap aanroepen. */
        beginStep() {
            step += 1;
        },

        /** Het huidige stapnummer (handig voor tests/debug). */
        getStep() {
            return step;
        },

        /**
         * Adam-stap voor één parameter-vector (bias of één embedding).
         * ELK element wordt IN-PLACE aangepast; mismatch → false.
         */
        updateVector(slot, vector, gradient, learningRate) {
            if (step < 1) {
                console.error(`Fout: '${slot}': roep eerst beginStep() aan vóór de eerste update (bias-correctie t=0 zou delen door nul).`);
                return false;
            }
            if (!Array.isArray(vector) || !Array.isArray(gradient) || vector.length !== gradient.length) {
                console.error(`Fout: '${slot}': vector en gradient missen of hebben verschillende lengtes.`);
                return false;
            }

            const { m, v } = getMoments(slot, vector.length);
            const bias1 = 1 - Math.pow(beta1, step);
            const bias2 = 1 - Math.pow(beta2, step);

            for (let k = 0; k < vector.length; k++) {
                const g = gradient[k];
                m[k] = beta1 * m[k] + (1 - beta1) * g;
                v[k] = beta2 * v[k] + (1 - beta2) * g * g;
                const mHat = m[k] / bias1;
                const vHat = v[k] / bias2;
                vector[k] -= learningRate * mHat / (Math.sqrt(vHat) + epsilon);
            }
            return true;
        },

        /**
         * Adam-stap voor één parameter-matrix (W, Wq, Wk of Wv).
         * ELK element wordt IN-PLACE aangepast; vorm-mismatch → false.
         */
        updateMatrix(slot, matrix, gradient, learningRate) {
            if (step < 1) {
                console.error(`Fout: '${slot}': roep eerst beginStep() aan vóór de eerste update (bias-correctie t=0 zou delen door nul).`);
                return false;
            }
            if (!Array.isArray(matrix) || !Array.isArray(gradient) || matrix.length !== gradient.length) {
                console.error(`Fout: '${slot}': matrix en gradient missen of hebben verschillende rij-lengtes.`);
                return false;
            }

            const rows = matrix.length;
            const cols = rows > 0 ? matrix[0].length : 0;
            const { m, v } = getMoments2D(slot, rows, cols);
            const bias1 = 1 - Math.pow(beta1, step);
            const bias2 = 1 - Math.pow(beta2, step);

            for (let i = 0; i < rows; i++) {
                if (matrix[i].length !== cols || gradient[i].length !== cols) {
                    console.error(`Fout: '${slot}': rij ${i} van matrix/gradient matcht niet (${cols} kolommen verwacht).`);
                    return false;
                }
                for (let j = 0; j < cols; j++) {
                    const g = gradient[i][j];
                    m[i][j] = beta1 * m[i][j] + (1 - beta1) * g;
                    v[i][j] = beta2 * v[i][j] + (1 - beta2) * g * g;
                    const mHat = m[i][j] / bias1;
                    const vHat = v[i][j] / bias2;
                    matrix[i][j] -= learningRate * mHat / (Math.sqrt(vHat) + epsilon);
                }
            }
            return true;
        }
    };
}