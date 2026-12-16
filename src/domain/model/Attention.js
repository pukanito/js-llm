/**
 * Attention.js - DE LAAG WAARBUR TOKENS NAAR ELKAAR KIJKEN.
 *
 * WAT DOET DIT BESTAND?
 * Voorheen zag elk positie-vector X[i] alleen zijn eigen embedding + positie.
 * "bal" wist niet dat "ligt" vlakbij stond. Self-attention lost dat op: elke
 * positie mag NIET ALLEEN naar zichzelf kijken, maar ook naar alle posities
 * DAAR VOOR (causaal masker — zie hieronder). Zo bouwt elk positie-vector
 * een context-afhankelijke betekenis op: "ik ben de bal, en ik lig OP het
 * gras, in een wereld waar ...".
 *
 * DE DRIE ROLLEN: QUERY, KEY, VALUE
 * Elke positie produceert drie vectoren via eigen matrixvermenigvuldiging:
 *   Q = X · Wq   ("query":   wat zoek ik? — de vraag van positie i)
 *   K = X · Wk   ("key":     waar ben ik? — het label van positie j)
 *   V = X · Wv   ("value":   wat draag ik bij? — de inhoud van positie j)
 * De attention-score tussen positie i en j is Q_i · K_j (inproduct: hoe goed
 * past de vraag van i bij het label van j?). Die scores worden per rij door
 * softmax genegeerd (optellen tot 1.0 = een kansverdeling), en de output is
 * de gewogen som van de VALUE-vectoren: wat positie i "leest", is een mengsel
 * van de inhoud van de posities waar het naar kijkt.
 *
 * WAAROM 1/√dModel? Inproducten van dModel-dimensionale vectoren worden
 * groter naarmate dModel groeit. Zonder deling door √dModel worden de
 * softmax-scores extreem "scherp" (verdeling crasht bijna volledig op één
 * positie) en leert het model slecht. Delen door √dModel is de standaard-
 * correctie ("Scaled Dot-Product Attention", Vaswani et al. 2017).
 *
 * HET CAUSALE MASKER (VERPLICHT VOOR NEXT-TOKEN PREDICTIE)
 * Bij next-token prediction voorspelt positie i het token op positie i+1.
 * Zonder masker zou positie i ALLEEN DAARVOOR liggende posities kunnen zien
 * — inclusief het token dat het zelf moet voorspellen. Het model zou dan
 * kunnen KOPIÏËREN (loss → ~0) i.p.v. te LEREN. Daarom geldt: positie i mag
 * alleen posities j ≤ i "zien"; de scores voor j > i worden op -Infinity
 * gezet (softmax maakt die tot kans 0).
 *
 * RESIDUAL CONNECTIE
 * De attention-output O wordt in de APPLICATIELAAG bij de input opgeteld:
 * X_attn = X + O (zie Matrix.js → addMatrices). Die residual zorgt dat de
 * oorspronkelijke info (eigen embedding + positie) nooit verloren gaat, en
 * maakt backpropagation veel stabieler.
 *
 * PUUR DOMEIN: dezelfde input → dezelfde output, geen neveneffecten. De
 * foutstroom terug door deze laag staat in Backpropagation.js →
 * computeAttentionGradients.
 *
 * THEORIE: zie docs/LLM_Theory.md ("Self-attention") en docs/GLOSSARY.md
 * onder "Self-attention", "Query/Key/Value" en "Causaal masker".
 */

import { matrixMultiply, matrixTranspose } from '../math/Matrix.js';
import { softmax } from '../math/Softmax.js';

/**
 * MAKT DE DRIE ATTENTIE-MATRICES (Wq, Wk, Wv) met kleine willekeurige
 * waarden — exact dezelfde init-stijl als LLMModel (rng() * 0.2 - 0.1).
 *
 * RNG-ORDE IS DOCUMENTATIE: wq → wk → wv. Reproduceerbaarheid hangt eraan
 * (TrainingLoop.js roept deze functie als LAATSTE aan, na embeddings en W/b).
 *
 * @param {number} dModel - Dimensie van de positie-vectoren (Q/K/V zijn
 *        allemaal [dModel × dModel]).
 * @param {function(): number} [rng=Math.random] - Generator voor de init;
 *        geef `createRng(seed)` voor reproduceerbare runs.
 * @returns {{wq: number[][], wk: number[][], wv: number[][]}} De drie
 *          gewichten, elk [dModel × dModel].
 * @throws {RangeError} Als dModel geen positief geheel getal is.
 */
export function createAttentionWeights(dModel, rng = Math.random) {
    if (!Number.isInteger(dModel) || dModel <= 0) {
        throw new RangeError(`dModel moet een positief geheel getal zijn, kreeg: ${dModel}`);
    }
    const makeMatrix = () => Array.from({ length: dModel }, () =>
        Array.from({ length: dModel }, () => (rng() * 0.2) - 0.1)
    );
    return { wq: makeMatrix(), wk: makeMatrix(), wv: makeMatrix() };
}

/**
 * FORWARD PASS VAN DE ATTENTIE-LAAG.
 *
 * STAPPEN (zie het header-commentaar bovenaan dit bestand):
 *   1. Q = X · Wq,  K = X · Wk,  V = X · Wv        [n × d] elk
 *   2. scores = (Q · Kᵀ) / √d                       [n × n]
 *   3. causaal masker: scores[i][j] = -Infinity voor j > i
 *   4. attention = softmax per rij                  [n × n]
 *   5. output O = attention · V                     [n × d]
 *
 * De RESIDUAL (X + O) wordt bewust HIER BUITEN toegevoegd (in de
 * applicatielaag): zo blijft "de attention" zelf zuiver en is de residual
 * als aparte stap zichtbaar in de pipeline.
 *
 * @param {number[][]} X - De input-matrix [sequentie-lengte × dModel].
 * @param {{wq: number[][], wk: number[][], wv: number[][]}} weights - De
 *        attention-gewichten, elk [dModel × dModel].
 * @returns {{output: number[][]|null, attention: number[][]|null}}
 *          O [n × d] en de attention-matrix [n × n] (handig voor debug en
 *          educatie: "waar kijkt positie i naar?"). Bij fout: beide null.
 */
export function attentionForward(X, weights) {
    // -- Validatie: X is [n × d]; elk gewicht is [d × d] --
    if (!Array.isArray(X) || X.length === 0 || !Array.isArray(X[0]) || X[0].length === 0) {
        console.error("Fout: X is leeg of geen matrix.");
        return { output: null, attention: null };
    }
    const dModel = X[0].length;
    for (const name of ['wq', 'wk', 'wv']) {
        const matrix = weights ? weights[name] : null;
        if (!Array.isArray(matrix) || matrix.length !== dModel ||
            !matrix.every(row => Array.isArray(row) && row.length === dModel)) {
            console.error(`Fout: attention-gewicht '${name}' moet een matrix [${dModel} × ${dModel}] zijn.`);
            return { output: null, attention: null };
        }
    }

    const n = X.length;

    // 1. Query, Key en Value-projecties.
    const Q = matrixMultiply(X, weights.wq);
    const K = matrixMultiply(X, weights.wk);
    const V = matrixMultiply(X, weights.wv);
    if (!Q || !K || !V) return { output: null, attention: null };

    // 2. Ruwe scores: inproduct Q_i · K_j, geschaald met 1/√dModel.
    const rawScores = matrixMultiply(Q, matrixTranspose(K));
    if (!rawScores) return { output: null, attention: null };
    const scale = 1 / Math.sqrt(dModel);
    const scores = rawScores.map(row => row.map(value => value * scale));

    // 3. Causaal masker: toekomst (j > i) onzichtbaar maken. -Infinity
    //    wordt via softmax een kans van exact 0 — geen future-information.
    for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
            scores[i][j] = -Infinity;
        }
    }

    // 4. Softmax per rij → kansverdeling over de ZICBARE posities (elke rij
    //    somt op tot 1.0; de diagonaal j = i is altijd zichtbaar).
    const attention = scores.map(row => softmax(row));

    // 5. De output: gewogen som van de value-vectoren.
    const output = matrixMultiply(attention, V);
    if (!output) return { output: null, attention: null };

    return { output, attention };
}