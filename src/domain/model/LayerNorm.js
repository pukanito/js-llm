/**
 * LayerNorm.js - LAAGNORMALISATIE: DE "ORDE-MAKER" VOOR ELKE POSITIE-VECTOR.
 *
 * WAT DOET DIT BESTAND?
 * Een transformer-blok rekenend met many residual-connections: de vectoren
 * groeien onbeperkt in grootte en schaal, en training wordt onstabiel
 * (grote lr → crash; kleine lr → traag). LayerNorm fixt VÓÓR elke sublaag de
 * schaal van elke positie-vector afzonderlijk:
 *
 *   Gemiddelde en variantie per RIJ berekenen, dan normaliseren:
 *     x̂[j] = (x[j] - gemiddelde(x)) / √(variantie(x) + ε)
 *
 * Daarna twee LEERBARE parameters per dimensie:
 *     uit[j] = γ[j] · x̂[j] + β[j]
 *
 * γ ("gain", beginwaarde 1) en β ("bias"/"shift", beginwaarde 0) laten het
 * model de normalisatie weer GEDEELTELIJK ongedaan maken waar nodig — het
 * leert dus zelf hoe "normaal" een feature mag zijn.
 *
 * WAAROM PRE-LN? In dit project (en in moderne transformers) staat LayerNorm
 * VÓÓR de sublaag (attention / feed-forward), niet erna:
 *     x → LN → attention → + x (residual) → LN → feed-forward → + (residual)
 * Het residual-pad blijft dan een Schoon identiteitspad (geen normalisatie
 * ertussen), wat backpropagation veel stabieler maakt.
 *
 * WAAROM ε? De ε (standaard 1e-5) voorkomt deling door nul als een rij
 * constant is (variantie 0).
 *
 * INIT: γ = 1 en β = 0 — de EENIGE "init" in dit project die GEEN rng
 * gebruikt: een vers geïnitieerd blok moet precies starten als "gewoon even
 * doorstromen". Deterministisch, dus geen RNG-orde-contract.
 *
 * PUUR DOMEIN: dezelfde input → dezelfde output, geen neveneffecten. De
 * foutstroom terug door deze laag staat in Backpropagation.js →
 * computeLayerNormGradients (die herberekent gemiddelde/variantie uit X,
 * zoals computeAttentionGradients Q/K/V herberekent — stateless-ontwerp).
 *
 * THEORIE: zie docs/LLM_Theory.md ("Het transformer-blok") en
 * docs/GLOSSARY.md onder "LayerNorm".
 */

/** Standaard ε voor numerieke stabiliteit (geen deling door nul). */
export const LAYER_NORM_EPS = 1e-5;

/**
 * Maakt de LEERBARE parameters van één LayerNorm-laag: γ = 1 en β = 0.
 * Bewust GEEN rng: zie het header-commentaar ("INIT").
 *
 * @param {number} dModel - Aantal dimensies (grootte van γ en β).
 * @returns {{gamma: number[], beta: number[]}} De twee parameters, elk [dModel].
 * @throws {RangeError} Als dModel geen positief geheel getal is.
 */
export function createLayerNormParams(dModel) {
    if (!Number.isInteger(dModel) || dModel <= 0) {
        throw new RangeError(`dModel moet een positief geheel getal zijn, kreeg: ${dModel}`);
    }
    return {
        gamma: new Array(dModel).fill(1),
        beta: new Array(dModel).fill(0)
    };
}

/**
 * Valideert de vorm van LayerNorm-parameters (intern, gedeeld met de
 * backward-pass in Backpropagation.js).
 */
export function isValidLayerNormParams(params, dModel) {
    if (!params || typeof params !== 'object') return false;
    const vectorValid = (v) => Array.isArray(v) && v.length === dModel &&
        v.every(x => Number.isFinite(x));
    return vectorValid(params.gamma) && vectorValid(params.beta);
}

/**
 * FORWARD PASS VAN EEN LAAGNORMALISATIE-LAAG.
 *
 * STAPPEN (per rij i van X — onafhankelijk van de andere posities):
 *   1. gemiddelde = Σ x[i][j] / d
 *   2. variantie = Σ (x[i][j] - gemiddelde)² / d
 *   3. x̂[i][j] = (x[i][j] - gemiddelde) / √(variantie + ε)
 *   4. output[i][j] = γ[j] · x̂[i][j] + β[j]
 *
 * @param {number[][]} X - De input-matrix [sequentie-lengte × dModel].
 * @param {{gamma: number[], beta: number[]}} params - De LayerNorm-parameters.
 * @param {number} [eps=LAYER_NORM_EPS] - Numerieke stabiliteit.
 * @returns {{output: number[][]|null}} De genormaliseerde matrix [n × d].
 *          Bij fout: output null (stijl als attentionForward).
 */
export function layerNormForward(X, params, eps = LAYER_NORM_EPS) {
    if (!Array.isArray(X) || X.length === 0 || !Array.isArray(X[0]) || X[0].length === 0) {
        console.error("Fout: X is leeg of geen matrix.");
        return { output: null };
    }
    const dModel = X[0].length;
    if (!isValidLayerNormParams(params, dModel)) {
        console.error(`Fout: LayerNorm-parameters (gamma, beta) moeten elk een finite vector [${dModel}] zijn.`);
        return { output: null };
    }
    if (!Number.isFinite(eps) || eps < 0) {
        console.error(`Fout: eps moet ≥ 0 zijn, kreeg: ${eps}.`);
        return { output: null };
    }

    const output = Array.from({ length: X.length }, (unused, i) => {
        const row = X[i];
        // 1-2. Gemiddelde en variantie van DEZE positie-vector.
        const mean = row.reduce((sum, value) => sum + value, 0) / dModel;
        const variance = row.reduce((sum, value) => sum + (value - mean) ** 2, 0) / dModel;
        // 3. Normaliseren (met ε tegen deling door nul).
        const rstd = 1 / Math.sqrt(variance + eps);
        // 4. Leerbare schaal/shift toepassen.
        return row.map((value, j) => params.gamma[j] * (value - mean) * rstd + params.beta[j]);
    });

    return { output };
}
