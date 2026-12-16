/**
 * Loss.js - STAP 7 VAN DE LLM-PIPELINE: beoordelen van de voorspelling.
 *
 * WAT DOET DIT BESTAND?
 * Cross-entropy loss meet hoe goed de voorspelling van het model was:
 * hoe lager de score, hoe beter. Als het model het juiste token met
 * 90% kans voorspelde, is de loss laag; had het er maar 1% aan, dan is
 * de loss hoog.
 *
 * WAAROM EEN DOMEIN-BESTAND? Cross-entropy is geen generieke wiskunde,
 * maar een kernbegrip uit machine learning. Vandaar dat dit bestand in
 * `domain/model/` staat en niet in `domain/math/`.
 *
 * THEORIE: zie GLOSSARY.md onder "Cross-Entropy Loss" en LLM_Theory.md.
 */

/**
 * Bereken de Cross-Entropy Loss.
 *
 * @param {number[][]} probabilities - Waarschijnlijkheidsmatrix (softmax-output):
 *                                     [sequentie-lengte x vocabulairegrootte].
 * @param {number[]} trueTokenIndices - De werkelijke token-IDs per positie.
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
        // Bescherming tegen onbekende tokens (index -1) en log(0):
        if (!Number.isInteger(idx) || idx < 0 || idx >= probabilities[i].length) {
            console.warn(`Waarschuwing: ware index ${idx} op positie ${i} is buiten het bereik — overgeslagen als fout.`);
            totalLoss -= Math.log(1e-12);
            continue;
        }

        const p_i = probabilities[i][idx]; // Waarschijnlijkheid van de ware klasse
        if (p_i > 0) {
            totalLoss -= Math.log(p_i); // Negatieve log-waarschijnlijkheid
        } else {
            // Bescherming tegen log(0) door een zeer kleine epsilon te gebruiken
            totalLoss -= Math.log(1e-12);
        }
    }

    return totalLoss / sequenceLength; // Gemiddelde over de sequentie
}