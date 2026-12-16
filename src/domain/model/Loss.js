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

/**
 * Bereken de GRADIENT van de cross-entropy loss t.o.v. de logits.
 *
 * WAT DOET DIT? Dit is het hart van backpropagation: hoe moet elke logit
 * veranderen om de loss te verkleinen? Het antwoord verrassend elegant —
 * en berust op een klassiekresultaat uit de calculus (kettingregel op
 * softmax + cross-entropy):
 *
 *   dLogits[i][j] = probabilities[i][j] - onehot(i, j)
 *
 * oftewel: "de voorspelde kans min de gewenste kans (1 voor het juiste
 * token, 0 voor de rest)". Voorspelde je het juiste token met 90%, dan is
 * de gradient -0.1 (kleine correctie); met 1% dan is die +0.99 (grote
 * correctie). De gradient "duwt" de logit van het juiste token omhoog en
 * die van de rest omlaag.
 *
 * NOTE: deze functie geeft de gradient t.o.v. de SOM over de sequentie
 * (zonder deling door n). `Backpropagation.computeGradients` deelt door
 * de sequentie-lengte, zodat de gradient overeenkomt met de GEMIDDELDE
 * loss die `crossEntropyLoss` retourneert.
 *
 * @param {number[][]} probabilities - Softmax-output [sequentie-lengte x vocabulairegrootte].
 * @param {number[]} trueTokenIndices - De werkelijke token-IDs per positie.
 * @returns {number[][]|null} De gradientmatrix [sequentie-lengte x vocabulairegrootte],
 *          of null als de dimensies niet matchen.
 */
export function crossEntropyGradient(probabilities, trueTokenIndices) {
    if (!Array.isArray(probabilities) || probabilities.length === 0) {
        console.error("Fout: probabilities is leeg of geen array.");
        return null;
    }
    if (probabilities.length !== trueTokenIndices.length) {
        console.error("Fout: Dimensies van waarschijnlijkheden en ware indices matchen niet.");
        return null;
    }

    const vocabSize = probabilities[0].length;
    const gradient = [];

    for (let i = 0; i < probabilities.length; i++) {
        const targetIdx = trueTokenIndices[i];
        const row = new Array(vocabSize);

        // Bescherming: een ongeldige index (bijv. -1 voor onbekend token)
        // levert automatisch een onehot-vector van nullen op (geen match).
        if (!Number.isInteger(targetIdx) || targetIdx < 0 || targetIdx >= vocabSize) {
            console.warn(`Waarschuwing: ware index ${targetIdx} op positie ${i} is buiten het bereik — onehot is all-nullen.`);
        }

        for (let j = 0; j < vocabSize; j++) {
            // onehot(target): 1 op de positie van het ware token, 0 elders.
            const onehot = (j === targetIdx) ? 1 : 0;
            row[j] = probabilities[i][j] - onehot;
        }
        gradient.push(row);
    }

    return gradient;
}