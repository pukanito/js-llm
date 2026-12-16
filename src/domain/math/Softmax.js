/**
 * Softmax.js - STAP 6 VAN DE LLM-PIPELINE: van scores naar waarschijnlijkheden.
 *
 * WAT DOET DIT BESTAND?
 * Zet een vector ruwe scores (logits) om in een kansverdeling: alle getallen
 * worden positief en tellen samen op tot 1.0. Zo kan het model zeggen:
 * "ik denk voor 80% dat het volgende token 'bal' is".
 *
 * WAAROM `exp`? De exponentiële functie maakt grote verschillen in scores
 * zichtbaar en zet negatieve waarden om in positieve kansen.
 * Zie GLOSSARY.md onder "Softmax" en "Logits".
 */

/**
 * Softmax activatiefunctie voor een vector (logits).
 *
 * @param {number[]} logits - De invoervector (ruwe scores).
 * @returns {number[]} De waarschijnlijkheidsverdeling (som = 1.0).
 */
export function softmax(logits) {
    // Stabilisatie: trek de max af om overflow te voorkomen
    const maxLogit = Math.max(...logits);
    const expValues = logits.map(logit => Math.exp(logit - maxLogit));
    const sumExp = expValues.reduce((a, b) => a + b, 0);

    return expValues.map(exp => exp / sumExp);
}