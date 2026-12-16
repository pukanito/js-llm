/**
 * PositionalEncoder.js - Verantwoordelijk voor het genereren van de Sinusoidale PE-matrix.
 */
export function createPositionalEncoding(maxSequenceLength, dModel) {
    const pe = [];
    for (let pos = 0; pos < maxSequenceLength; pos++) {
        pe[pos] = [];
        for (let i = 0; i < dModel; i++) {
            // Gebruikt de formule: 10000^(2 * floor(i/2) / d_model)
            const denominator = Math.pow(10000, (2 * Math.floor(i / 2)) / dModel);
            
            if (i % 2 === 0) {
                pe[pos][i] = Math.sin(pos / denominator);
            } else {
                pe[pos][i] = Math.cos(pos / denominator);
            }
        }
    }
    return pe;
}