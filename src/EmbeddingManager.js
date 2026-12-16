/**
 * EmbeddingManager.js - Beheert de lookup-tabel voor token embeddings.
 */
export function initializeEmbeddingMatrix(vocabulary, dModel) {
    const embeddingMap = new Map();
    for (const token of vocabulary) {
        // Initialiseer met kleine, willekeurige waarden (-0.1 tot 0.1)
        const vector = Array.from({ length: dModel }, () => (Math.random() * 0.2) - 0.1);
        embeddingMap.set(token, vector);
    }
    return embeddingMap;
}