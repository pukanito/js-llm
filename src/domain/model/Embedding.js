/**
 * Embedding.js - STAP 2 VAN DE LLM-PIPELINE: Token naar vector.
 *
 * WAT DOET DIT BESTAND?
 * Maakt voor elk token in het vocabulaire een "embedding": een rij met `dModel`
 * getallen (in dit project: 64). De embedding is de *betekenis-representatie*
 * van het token: het model rekent namelijk alleen met getallen, niet met woorden.
 *
 * WAAROM WILLEKEURIG? In dit POC is het een simulatie. In een écht getraind
 * model leert het model deze getallen zelf (via backpropagation) — woorden die
 * vaak in dezelfde context voorkomen, krijgen dan embeddings die dicht bij elkaar
 * liggen ("bal" en "bollen" dan). Zie GLOSSARY.md onder "Embedding".
 */

/**
 * Initialiseert de embedding-lookup-tabel voor een vocabulaire.
 *
 * @param {string[]} vocabulary - De lijst van tokens (uit de getrainde tokenizer).
 * @param {number} dModel - De lengte van elke embedding-vector (moet even zijn voor PE).
 * @param {function(): number} [rng=Math.random] - Generator voor willekeurige
 *        initialisatie. Geef `createRng(seed)` voor reproduceerbare runs.
 * @returns {Map<string, number[]>} Map van token → embedding-vector.
 */
export function initializeEmbeddingMatrix(vocabulary, dModel, rng = Math.random) {
    if (!Array.isArray(vocabulary) || vocabulary.length === 0) {
        throw new RangeError("Vocabulaire mag niet leeg zijn.");
    }
    if (!Number.isInteger(dModel) || dModel <= 0) {
        throw new RangeError(`dModel moet een positief geheel getal zijn, kreeg: ${dModel}`);
    }

    const embeddingMap = new Map();
    for (const token of vocabulary) {
        // Initialiseer met kleine, willekeurige waarden (-0.1 tot 0.1).
        // Tijdens training (TrainingLoop.js) worden deze vectoren aangepast:
        // het model LEERT ze via backpropagation + SGD.
        const vector = Array.from({ length: dModel }, () => (rng() * 0.2) - 0.1);
        embeddingMap.set(token, vector);
    }
    return embeddingMap;
}

/**
 * Bouwt de embedding-lookup-tabel uit een OP GESLAGEN record (JSON-object
 * token → vector), bijvoorbeeld geladen door `infrastructure/ModelRepository`.
 * Dit is het spiegelbeeld van `initializeEmbeddingMatrix`: daar leert het
 * model de vectoren (TrainingLoop.js), hier worden de geleerde vectoren
 * hergebruikt door de pipeline (TrainingPipeline.js).
 *
 * @param {string[]} vocabulary - De tokenlijst waarvoor embeddings bestaan.
 * @param {number} dModel - De verwachte lengte van elke embedding-vector.
 * @param {Object<string, number[]>} record - Plaatste object: token → vector
 *        (zoals `Object.fromEntries(embeddingsMap)` het teruggeeft).
 * @returns {Map<string, number[]>} Map van token → embedding-vector (kopieën).
 * @throws {RangeError} Als het vocabulaire leeg is, dModel ongeldig is, of een
 *          token geen vector van de juiste lengte heeft.
 * @throws {TypeError} Als het record geen object is.
 */
export function createEmbeddingsFromRecord(vocabulary, dModel, record) {
    if (!Array.isArray(vocabulary) || vocabulary.length === 0) {
        throw new RangeError("Vocabulaire mag niet leeg zijn.");
    }
    if (!Number.isInteger(dModel) || dModel <= 0) {
        throw new RangeError(`dModel moet een positief geheel getal zijn, kreeg: ${dModel}`);
    }
    if (!record || typeof record !== 'object' || Array.isArray(record)) {
        throw new TypeError("Embedding-record moet een object (token → vector) zijn.");
    }

    const embeddingMap = new Map();
    for (const token of vocabulary) {
        const vector = record[token];
        if (!Array.isArray(vector) || vector.length !== dModel) {
            throw new RangeError(
                `Embedding van token '${token}' ontbreekt of heeft onjuiste lengte (verwacht ${dModel}, kreeg ${Array.isArray(vector) ? vector.length : 'geen array'}).`
            );
        }
        embeddingMap.set(token, [...vector]);
    }
    return embeddingMap;
}