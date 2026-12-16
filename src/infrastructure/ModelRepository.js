/**
 * ModelRepository.js - PERSISTENTIE VAN HET GETRAINDE MODEL (JSON).
 *
 * WAAROM EEN APARTE LAAG? In DDD-termen hoort file-IO nergens in het domein
 * (dat moet puur blijven: same input → same output, geen neveneffecten) en
 * ook niet in de entrypoints (te veel logica daar). Dit bestand is de
 * "infrastructure": het vertaalt het getrainde model — Maps en arrays in
 * geheugen — naar een JSON-bestand en terug.
 *
 * WAT WORDT OP GESLAGEN?
 *   - het vocabulaire (tokens, in volgorde),
 *   - de embeddings (token → vector), geleerd via backpropagation + SGD,
 *   - de gewichten W en bias b van de output-laag,
 *   - metadata (seed, epochs, learning rate, losses) voor reproduceerbaarheid.
 *
 * Gebruik: `train.js` slaat op via `saveTrainedModel` (na `npm run train`);
 * `main.js` laadt via `loadTrainedModel` (bij `npm start`). De pipeline
 * (TrainingPipeline.js) gebruikt het geladen model dan in plaats van
 * willekeurige initialisatie — `npm start` toont dan de échte, getrainde
 * prestatie in plaats van een structuur-demo.
 */

import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';

/** Versie van het artifact-formaat: bump bij brekende wijzigingen in het schema. */
const ARTIFACT_VERSION = 1;

/**
 * SLAAT HET GETRAINDE MODEL OP als menselijk leesbaar JSON-bestand.
 *
 * Validatie faalt-fast vóórdat er iets geschreven wordt: een onvolledig
 * artifact is erger dan geen artifact (de pipeline zou er dan stuk op lopen).
 *
 * @param {string} filePath - Absoluut of relatief pad naar het JSON-bestand
 *        (tussenliggende mappen worden automatisch aangemaakt).
 * @param {Object} parts - De te bewaren model-onderdelen.
 * @param {number} parts.dModel - Embedding-dimensie.
 * @param {string[]} parts.vocabulary - De tokens, in vocabulaire-orde.
 * @param {Map<string, number[]>} parts.embeddings - Token → embedding-vector.
 * @param {number[][]} parts.weights - Output-gewichten W [dModel × vocabSize].
 * @param {number[]} parts.bias - Output-bias b [vocabSize].
 * @param {Object} [parts.metadata={}] - Vrije metadata (seed, losses, ...).
 * @returns {Promise<string>} Het pad waarnaar opgeslagen is.
 * @throws {Error} Als het model incomplete of inconsistent is.
 */
export async function saveTrainedModel(filePath, { dModel, vocabulary, embeddings, weights, bias, metadata = {} }) {
    if (!(embeddings instanceof Map)) {
        throw new Error("Embeddings moeten een Map (token → vector) zijn bij het opslaan.");
    }

    const artifact = {
        version: ARTIFACT_VERSION,
        savedAt: new Date().toISOString(),
        dModel,
        vocabSize: vocabulary.length,
        vocabulary: [...vocabulary],
        embeddings: Object.fromEntries(embeddings),
        weights,
        bias,
        metadata
    };

    // Dezelfde validatie als bij het laden: wat opgeslagen wordt, moet ook
    // later weer geladen kunnen worden.
    validateArtifact(artifact, 'Op te slaan model');

    await mkdir(dirname(filePath), { recursive: true });
    await writeFile(filePath, JSON.stringify(artifact, null, 2), 'utf-8');
    return filePath;
}

/**
 * LAADT EER EEN OP GESLAGEN MODEL, of `null` als er geen bestand bestaat.
 *
 * `null` teruggeven (in plaats van gooien) is hier bewust: "nog geen getraind
 * model" is een LEGITIEME, verwachte toestand — de entrypoint beslist dan om
 * terug te vallen op willekeurige initialisatie (met een waarschuwing).
 * Een bestaand maar beschadigd/incorrect bestand gooit daarentegen een Error.
 *
 * @param {string} filePath - Pad naar het JSON-bestand.
 * @returns {Promise<Object|null>} Het artifact (gevalideerd), of null als
 *          het bestand niet bestaat.
 * @throws {Error} Als het bestand geen geldige JSON is of een ongeldige vorm
 *          heeft (beschadigd — hertrain met `npm run train`).
 */
export async function loadTrainedModel(filePath) {
    let raw;
    try {
        raw = await readFile(filePath, 'utf-8');
    } catch (err) {
        if (err.code === 'ENOENT') {
            return null; // Nog geen getraind model → val terug op random init.
        }
        throw err;
    }

    let artifact;
    try {
        artifact = JSON.parse(raw);
    } catch (err) {
        throw new Error(
            `Modelbestand '${filePath}' is geen geldige JSON (${err.message}). Hertrain met \`npm run train\`.`
        );
    }

    validateArtifact(artifact, `Modelbestand '${filePath}'`);
    return artifact;
}

/**
 * Valideert de vorm van een artifact (intern): alle vereiste velden aanwezig
 * en de dimensies onderling consistent. Gooit een duidelijke Error met het
 * gegeven label erbij.
 *
 * @param {Object} artifact - Het te controleren artifact.
 * @param {string} label - Context voor de foutmelding (pad of 'Op te slaan model').
 */
function validateArtifact(artifact, label) {
    const fail = (msg) => new Error(`${label} is ongeldig: ${msg}.`);

    if (!artifact || typeof artifact !== 'object' || Array.isArray(artifact)) {
        throw fail('leeg of geen object');
    }
    if (artifact.version !== ARTIFACT_VERSION) {
        throw fail(`verwachte artifact-versie ${ARTIFACT_VERSION}, kreeg ${artifact.version}`);
    }

    const { dModel, vocabulary, embeddings, weights, bias } = artifact;

    if (!Number.isInteger(dModel) || dModel <= 0) {
        throw fail('dModel ontbreekt of is geen positief geheel getal');
    }
    if (!Array.isArray(vocabulary) || vocabulary.length === 0 ||
        !vocabulary.every(token => typeof token === 'string')) {
        throw fail('vocabulary ontbreekt, is leeg, of bevat geen strings');
    }
    if (artifact.vocabSize !== vocabulary.length) {
        throw fail('vocabSize matcht niet met de lengte van het vocabulary');
    }
    if (!embeddings || typeof embeddings !== 'object' || Array.isArray(embeddings)) {
        throw fail('embeddings ontbreekt of is geen object (token → vector)');
    }
    for (const token of vocabulary) {
        const vector = embeddings[token];
        if (!Array.isArray(vector) || vector.length !== dModel) {
            throw fail(`embedding van token '${token}' ontbreekt of heeft een andere lengte dan dModel (${dModel})`);
        }
    }
    if (!Array.isArray(weights) || weights.length !== dModel ||
        !weights.every(row => Array.isArray(row) && row.length === vocabulary.length)) {
        throw fail(`gewichten (W) moeten een matrix [${dModel} × ${vocabulary.length}] zijn`);
    }
    if (!Array.isArray(bias) || bias.length !== vocabulary.length) {
        throw fail(`bias (b) moet lengte ${vocabulary.length} hebben`);
    }
}