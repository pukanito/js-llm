import { test, describe, before, after } from 'node:test';
import assert from 'node:assert';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { saveTrainedModel, loadTrainedModel } from '../../src/infrastructure/ModelRepository.js';

describe('ModelRepository (infrastructure)', () => {

    let dir;

    before(async () => {
        dir = await mkdtemp(join(tmpdir(), 'modelrepo-'));
    });

    after(async () => {
        await rm(dir, { recursive: true, force: true });
    });

    /** Een klein, geldig setje model-onderdelen (2 dimensies, 2 tokens). */
    function sampleParts() {
        return {
            dModel: 2,
            dHidden: 3,
            vocabulary: ['de', 'bal'],
            embeddings: new Map([
                ['de', [0.1, 0.2]],
                ['bal', [0.3, 0.4]]
            ]),
            weights: [[0.5, 0.6], [0.7, 0.8]],
            bias: [0.1, 0.2],
            attentionWeights: {
                wq: [[0.11, 0.12], [0.13, 0.14]],
                wk: [[0.21, 0.22], [0.23, 0.24]],
                wv: [[0.31, 0.32], [0.33, 0.34]]
            },
            layerNorm1: { gamma: [1.0, 1.0], beta: [0.0, 0.0] },
            layerNorm2: { gamma: [1.1, 0.9], beta: [0.1, -0.1] },
            feedForward: {
                w1: [[0.41, 0.42, 0.43], [0.44, 0.45, 0.46]],
                w2: [[0.51, 0.52], [0.53, 0.54], [0.55, 0.56]]
            },
            metadata: { seed: 42, finalLoss: 3.5 }
        };
    }

    test('saveTrainedModel → loadTrainedModel behoudt het model (round-trip)', async () => {
        const filePath = join(dir, 'model.json');
        await saveTrainedModel(filePath, sampleParts());

        const loaded = await loadTrainedModel(filePath);

        assert.ok(loaded !== null, 'Artifact geladen');
        assert.strictEqual(loaded.dModel, 2);
        assert.strictEqual(loaded.vocabSize, 2);
        assert.deepStrictEqual(loaded.vocabulary, ['de', 'bal']);
        assert.deepStrictEqual(loaded.embeddings.de, [0.1, 0.2]);
        assert.deepStrictEqual(loaded.embeddings.bal, [0.3, 0.4]);
        assert.deepStrictEqual(loaded.weights, [[0.5, 0.6], [0.7, 0.8]]);
        assert.deepStrictEqual(loaded.bias, [0.1, 0.2]);
        assert.deepStrictEqual(loaded.attentionWeights, sampleParts().attentionWeights);
        assert.strictEqual(loaded.dHidden, 3);
        assert.deepStrictEqual(loaded.layerNorm1, { gamma: [1.0, 1.0], beta: [0.0, 0.0] });
        assert.deepStrictEqual(loaded.layerNorm2, { gamma: [1.1, 0.9], beta: [0.1, -0.1] });
        assert.deepStrictEqual(loaded.feedForward, sampleParts().feedForward);
        assert.strictEqual(loaded.metadata.seed, 42);
        assert.strictEqual(loaded.metadata.finalLoss, 3.5);
    });

    test('saveTrainedModel maakt tussenliggende mappen automatisch aan', async () => {
        const filePath = join(dir, 'sub', 'dir', 'model.json');
        await saveTrainedModel(filePath, sampleParts());

        const raw = await readFile(filePath, 'utf-8');
        const parsed = JSON.parse(raw);
        assert.strictEqual(parsed.version, 3, 'Version-veld aanwezig (v3: transformer-blok)');
    });

    test('loadTrainedModel geeft null terug als het bestand niet bestaat', async () => {
        const loaded = await loadTrainedModel(join(dir, 'bestaat-niet.json'));
        assert.strictEqual(loaded, null);
    });

    test('loadTrainedModel gooit een duidelijke Error voor beschadigde JSON', async () => {
        const filePath = join(dir, 'corrupt.json');
        await writeFile(filePath, '{ kapot ', 'utf-8');

        await assert.rejects(
            () => loadTrainedModel(filePath),
            err => err instanceof Error && /geen geldige JSON/.test(err.message)
        );
    });

    test('loadTrainedModel gooit als het artifact de verkeerde vorm heeft', async () => {
        const filePath = join(dir, 'vervormd.json');
        await saveTrainedModel(filePath, sampleParts());

        // Bewerkings-stap: W op een verkeerde vorm zetten (2×3 i.p.v. 2×2).
        const artifact = JSON.parse(await readFile(filePath, 'utf-8'));
        artifact.weights = [[0.5, 0.6, 0.9], [0.7, 0.8, 1.0]];
        await writeFile(filePath, JSON.stringify(artifact), 'utf-8');

        await assert.rejects(
            () => loadTrainedModel(filePath),
            err => err instanceof Error && /ongeldig/.test(err.message)
        );
    });

    test('loadTrainedModel wijst een v2-artifact (vóór transformer-blok) af met hertrain-hint', async () => {
        const filePath = join(dir, 'oud-v2.json');
        // Een oud artifact: versie 2 (wel attention, maar geen LN/FFN-velden) —
        // exact wat `npm run train` vóór de transformer-blok-uitbreiding opsloeg.
        const parts = sampleParts();
        const oudArtifact = {
            version: 2,
            savedAt: new Date().toISOString(),
            dModel: parts.dModel,
            vocabSize: parts.vocabulary.length,
            vocabulary: parts.vocabulary,
            embeddings: Object.fromEntries(parts.embeddings),
            weights: parts.weights,
            bias: parts.bias,
            attentionWeights: parts.attentionWeights,
            metadata: parts.metadata
        };
        await writeFile(filePath, JSON.stringify(oudArtifact), 'utf-8');

        await assert.rejects(
            () => loadTrainedModel(filePath),
            err => err instanceof Error &&
                /niet meer ondersteund/.test(err.message) &&
                /npm run train/.test(err.message)
        );
    });

    test('loadTrainedModel wijst een v3-artifact zonder feedForward-velden af', async () => {
        const filePath = join(dir, 'zonder-ffn.json');
        // Versie 3, maar het v3-schema niet compleet (oud formaat met versie-
        // nummer erop): de validator moet de ontbrekende lagen alsnog vangen.
        const parts = sampleParts();
        const artifact = {
            version: 3,
            savedAt: new Date().toISOString(),
            dModel: parts.dModel,
            dHidden: parts.dHidden,
            vocabSize: parts.vocabulary.length,
            vocabulary: parts.vocabulary,
            embeddings: Object.fromEntries(parts.embeddings),
            weights: parts.weights,
            bias: parts.bias,
            attentionWeights: parts.attentionWeights,
            layerNorm1: parts.layerNorm1,
            layerNorm2: parts.layerNorm2,
            metadata: parts.metadata
            // feedForward bewust weggelaten — de validator moet dit vangen.
        };
        await writeFile(filePath, JSON.stringify(artifact), 'utf-8');

        await assert.rejects(
            () => loadTrainedModel(filePath),
            err => err instanceof Error && /feedForward/.test(err.message)
        );
    });
    test('loadTrainedModel wijst een v1-artifact (vóór attention) af met hertrain-hint', async () => {
        const filePath = join(dir, 'oud-v1.json');
        // Een oud artifact: versie 1 en zonder attentionWeights — exact wat
        // `npm run train` vóór de attention-uitbreiding opsloeg.
        const parts = sampleParts();
        const oudArtifact = {
            version: 1,
            savedAt: new Date().toISOString(),
            dModel: parts.dModel,
            vocabSize: parts.vocabulary.length,
            vocabulary: parts.vocabulary,
            embeddings: Object.fromEntries(parts.embeddings),
            weights: parts.weights,
            bias: parts.bias,
            metadata: parts.metadata
        };
        await writeFile(filePath, JSON.stringify(oudArtifact), 'utf-8');

        await assert.rejects(
            () => loadTrainedModel(filePath),
            err => err instanceof Error &&
                /niet meer ondersteund/.test(err.message) &&
                /npm run train/.test(err.message)
        );
    });

    test('saveTrainedModel wijst een incomplete model af (missende embedding)', async () => {
        const parts = sampleParts();
        parts.embeddings = new Map([['de', [0.1, 0.2]]]); // 'bal' ontbreekt

        await assert.rejects(
            () => saveTrainedModel(join(dir, 'incomplete.json'), parts),
            err => err instanceof Error && /ongeldig/.test(err.message)
        );
    });
});