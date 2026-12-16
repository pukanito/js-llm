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
            vocabulary: ['de', 'bal'],
            embeddings: new Map([
                ['de', [0.1, 0.2]],
                ['bal', [0.3, 0.4]]
            ]),
            weights: [[0.5, 0.6], [0.7, 0.8]],
            bias: [0.1, 0.2],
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
        assert.strictEqual(loaded.metadata.seed, 42);
        assert.strictEqual(loaded.metadata.finalLoss, 3.5);
    });

    test('saveTrainedModel maakt tussenliggende mappen automatisch aan', async () => {
        const filePath = join(dir, 'sub', 'dir', 'model.json');
        await saveTrainedModel(filePath, sampleParts());

        const raw = await readFile(filePath, 'utf-8');
        const parsed = JSON.parse(raw);
        assert.strictEqual(parsed.version, 1, 'Version-veld aanwezig');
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

    test('saveTrainedModel wijst een incomplete model af (missende embedding)', async () => {
        const parts = sampleParts();
        parts.embeddings = new Map([['de', [0.1, 0.2]]]); // 'bal' ontbreekt

        await assert.rejects(
            () => saveTrainedModel(join(dir, 'incomplete.json'), parts),
            err => err instanceof Error && /ongeldig/.test(err.message)
        );
    });
});