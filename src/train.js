/**
 * train.js - HET DUNNE ENTRYPOINT VOOR DE TRAININGSRUN.
 *
 * Spiegelbeeld van main.js (de demo-run), maar dan voor ECHT leren:
 *   1. Lees `config/modelConfig.json` (hyperparameters: epochs, lr, optimizer,
 *      batchSize, validationSplit, seed).
 *   2. Lees `data/corpus.json` (trainingsmateriaal + bevroren testtekstensuite).
 *   3. Roep de applicatielaag aan: `trainModel(...)`.
 *   4. Sla het getrainde model op als JSON-artifact (ModelRepository), zodat
 *      `npm start` (de pipeline) het kan hergebruiken.
 *   5. Geef het resultaat door aan de presentatielaag: `printTrainingResult(...)`.
 *
 * Start met: `npm run train` (of: node src/train.js).
 */

import { readFile } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

import { trainModel } from './application/TrainingLoop.js';
import { printTrainingResult } from './presentation/ReportPrinter.js';
import { saveTrainedModel } from './infrastructure/ModelRepository.js';

const __dirname = dirname(fileURLToPath(import.meta.url));

async function loadJson(relativePath) {
    const absolutePath = resolve(__dirname, '..', relativePath);
    const raw = await readFile(absolutePath, 'utf-8');
    return JSON.parse(raw);
}

async function main() {
    const config = await loadJson('config/modelConfig.json');
    const data = await loadJson('data/corpus.json');

    const result = trainModel({
        corpus: data.corpus,
        testTexts: data.testTexts,
        dModel: config.dModel,
        dHidden: config.dHidden ?? 128,
        maxSequenceLength: config.maxSequenceLength,
        maxVocabSize: config.maxVocabSize,
        bpeMinimalMaxCount: config.bpeMinimalMaxCount,
        epochs: config.epochs,
        optimizer: config.optimizer,
        learningRate: config.learningRate,
        batchSize: config.batchSize,
        validationSplit: config.validationSplit,
        earlyStoppingPatience: config.earlyStoppingPatience ?? 0,
        seed: config.seed
    });

    // Het getrainde model als JSON-artifact opslaan, zodat `npm start`
    // (de pipeline) het kan hergebruiken i.p.v. willekeurig te initialiseren.
    // De volgorde van de embeddings-keys is de volgorde van het vocabulaire
    // (initializeEmbeddingMatrix voegt in vocabulaire-orde toe).
    if (result.model && result.embeddings && result.block) {
        const relativePath = config.modelPath ?? 'models/trainedModel.json';
        await saveTrainedModel(resolve(__dirname, '..', relativePath), {
            dModel: config.dModel,
            dHidden: config.dHidden ?? 128,
            vocabulary: [...result.embeddings.keys()],
            embeddings: result.embeddings,
            weights: result.model.weights,
            bias: result.model.bias,
            attentionWeights: result.block.attention,
            layerNorm1: result.block.layerNorm1,
            layerNorm2: result.block.layerNorm2,
            feedForward: result.block.feedForward,
            metadata: {
                seed: config.seed,
                epochs: config.epochs,
                optimizer: config.optimizer ?? 'sgd',
                learningRate: config.learningRate,
                batchSize: config.batchSize ?? 0,
                validationSplit: config.validationSplit ?? 0,
                earlyStoppingPatience: config.earlyStoppingPatience ?? 0,
                initialLoss: result.initialLoss,
                finalLoss: result.finalLoss,
                validationLoss: result.validationLoss,
                bestEpoch: result.bestEpoch,
                bestValidationLoss: result.bestValidationLoss,
                testLoss: result.testLoss,
                testResults: result.testResults
            }
        });
        console.log(`💾 Getraind model opgeslagen: ${relativePath}`);
    }

    printTrainingResult(result);
}

main().catch(err => {
    console.error("❌ De trainingsrun kon niet uitgevoerd worden:", err);
    process.exitCode = 1;
});