/**
 * train.js - HET DUNNE ENTRYPOINT VOOR DE TRAININGSRUN.
 *
 * Spiegelbeeld van main.js (de demo-run), maar dan voor ECHT leren:
 *   1. Lees `config/modelConfig.json` (hyperparameters, incl. epochs/lr/seed).
 *   2. Lees `data/corpus.json` (trainingsmateriaal + testtekst).
 *   3. Roep de applicatielaag aan: `trainModel(...)`.
 *   4. Geef het resultaat door aan de presentatielaag: `printTrainingResult(...)`.
 *
 * Start met: `npm run train` (of: node src/train.js).
 */

import { readFile } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

import { trainModel } from './application/TrainingLoop.js';
import { printTrainingResult } from './presentation/ReportPrinter.js';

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
        testText: data.testText,
        dModel: config.dModel,
        maxSequenceLength: config.maxSequenceLength,
        maxVocabSize: config.maxVocabSize,
        bpeMinimalMaxCount: config.bpeMinimalMaxCount,
        epochs: config.epochs,
        learningRate: config.learningRate,
        seed: config.seed
    });

    printTrainingResult(result);
}

main().catch(err => {
    console.error("❌ De trainingsrun kon niet uitgevoerd worden:", err);
    process.exitCode = 1;
});