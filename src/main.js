/**
 * main.js - HET DUNNE ENTRYPOINT: laadt config + corpus en start de run.
 *
 * DIT BESTAND DOET ZO WEINIG MOGELIJK:
 *   1. Lees `config/modelConfig.json` (hyperparameters).
 *   2. Lees `data/corpus.json` (trainingsmateriaal + testtekst).
 *   3. Roep de applicatielaag aan: `runPipeline(...)`.
 *   4. Geef het resultaat door aan de presentatielaag: `printResult(...)`.
 *
 * Zo blijft "de theorie" (domain), "het plan" (application) en "de output"
 * (presentation) netjes gescheiden — de kern van lichte DDD.
 */

import { readFile } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

import { runPipeline } from './application/TrainingPipeline.js';
import { printResult } from './presentation/ReportPrinter.js';

const __dirname = dirname(fileURLToPath(import.meta.url));

async function loadJson(relativePath) {
    const absolutePath = resolve(__dirname, '..', relativePath);
    const raw = await readFile(absolutePath, 'utf-8');
    return JSON.parse(raw);
}

async function main() {
    const config = await loadJson('config/modelConfig.json');
    const data = await loadJson('data/corpus.json');

    const result = runPipeline({
        corpus: data.corpus,
        testText: data.testText,
        dModel: config.dModel,
        maxSequenceLength: config.maxSequenceLength,
        maxVocabSize: config.maxVocabSize,
        bpeMinimalMaxCount: config.bpeMinimalMaxCount
    });

    printResult(result);
}

main().catch(err => {
    console.error("❌ De pipeline kon niet uitgevoerd worden:", err);
    process.exitCode = 1;
});