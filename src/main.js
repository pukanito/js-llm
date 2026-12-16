/**
 * main.js - HET DUNNE ENTRYPOINT: laadt config + corpus en start de run.
 *
 * DIT BESTAND DOET ZO WEINIG MOGELIJK:
 *   1. Lees `config/modelConfig.json` (hyperparameters).
 *   2. Lees `data/corpus.json` (trainingsmateriaal + bevroren testtekstensuite).
 *   3. Laad het getrainde model (indien aanwezig) — opgeslagen door
 *      `npm run train` via ModelRepository.
 *   4. Roep de applicatielaag aan: `runPipeline(...)`.
 *   5. Geef het resultaat door aan de presentatielaag: `printResult(...)`.
 *
 * Zo blijft "de theorie" (domain), "het plan" (application) en "de output"
 * (presentation) netjes gescheiden — de kern van lichte DDD.
 */

import { readFile } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

import { runPipeline } from './application/TrainingPipeline.js';
import { printResult } from './presentation/ReportPrinter.js';
import { loadTrainedModel } from './infrastructure/ModelRepository.js';

const __dirname = dirname(fileURLToPath(import.meta.url));

async function loadJson(relativePath) {
    const absolutePath = resolve(__dirname, '..', relativePath);
    const raw = await readFile(absolutePath, 'utf-8');
    return JSON.parse(raw);
}

async function main() {
    const config = await loadJson('config/modelConfig.json');
    const data = await loadJson('data/corpus.json');

    // Het getrainde model laden (indien aanwezig): `npm run train` slaat het
    // op via ModelRepository. Bestaat het niet (of is het een oud formaat,
    // bv. vóór de transformer-blok-uitbreiding) → pipeline valt terug op
    // willekeurige initialisatie (structuur-demo).
    const modelPath = resolve(__dirname, '..', config.modelPath ?? 'models/trainedModel.json');
    let trainedModel = null;
    try {
        trainedModel = await loadTrainedModel(modelPath);
    } catch (err) {
        console.warn(`⚠️  Het opgeslagen model kon niet geladen worden: ${err.message}`);
        console.warn("   → Overgeschakeld naar willekeurige initialisatie. Hertrain met `npm run train`.");
        trainedModel = null;
    }
    if (trainedModel && trainedModel.dModel !== config.dModel) {
        console.warn(`⚠️  Getraind model heeft dModel=${trainedModel.dModel}, maar de config zegt dModel=${config.dModel} — overgeschakeld naar willekeurige initialisatie. Hertrain met \`npm run train\`.`);
        trainedModel = null;
    }

    const result = runPipeline({
        corpus: data.corpus,
        testTexts: data.testTexts,
        dModel: config.dModel,
        dHidden: config.dHidden ?? 128,
        maxSequenceLength: config.maxSequenceLength,
        maxVocabSize: config.maxVocabSize,
        bpeMinimalMaxCount: config.bpeMinimalMaxCount,
        trainedModel
    });

    printResult(result);
}

main().catch(err => {
    console.error("❌ De pipeline kon niet uitgevoerd worden:", err);
    process.exitCode = 1;
});