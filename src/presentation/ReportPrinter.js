/**
 * ReportPrinter.js - DE ETALAGE: output van de pipeline.
 *
 * WAT DOET DIT BESTAND?
 * Vormt de console-uitom van de run: kopteksten, vinkjes en de loss-indicatie.
 * Dit bestand "weet" niets van tokens, embeddings of wiskunde — het krijgt
 * alleen al een resultaat van de applicatielaag en drukt dat netjes af.
 *
 * WAAROM APART? Zo blijft de berekeningen-logica los van de presentatie.
 * Je kunt de output aanpassen zonder de pipeline aan te raken, en de pipeline
 * testen zonder console-output.
 */

/**
 * Drukt het pipelineresultaat netjes af naar de console.
 *
 * @param {{ loss: number, tokenSequence: string[] }} result - Resultaat van de pipeline.
 */
export function printResult(result) {
    console.log("\n=======================================");
    console.log("📊 RESULTATEN");
    console.log("=======================================");
    console.log(`Tokensequentie (${result.tokenSequence.length} tokens):`, result.tokenSequence.join(" | "));
    console.log(`Cross-Entropy Loss: ${result.loss.toFixed(4)} (Laag is beter)`);
    console.log("=======================================");
}

/**
 * Tekent de loss-curve als een ASCII-grafiek: één kolom per epoch-groep,
 * hoogte evenredig met de loss (links = begin, rechts = eind). Een dalende
 * berg = het model leert. Dit is het visuele "aha-moment" van backpropagation.
 *
 * @param {number[]} history - De loss-waarden per epoch.
 * @param {number} [width=60] - Maximale breedte in kolommen.
 * @param {number} [height=10] - Hoogte van de grafiek in regels.
 */
function printLossCurve(history, width = 60, height = 10) {
    // Downsampling: groep epochs samen tot hoogstens `width` kolommen
    // (gemiddelde per groep, zodat de curve leesbaar blijft bij veel epochs).
    const bucket = Math.max(1, Math.ceil(history.length / width));
    const samples = [];
    for (let i = 0; i < history.length; i += bucket) {
        let sum = 0;
        let count = 0;
        for (let j = i; j < Math.min(i + bucket, history.length); j++) {
            sum += history[j];
            count++;
        }
        samples.push(sum / count);
    }

    const maxLoss = Math.max(...samples);
    const minLoss = Math.min(...samples);
    const range = maxLoss - minLoss || 1; // Veilig: geen deling door 0 bij vlakke curve

    // Per kolom: hoogte 1..height, genormaliseerd tussen min en max loss.
    const bars = samples.map(value =>
        Math.round(((value - minLoss) / range) * (height - 1)) + 1
    );

    console.log(`\nLoss-curve (${history.length} epochs, hoog = slecht, laag = goed):`);
    for (let row = height; row >= 1; row--) {
        const line = bars.map(barHeight => (barHeight >= row ? '█' : ' ')).join('');
        console.log(`   ${line}`);
    }
    console.log(`   epoch 1 ${'─'.repeat(Math.max(0, samples.length - 12))} epoch ${history.length}`);
    console.log(`   max: ${maxLoss.toFixed(4)}   min: ${minLoss.toFixed(4)}`);
}

/**
 * Drukt het TRAININGS-resultaat netjes af: initieel/eind/test-loss en de
 * loss-curve als ASCII-grafiek.
 *
 * @param {{ initialLoss: number, finalLoss: number, testLoss: number,
 *           testResults?: Array<{text: string, loss: number, positions: number}>,
 *           validationLoss?: number, bestEpoch?: number,
 *           bestValidationLoss?: number,
 *           lossHistory: number[] }} result -
 *          Resultaat van `trainModel` (TrainingLoop.js).
 */
export function printTrainingResult(result) {
    console.log("\n=======================================");
    console.log("🎓 TRAIN RESULTATEN");
    console.log("=======================================");
    console.log(`Initiële loss:   ${result.initialLoss.toFixed(4)} (vóór training)`);
    console.log(`Finale loss:     ${result.finalLoss.toFixed(4)} (na training)`);
    if (Number.isFinite(result.validationLoss)) {
        console.log(`Validatie-loss:   ${result.validationLoss.toFixed(4)} (ongezien corpusdeel — stijgt deze terwijl de finale daalt, dan is er sprake van overfitting)`);
    }
    if (result.bestEpoch > 0) {
        console.log(`Beste model:      epoch ${result.bestEpoch} — validatie-loss ${result.bestValidationLoss.toFixed(4)} (teruggezet via early stopping)`);
    }
    if (Array.isArray(result.testResults) && result.testResults.length > 0) {
        const gepoold = Number.isFinite(result.testLoss) ? result.testLoss.toFixed(4) : 'n.v.t.';
        console.log(`Testteksten loss: ${gepoold} (gepoold, posities-gewogen gemiddelde over ${result.testResults.length} onziene teksten)`);
        result.testResults.forEach(({ text, loss, positions }, index) => {
            const weergave = Number.isFinite(loss)
                ? `${loss.toFixed(4)} (${positions} posities)`
                : 'n.v.t. (geen bekende tokens)';
            console.log(`   ${index + 1}. "${text}" → ${weergave}`);
        });
    } else {
        console.log("Testteksten loss: n.v.t. (geen testresultaten)");
    }

    if (Array.isArray(result.lossHistory) && result.lossHistory.length > 0) {
        printLossCurve(result.lossHistory);
    }
    console.log("=======================================");
}