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