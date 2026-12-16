/**
 * BpeTokenizer.js - STAP 1 VAN DE LLM-PIPELINE: Tokenisatie met BPE.
 *
 * WAT DOET DIT BESTAND?
 * Een taalmodel "ziet" geen letters of woorden, maar *tokens* — kleine stukjes tekst.
 * Deze tokenizer leert zelf uit een corpus (een stuk tekst) welke tokens er voorkomen,
 * via BPE (Byte Pair Encoding): het meest voorkomende tokenpaar wordt samengevoegd
 * tot één nieuw token, en dit herhalen tot het gewenste vocabulaire bereikt is.
 *
 * WAAROM? Zo leert het model automatisch welke lettercombinaties belangrijk zijn,
 * zonder dat iemand hem handmatig een woordenboek hoeft te geven.
 *
 * DOMEIN-ROL: dit is een kern-algoritme van het tokenizer-domein.
 * De output (het vocabulaire) wordt verpakt in een `Vocabulary`-object,
 * zodat andere lagen niet met ruwe arrays werken.
 *
 * THEORIE: zie docs/GLOSSARY.md ("BPE", "Tokenisatie", "Vocabulaire") en docs/LLM_Theory.md.
 */
import { Vocabulary } from './Vocabulary.js';

/**
 * GREEDY LONGEST-MATCH TOKENISATIE — STAP 1 VAN DE PIPELINE (pure kernel).
 *
 * Van links naar rechts wordt steeds de *langste* token gekozen die vooraan in
 * de resterende tekst past. Onbekende blokken (bijv. tekst buiten het corpus)
 * komen als één token binnen.
 *
 * WAAROM EEN STANDALONE FUNCTIE? Het algoritme heeft géén tokenizer-state
 * nodig — alleen een tokenlijst en tekst. Zo kan de pipeline
 * (application/TrainingPipeline.js) tokeniseren met een *geladen* vocabulaire
 * (uit JSON, via ModelRepository), zonder dat er een getrainde
 * BPETokenizer-instance voor nodig is. De methode `tokenizeText()` van de
 * class is een dunne wrapper om deze functie.
 *
 * @param {string[]} tokens - De tokenlijst (vocabulaire) om uit te kiezen.
 * @param {string} text - De in te tokenen tekst.
 * @returns {string[]} De tokensequentie, bijv. ['De', 'blauwe', 'bal', ...].
 */
export function greedyLongestMatch(tokens, text) {
  let remainingText = text;
  const tokenSequence = [];

  while (remainingText.length > 0) {
    let bestMatchToken = '';
    let longestLength = 0;
    for (const token of tokens) {
      if (remainingText.startsWith(token)) {
        const currentLength = token.length;
        if (currentLength > longestLength) {
          longestLength = currentLength;
          bestMatchToken = token;
        }
      }
    }
    if (bestMatchToken.length === 0 && remainingText.length > 0) {
      const unknownChunk = remainingText;
      tokenSequence.push(unknownChunk);
      remainingText = ''; // Stop na het verwerken van dit onbekende blok
    } else if (bestMatchToken) {
      tokenSequence.push(bestMatchToken);
      remainingText = remainingText.substring(bestMatchToken.length);
    } else {
      break;
    }
  }
  console.log(`   -> Token sequence: ${[...tokenSequence].map((s) => `'${s}'`).join(', ')} [${tokenSequence.length}]`);
  return tokenSequence;
}

class BPETokenizer {

  constructor(corpus, maxTokenSetSize) {
    this.maxTokenSetSize = maxTokenSetSize;
    this.initialTokenSet = new Set(corpus);
    this.vocabulary = null;
  }

  /**
   * Tokeniseert nieuwe tekst met de (na het trainen) geleerde tokenlijst.
   * Dunne wrapper om de module-functie `greedyLongestMatch` (boven deze class),
   * zodat óók de pipeline — met een uit JSON geladen vocabulaire — dezelfde
   * tokenisatie kan gebruiken.
   *
   * @param {string[]} tokens - De tokenlijst (vocabulaire) om uit te kiezen.
   * @param {string} text - De in te tokenen tekst.
   * @returns {string[]} De tokensequentie, bijv. ['De', 'blauwe', 'bal', ...].
   */
  tokenizeText(tokens, text) {
    return greedyLongestMatch(tokens, text);
  }

  /**
   * TRAINING VAN DE BPE-TOKENIZER.
   *
   * Herhaaldelijk: tel in het corpus hoe vaak elk *tokenpaar* naast elkaar voorkomt,
   * voeg het meest frequente paar samen tot één nieuw token, en ga door totdat
   * het vocabulaire `maxTokenSetSize` bereikt of er geen nuttige paren meer zijn.
   *
   * NA AFRONDING staat het eindresultaat in `this.vocabulary` (een `Vocabulary`-object;
   * gebruik daarvoor `getTokenIndex()` / `hasToken()` — die zijn Map-achtig).
   *
   * @param {string} corpus - De trainingstekst.
   * @param {number} minimalMaxCount - Stop als het beste paar minder vaak voorkomt.
   */
  train(corpus, minimalMaxCount = 1) {
    let currentTokens = [...this.initialTokenSet];
    console.log("\n--- Starten met BPE Merging Process ---");
    while (currentTokens.length < this.maxTokenSetSize) {
      console.log(`\n[Pass: Huidig Vocabulaire Grootte: ${currentTokens.length}`);
      const pairCounts = this.countPairs(this.tokenizeText(currentTokens, corpus));
      if (Object.keys(pairCounts).length === 0) {
        console.log("Geen paren gevonden. Stop.");
        break;
      }
      let bestPair = null;
      let maxCount = -1;
      for (const pair in pairCounts) {
        if (pairCounts[pair] > maxCount) {
          maxCount = pairCounts[pair];
          bestPair = pair;
        }
      }
      if (!bestPair || maxCount <= minimalMaxCount) {
        console.log("Geen relevante paren meer gevonden. Stop.");
        break;
      }
      currentTokens.push(bestPair);
      console.log(`   => Merge: "${bestPair}" (Frequentie: ${maxCount})`);
      console.log(`   => Tokens: ${[...currentTokens].map((s) => `'${s}'`).join(', ')}`);
    }
    this.vocabulary = new Vocabulary(currentTokens);
    console.log("\n✅ Tokenizer Training Voltooid!");
  }

  /**
   * Geeft de vocabulaire-index van een token, of -1 als het onbekend is.
   *
   * VEILIGHEID: -1 is het legitieme antwoord voor een ONBEKEND token in een
   * getraind vocabulaire. Maar als de tokenizer NOG NIET getraind is, gooit
   * deze methode een Error: "niet gevonden" is dan verwarrend, want het
   * vocabulaire bestaat simpelweg nog niet. Roep eerst `train()` aan.
   *
   * @param {string} token - Het token waar de voor naar gezocht wordt.
   * @returns {number} De positie in het vocabulaire, of -1 als het onbekend is.
   * @throws {Error} Als de tokenizer nog niet getraind is.
   */
  getTokenIndex(token) {
    return this.getVocabulary().indexOf(token);
  }

  /**
   * Controleer of een token in het (geleerde) vocabulaire zit.
   *
   * Zelfde veiligheid als `getTokenIndex()`: false betekent "onbekend token
   * in een getraind vocabulaire"; bij een niet-getrainde tokenizer wordt een
   * Error gegooid (zie `getVocabulary()`).
   *
   * @param {string} token - Het te controleren token.
   * @returns {boolean} true als het token bekend is.
   * @throws {Error} Als de tokenizer nog niet getraind is.
   */
  hasToken(token) {
    return this.getVocabulary().has(token);
  }

  /**
   * Geeft het (geleerde) vocabulaire als domeinobject terug.
   *
   * NA `train()` bestaat het vocabulaire altijd. Is de tokenizer (nog) niet
   * getraind, dan gooit deze methode een Error: een niet-getrainde tokenizer
   * gebruiken is een programmeerfout (roep eerst `train()` aan), en
   * faalt-fast met een duidelijke boodschap is beter dan stilzwijgend
   * `null` teruggeven.
   *
   * @returns {Vocabulary} Het geleerde vocabulaire.
   * @throws {Error} Als de tokenizer nog niet getraind is.
   */
  getVocabulary() {
    if (!this.vocabulary) {
      throw new Error("Tokenizer is nog niet getraind: roep eerst train() aan.");
    }
    return this.vocabulary;
  }

  /**
   * Telt hoe vaak elk *aangrenzend tokenpaar* in een tokenreeks voorkomt.
   * Dit is de teller achter de BPE-beslissing: het paar met de hoogste telling
   * wordt als eerst samengevoegd.
   * @param {string[]} tokens - De tokenreeks (bijv. de hele corpus als tokens).
   * @returns {Object} Een object { 'paar': aantal }, bijv. { 'th': 42, 'he': 17 }.
   */
  countPairs(tokens) {
    const pairCounts = {};
    let currentTokens = tokens;
    for (let i = 0; i < currentTokens.length - 1; i++) {
      const token1 = currentTokens[i];
      const token2 = currentTokens[i+1];
      const pair = token1 + token2;
      if (!pairCounts[pair]) {
        pairCounts[pair] = 0;
      }
      pairCounts[pair]++;
    }
    return pairCounts;
  }
}

export { BPETokenizer };