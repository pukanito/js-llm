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

class BPETokenizer {

  constructor(corpus, maxTokenSetSize) {
    this.maxTokenSetSize = maxTokenSetSize;
    this.initialTokenSet = new Set(corpus);
    this.vocabulary = null;
  }

  /**
   * Tokeniseert nieuwe tekst met de (na het trainen) geleerde tokenlijst.
   *
   * STRATEGIE: "greedy longest match" — van links naar rechts wordt steeds de
   * *langste* token gekozen die vooraan in de resterende tekst past.
   * Onbekende blokken (bijv. tekst buiten het corpus) komen als één token binnen.
   *
   * @param {string[]} tokens - De tokenlijst (vocabulaire) om uit te kiezen.
   * @param {string} text - De in te tokenen tekst.
   * @returns {string[]} De tokensequentie, bijv. ['De', 'blauwe', 'bal', ...].
   */
  tokenizeText(tokens, text) {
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
   * Dit is de veilige API — via het `Vocabulary`-domeinobject.
   * @param {string} token - Het token waar de voor naar gezocht wordt.
   * @returns {number} De positie in het vocabulaire, of -1.
   */
  getTokenIndex(token) {
    return this.vocabulary ? this.vocabulary.indexOf(token) : -1;
  }

  /**
   * Controleer of een token in het (geleerde) vocabulaire zit.
   * @param {string} token - Het te controleren token.
   * @returns {boolean} true als het token bekend is.
   */
  hasToken(token) {
    return this.vocabulary ? this.vocabulary.has(token) : false;
  }

  /**
   * Geeft het (geleerde) vocabulaire als domeinobject terug.
   * @returns {Vocabulary} Het vocabulary, of null als er nog niet getraind is.
   */
  getVocabulary() {
    return this.vocabulary || null;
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