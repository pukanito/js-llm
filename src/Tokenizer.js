/**
 * Tokenizer.js - Verantwoordelijk voor BPE tokenisatie.
 */
class BPETokenizer {

  constructor(corpus, maxTokenSetSize) {
    this.maxTokenSetSize = maxTokenSetSize;
    console.log("🚀 Initialisatie van BPE Tokenizer...");
    this.initialTokenSet = new Set(corpus);
    console.log(`   -> Initial Vocabulary (Karakters): ${[...this.initialTokenSet].map((s) => `'${s}'`).join(', ')}`);
  }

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
    this.finalTokenSet = currentTokens;
    console.log("\n✅ Tokenizer Training Voltooid!");
  }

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