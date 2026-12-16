/**
 * Vocabulary.js - HET DOMEINOBJECT VOOR HET "WOORDENBOEK" VAN HET MODEL.
 *
 * WAT DOET DIT BESTAND?
 * Een vocabulaire is de volledige lijst tokens die het model kent — het
 * "woordenboek" tussen tekst en getallen. Dit bestand kapselt die lijst op
 * in een object met een veilige API, zodat andere bestanden niet meer met
 * ruwe arrays en `indexOf`/-`get`-fouten werken.
 *
 * WAAROM EEN DOMEINOBJECT? In DDD-termen: het vocabulaire is een kern-concept
 * van het tokenizer-domein. Door het te kapselen blijft de code leesbaar en
 * blijven foute aanroepen (zoals `.get()` op een array) voorkomen.
 *
 * THEORIE: zie GLOSSARY.md onder "Vocabulaire" en "Token".
 */
export class Vocabulary {
    /**
     * @param {string[]} tokens - De lijst van tokens, in volgorde van grootte.
     */
    constructor(tokens = []) {
        if (!Array.isArray(tokens)) {
            throw new TypeError("Vocabulaire moet een array van tokens zijn.");
        }
        this.tokens = [...tokens];
    }

    /**
     * Geeft de positie (index) van een token in het vocabulaire.
     *
     * @param {string} token - Het te zoeken token.
     * @returns {number} De index, of -1 als het token onbekend is.
     */
    indexOf(token) {
        return this.tokens.indexOf(token);
    }

    /**
     * Controleert of een token in het vocabulaire voorkomt.
     *
     * @param {string} token - Het te controleren token.
     * @returns {boolean} true als het token bekend is.
     */
    has(token) {
        return this.tokens.includes(token);
    }

    /**
     * Geeft het aantal tokens in het vocabulaire.
     *
     * @returns {number} De vocabulairegrootte.
     */
    get size() {
        return this.tokens.length;
    }

    /**
     * Geeft een kopie van de ruwe tokenlijst (voor initialisatie van embeddings).
     *
     * @returns {string[]} Kopie van de tokens.
     */
    toArray() {
        return [...this.tokens];
    }
}