/**
 * random.js - WILLEKEURIGHEID MET EEN "ZADE" (REPRODUCEERBAAR).
 *
 * WAT DOET DIT BESTAND? Levert een generator van willekeurige getallen die
 * — gegeven dezelfde *seed* (een begingetal) — altijd EXACT dezelfde rij
 * getallen oplevert. Dat heet een *pseudorcase-toevalgenerator* (PRNG).
 *
 * WAAROM? `Math.random()` is elk moment anders. Dan is training
 * niet-reproduceerbaar: dezelfde run geeft een andere loss-curve, en een
 * test die "de loss moet dalen" kan willekeurig falen. Met een vaste seed
 * is een run exact te herhalen — cruciaal voor onderwijs en tests.
 *
 * ALGORITME: mulberry32 — een kleine, snelle, goed-genoegde PRNG.
 *
 * GEBRUIK:
 *   const rng = createRng(42);
 *   rng(); // 0.6011...
 *   rng(); // 0.8417...
 *   (createRng(42) geeft opnieuw dezelfde rij)
 */

/**
 * Maakt een seeded generator van willekeurige getallen in [0, 1).
 *
 * @param {number} seed - De beginwaarde; dezelfde seed → dezelfde rij getallen.
 * @returns {function(): number} De generator: roep aan voor het volgende getal.
 */
export function createRng(seed = 42) {
    // Staat als 32-bit integer (>>> 0 forceert dat).
    let state = seed >>> 0;

    return function nextRandom() {
        state = (state + 0x6D2B79F5) | 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}