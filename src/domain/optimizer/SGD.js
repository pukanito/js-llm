/**
 * SGD.js - DE OPTIMIZER: de stap die het model écht laat leren.
 *
 * WAT DOET DIT BESTAND?
 * Backpropagation (Backpropagation.js) vertelt *hoe* elk getal aanpassed
 * moet worden (de gradiënt). SGD — Stochastic Gradient Descent — is het
 * update-algoritme dat die richting ook daadwerkelijk uitvoert:
 *
 *   nieuw_getal = oud_getal - learning_rate * gradiënt
 *
 * Het minteken is cruciaal: de gradiënt wijst naar WHERE de fout toeneemt,
 * dus we bewegen ons DAAR VANDAAN. De *learning rate* (lr) is de stapgrootte:
 * te hoog → het model "schiet de kant op" en de loss explodeert; te laag →
 * het leert eeuwigzaam langzaam.
 *
 * WAAROM "STOCHASTIC"? De ideale gradient descent gebruikt de HELTE
 * gradiënt (over álle data). SGD neemt per stap een (klein) stukje data —
 * mini-batches. In TrainingLoop.js zijn beide modi beschikbaar via de
 * `batchSize`-parameter: 0 = full-batch (één update per epoch, dit was de
 * oorspronkelijke modus), ≥ 1 = mini-batches (één update per batch).
 *
 * NEVENEFFECT: dit is (net als Adam.js) een module in het domein die de
 * parameters IN-PLACE aanpast. Alle andere domein-functies zijn puur
 * (zelfde input → zelfde output). Deze laag is daarmee bewust een
 * "state-mutator".
 *
 * THEORIE: zie docs/LLM_Theory.md ("Backpropagation en SGD") en
 * docs/GLOSSARY.md onder "SGD" en "Learning rate".
 */

/**
 * Pas een matrix van parameters (bijv. de gewichten W) met één SGD-stap aan.
 *
 * ELK element: W[i][j] ← W[i][j] - learningRate * dW[i][j].
 * De aanpassing gebeurt IN-PLACE (de array zelf wordt gewijzigd).
 *
 * @param {number[][]} matrix - De parametermatrix die aangepast wordt [m × n].
 * @param {number[][]} gradient - De bijbehorende gradiënt [m × n].
 * @param {number} learningRate - De stapgrootte (> 0).
 * @returns {boolean} true als de update gelukt is, false bij dimensie-mismatch.
 */
export function sgdUpdateMatrix(matrix, gradient, learningRate) {
    if (matrix.length !== gradient.length) {
        console.error("Fout: matrix en gradient hebben verschillende rij-lengtes.");
        return false;
    }

    for (let i = 0; i < matrix.length; i++) {
        if (matrix[i].length !== gradient[i].length) {
            console.error(`Fout: rij ${i} van matrix en gradient matchen niet.`);
            return false;
        }
        for (let j = 0; j < matrix[i].length; j++) {
            matrix[i][j] -= learningRate * gradient[i][j];
        }
    }
    return true;
}

/**
 * Pas een vector van parameters (bijv. de bias b of één embedding) aan.
 *
 * ELK element: v[k] ← v[k] - learningRate * gradient[k].
 * De aanpassing gebeurt IN-PLACE.
 *
 * @param {number[]} vector - De parameter-vector die aangepast wordt.
 * @param {number[]} gradient - De bijbehorende gradiënt (zelfde lengte).
 * @param {number} learningRate - De stapgrootte (> 0).
 * @returns {boolean} true als de update gelukt is, false bij lengte-mismatch.
 */
export function sgdUpdateVector(vector, gradient, learningRate) {
    if (vector.length !== gradient.length) {
        console.error("Fout: vector en gradient hebben verschillende lengtes.");
        return false;
    }

    for (let k = 0; k < vector.length; k++) {
        vector[k] -= learningRate * gradient[k];
    }
    return true;
}