/**
 * TransformerBlock.js - HET PRE-LN BLOCK: DE BOUWSTEEN VAN HET MODEL.
 *
 * WAT DOET DIT BESTAND?
 * Stapt C uit het roadmap voegt één niet-lineaire verborgen laag + LayerNorms toe.
 * Dit bestand zorgt de ORKESTRATIE van dat blok — de ketting van sublagen
 * waar de trainings-lus (TrainingLoop.js) en de pipeline
 * (TrainingPipeline.js) één aanroep voor krijgen:
 *
 *   x  = input (embeddings + positie-encoding, zie InputTensor.js)
 *   │
 *   ├─ ln1 = LayerNorm₁(x)                    ← schaal fixesen VÓÓR attention
 *   ├─ o   = Attention(ln1)                   ← context verzamelen (causaal)
 *   ├─ h₁  = x + o                            ← residual 1: info gaat door
 *   │
 *   ├─ ln2 = LayerNorm₂(h₁)                   ← schaal fixesen VÓÓR de MLP
 *   ├─ f   = W₂ · GELU(W₁ · ln2)              ← VERWERKEN per positie
 *   ├─ h₂  = h₁ + f                           ← residual 2: info gaat door
 *   │
 *   └─ h₂ → (head: LLMModel → logits → softmax)
 *
 * WAAROM "PRE-LN"? De LayerNorm staat VÓÓR elke sublaag, zodat beide
 * residual-paden (x → h₁ → h₂) een schoon identiteitspad blijven. Dat is de
 * modern-standaard ("Pre-LN transformer", Xiong et al. 2020) en maakt
 * training met Adam veel stabieler dan post-LN.
 *
 * WAAROM EEN APART BESTAND? De blok-orkestratie is pure domein-logica (geen
 * IO, geen state) en wordt op VELE plekken hergebruikt: de trainings-lus
 * (per batch), de evaluatie (testteksten), de validatie-meting en de
 * pipeline-walkthrough. Eén definitie = geen afwijkende interpretaties.
 *
 * RNG-ORDE IS DOCUMENTATIE (reproduceerbaarheid-contract):
 *   embeddings → W/b (head) → attention (Wq, Wk, Wv) → feed-forward (W₁, W₂).
 * De LayerNorm-parameters zijn deterministisch (γ=1, β=0) en kosten geen
 * rng-trekkingen (zie LayerNorm.js).
 *
 * PUUR DOMEIN: dezelfde input → dezelfde output, geen neveneffecten. De
 * foutstroom terug door dit blok staat verspreid over de kettingregel in
 * Backpropagation.js (head → FFN → LN₂ → attention → LN₁); de orkestratie
 * daarvan leeft in TrainingLoop.backwardSegment.
 *
 * THEORIE: zie docs/LLM_Theory.md ("Het transformer-blok") en
 * docs/GLOSSARY.md onder "Transformer-blok", "LayerNorm" en "Feed-forward".
 */

import { createLayerNormParams, layerNormForward } from './LayerNorm.js';
import { createAttentionWeights, attentionForward } from './Attention.js';
import { createFeedForwardWeights, feedForwardForward } from './FeedForward.js';
import { addMatrices } from '../math/Matrix.js';

/**
 * Maakt ALLE gewichten van één transformer-blok: twee LayerNorms (LN₁, LN₂),
 * de attention (Wq, Wk, Wv) en de feed-forward-laag (W₁, W₂).
 *
 * @param {number} dModel - Model-dimensie (embeddings, attention, head).
 * @param {number} dHidden - Grootte van de verborgen FFN-laag.
 * @param {function(): number} [rng=Math.random] - Generator voor de init;
 *        geef `createRng(seed)` voor reproduceerbare runs.
 * @returns {{layerNorm1: Object, layerNorm2: Object, attention: Object,
 *            feedForward: Object}} Het blok, klaar om door blockForward te
 *          gaan (of om in een artifact opgeslagen te worden).
 * @throws {RangeError} Als dModel of dHidden geen positief geheel getal is.
 */
export function createBlockParams(dModel, dHidden, rng = Math.random) {
    return {
        // Deterministisch: γ=1, β=0 — geen rng-trekkingen (zie LayerNorm.js).
        layerNorm1: createLayerNormParams(dModel),
        layerNorm2: createLayerNormParams(dModel),
        // rng-orde: attention (wq → wk → wv) eerst, dan feed-forward (w₁ → w₂).
        attention: createAttentionWeights(dModel, rng),
        feedForward: createFeedForwardWeights(dModel, dHidden, rng)
    };
}

/**
 * FORWARD PASS VAN HET HELE PRE-LN BLOCK (zie het header-schema).
 *
 * Geeft behalve de eindoutput (h₂) ook alle tussenresultaten terug die
 * (a) de backward-pass nodig heeft en (b) de educatieve walkthrough wil
 * tonen (naar waar kijkt de attention? hoeveel deed de verborgen laag?).
 *
 * @param {number[][]} X - De input-matrix [sequentie-lengte × dModel].
 * @param {Object} block - Het blok uit createBlockParams (of geladen uit een
 *        artifact — ModelRepository valideert de vormen).
 * @returns {{output: number[][]|null, ln1Out: number[][]|null,
 *            attention: number[][]|null, h1: number[][]|null,
 *            ln2Out: number[][]|null, h2: number[][]|null}}
 *          h₂ = blok-output (ingang van de head); bij fout: alle velden null.
 */
export function blockForward(X, block) {
    const fail = { output: null, ln1Out: null, attention: null, h1: null, ln2Out: null, h2: null };
    if (!Array.isArray(X) || X.length === 0 || !block) {
        return fail;
    }

    // 1. LN₁ → attention → residual (h₁ = x + o).
    const { output: ln1Out } = layerNormForward(X, block.layerNorm1);
    if (!ln1Out) return fail;
    const { output: attnOutput, attention } = attentionForward(ln1Out, block.attention);
    if (!attnOutput || !attention) return fail;
    const h1 = addMatrices(X, attnOutput);
    if (!h1) return fail;

    // 2. LN₂ → feed-forward → residual (h₂ = h₁ + f).
    const { output: ln2Out } = layerNormForward(h1, block.layerNorm2);
    if (!ln2Out) return fail;
    const { output: ffnOutput } = feedForwardForward(ln2Out, block.feedForward);
    if (!ffnOutput) return fail;
    const h2 = addMatrices(h1, ffnOutput);
    if (!h2) return fail;

    return { output: h2, ln1Out, attention, h1, ln2Out, h2 };
}
