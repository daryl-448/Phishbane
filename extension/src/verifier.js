// The brand verifier's two questions, asked as antiphish/verifier.py asks them, of MediaPipe Decision Maker on
// EmbeddingGemma 2 Text 270M: p_brand, whether the page presents itself as the brand it names, and p_signin, whether
// it asks for a sign-in, whatever brand it names.
//
// The bundle holds a usage logger that POSTs metrics to https://odml.pa.googleapis.com/v1/log every 60 s and on
// close, whatever the options. Run this only where the network is closed to it: an extension page whose CSP sets
// connect-src 'self', or a test page whose browser aborts every request off 127.0.0.1. The bundle also notes that a
// .litertlm with external weights, as this model is, runs only on WebGPU on the web, so delegate 'CPU' fails.

import { DecisionMaker, FilesetResolver } from '../node_modules/@mediapipe/tasks-decision/decision_bundle.mjs';

export const TEXT_CHARS = 1000;
export const MAX_NUM_TOKENS = 512;
export const OTHER = "A different company or the site's own business.";
export const SIGNIN = 'The page asks the visitor to sign in or enter a password.';

/** verifier._context: the title, and the text cut at TEXT_CHARS code points, as Python slices a str. */
export function context(title, text) {
  const cps = Array.from(text);
  return `Title: ${title}\nText: ${cps.length > TEXT_CHARS ? cps.slice(0, TEXT_CHARS).join('') : text}`;
}

/** The brand choice's criterion, from the brand table's name and description. */
export function brandCriterion(name, description) {
  return description ? `${name}: ${description}.` : `${name}.`;
}

export class Verifier {
  /** wasmBase: the directory of the package's wasm/ files; model: the .litertlm URL; delegate: 'GPU' (WebGPU). */
  static async create({ wasmBase, model, delegate = 'GPU' }) {
    const fileset = await FilesetResolver.forDecisionTasks(wasmBase);
    const maker = await DecisionMaker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: model, delegate },
      maxNumTokens: MAX_NUM_TOKENS,
    });
    return new Verifier(maker);
  }

  constructor(maker) {
    this.maker = maker;
    this.questions = new Map();
    this.signin = { condition: SIGNIN, normalizePrior: false };
  }

  /** Probability that the page is the brand rather than another company or the site's own business. */
  async pBrand(title, text, name, description) {
    const criterion = brandCriterion(name, description);
    let question = this.questions.get(criterion);
    if (!question) {
      question = { criteria: { brand: criterion, other: OTHER }, normalizePrior: true };
      this.questions.set(criterion, question);
    }
    return (await this.maker.evaluateChoice(context(title, text), question)).probabilities.brand;
  }

  /** Probability that the page asks the visitor to sign in or enter a password. */
  async pSignin(title, text) {
    return (await this.maker.evaluateBoolean(context(title, text), this.signin)).probabilityTrue;
  }

  close() {
    this.maker.close();
  }
}
