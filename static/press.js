/* The press: replays a real run, one word at a time, and shows the mechanism
 * that chose each word while it does it.
 *
 * The data in pregenerated.json is a recording of an actual generation -- every
 * candidate draw, every g-value, every match. Playback is therefore a replay,
 * not an illustration. Loading the real model is opt-in; this runs immediately.
 */

import * as viz from "./viz.js";

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export class Press {
  constructor(data, opts = {}) {
    this.data = data;
    this.depth = data.cfg.depth;
    this.pace = opts.pace ?? 1;
    this.onWord = opts.onWord ?? (() => {});
    this.onBeat = opts.onBeat ?? null;
    this.stopped = false;
    this.i = 0;
  }

  stop() { this.stopped = true; }

  /** Reveal one bracket, layer by layer, then print the word it produced. */
  async playStep(step, plateEl) {
    const d = this.depth;
    plateEl.innerHTML = viz.pressPlate(step, d);
    const svg = plateEl.firstElementChild;
    const nodes = (col) => svg.querySelectorAll(`.pp-node[data-col="${col}"]`);
    const edges = (col) => svg.querySelectorAll(`.pp-edge[data-col="${col}"]`);
    const heads = svg.querySelectorAll(".pp-head");
    const light = (col, cls) => heads[col] && heads[col].classList.add(cls);
    const T = (ms) => sleep(ms / this.pace);

    // the draws arrive
    const first = nodes(0);
    light(0, "is-active");
    this.onBeat?.("draws", 0);
    first.forEach((el, k) => setTimeout(() => el.classList.add("is-in"), k * 22 / this.pace));
    await T(60 + first.length * 22);
    light(0, "is-done");
    heads[0]?.classList.remove("is-active");
    if (this.stopped) return;

    for (let layer = 0; layer < d; layer++) {
      // the coins for this round are flipped
      light(layer + 1, "is-active");
      this.onBeat?.("flip", layer);
      nodes(layer).forEach((el) => {
        el.classList.add("is-flipping");
        el.classList.add("is-called");
      });
      await T(300);
      if (this.stopped) return;

      // the round is decided
      const winners = new Set(step.m.filter((m) => m[0] === layer).map((m) => m[3]));
      nodes(layer).forEach((el) => {
        const slot = +el.dataset.slot;
        el.classList.remove("is-flipping");
        el.classList.add(winners.has(slot) ? "is-live" : "is-out");
      });
      edges(layer).forEach((el) => {
        el.classList.add(winners.has(+el.dataset.slot) ? "is-won" : "is-live");
      });
      nodes(layer + 1).forEach((el) => el.classList.add("is-in"));
      light(layer + 1, "is-done");
      heads[layer + 1]?.classList.remove("is-active");
      this.onBeat?.("called", layer);
      await T(215);
      if (this.stopped) return;
    }

    svg.querySelectorAll(`.pp-node[data-col="${d}"]`).forEach((el) =>
      el.classList.add("is-winner", "is-in"));
    // The completed bracket is the whole point; hold it long enough to read.
    // Before this it was on screen for a fraction of each step and the plate
    // looked empty most of the time.
    await T(620);
  }

  /** Play the whole recording. Resolves when it reaches the end or is stopped. */
  async run(plateEl) {
    const { steps, wm } = this.data;
    for (; this.i < steps.length; this.i++) {
      if (this.stopped) return;
      // Nobody waits three and a half minutes to reach the end. The first words
      // are drawn at full length, because that is where the mechanism is legible
      // and it only has to be understood once; after that the press does what a
      // press does and speeds up. Touching Faster or Pause hands control over
      // for good.
      if (!this.paceHeld) this.pace = this.i < 6 ? 1 : this.i < 18 ? 2 : 4;
      const step = steps[this.i];
      await this.playStep(step, plateEl);
      if (this.stopped) return;
      this.onWord(this.i, step, wm.perToken[this.i], wm.cumZ[this.i]);
      await sleep(80 / this.pace);
    }
  }
}

export async function loadRecording(url = "static/pregenerated.json") {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`could not load the recording (${res.status})`);
  return res.json();
}
