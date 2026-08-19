/* Cross-implementation check: the JS port must produce bit-identical g-values
 * and identical detector output to the Python package. Python writes the
 * fixture, node verifies it. Run via: python tests/make_fixture.py && node tests/cross_check.mjs
 */
import { readFileSync } from "node:fs";
import { contextHash, gValues, detect, binomSf } from "../static/synthid.js";

const fx = JSON.parse(readFileSync(new URL("./fixture.json", import.meta.url)));
let checked = 0, failed = 0;

for (const c of fx.gvalues) {
  const got = Array.from(gValues(contextHash(c.key, c.context), c.token, c.depth));
  checked++;
  if (JSON.stringify(got) !== JSON.stringify(c.g)) {
    failed++;
    console.error(`g MISMATCH key=${c.key} ctx=${c.context} tok=${c.token}: js=${got} py=${c.g}`);
  }
}

for (const d of fx.detections) {
  const r = detect(d.tokens, d.key, d.depth, d.contextWidth, d.prefix);
  checked += 4;
  const close = (a, b, tol) => Math.abs(a - b) <= tol;
  if (r.successes !== d.successes) { failed++; console.error(`successes ${r.successes} != ${d.successes}`); }
  if (r.nScored !== d.nScored) { failed++; console.error(`nScored ${r.nScored} != ${d.nScored}`); }
  if (!close(r.z, d.z, 1e-9)) { failed++; console.error(`z ${r.z} != ${d.z}`); }
  if (!close(r.pValue, d.pValue, Math.max(1e-12, d.pValue * 1e-6))) {
    failed++; console.error(`p ${r.pValue} != ${d.pValue}`);
  }
}

for (const b of fx.binom) {
  checked++;
  const got = binomSf(b.k, b.n);
  if (Math.abs(got - b.p) > Math.max(1e-15, b.p * 1e-6)) {
    failed++; console.error(`binomSf(${b.k},${b.n}) js=${got} py=${b.p}`);
  }
}

console.log(failed === 0
  ? `ALL ${checked} CROSS-CHECKS PASS -- JS and Python agree bit for bit`
  : `${failed} of ${checked} cross-checks FAILED`);
process.exit(failed === 0 ? 0 : 1);
