import fs from 'node:fs';
import { parseModel, infer, decodeFloats, argmax } from './model.js';

const read = (p) => JSON.parse(fs.readFileSync(new URL(p, import.meta.url)));
const model = parseModel(read('./model.json'));
const golden = read('./golden.json');

let maxDiff = 0;
let agree = 0;
for (const sample of golden.samples) {
  const probs = infer(model, decodeFloats(sample.image));
  const expected = decodeFloats(sample.probs);
  for (let c = 0; c < probs.length; c++) {
    maxDiff = Math.max(maxDiff, Math.abs(probs[c] - expected[c]));
  }
  if (argmax(probs) === argmax(expected)) agree++;
}

console.log(`samples ${golden.samples.length}  max |dp| ${maxDiff.toExponential(2)}  argmax ${agree}/${golden.samples.length}`);
if (agree !== golden.samples.length || maxDiff > 2e-3) {
  console.error('parity FAILED');
  process.exit(1);
}
console.log('parity OK');
