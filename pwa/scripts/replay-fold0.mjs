// Replay saved test logits only. This does not run image preprocessing or ONNX.
import { readFileSync } from 'node:fs';
import { chromium } from '@playwright/test';
import { createServer } from 'vite';

const csv = readFileSync('../paper_package/fold0_release/aptos_results/predictions/Student_KD_fold0_APTOS_test_f0.csv', 'utf8');
const [header, ...lines] = csv.trim().split(/\r?\n/);
const fields = header.split(',');
const rows = lines.map(line => {
  const values = line.split(',');
  const number = key => Number(values[fields.indexOf(key)]);
  return { logits: Array.from({ length: 5 }, (_, i) => number('logit' + i)),
    grade: number('predicted_grade'), referral: number('referral_flag') };
});
const server = await createServer({ appType: 'custom', configFile: false, envFile: false, server: { host: '127.0.0.1', port: 4198, strictPort: true } });
try {
  server.middlewares.use('/replay.html', (_, res) => res.end('<html></html>'));
  await server.listen();
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    await page.goto('http://127.0.0.1:4198/replay.html');
    const result = await page.evaluate(async data => {
      const { softmaxWithTemperature, evaluateTriageFromProbs } = await import('/src/ml/onnxRunner.ts');
      const { normalizeMetadata } = await import('/src/ml/types.ts');
      const meta = normalizeMetadata(await (await fetch('/models/model_metadata.json')).json());
      let grades = 0, referrals = 0;
      for (const row of data) {
        const probs = softmaxWithTemperature(row.logits, meta.temperature);
        const prediction = evaluateTriageFromProbs(probs, meta.referable_threshold);
        grades += Number(prediction.predGrade === row.grade);
        referrals += Number(Number(prediction.isReferable) === row.referral);
      }
      return { rows: data.length, grades, referrals };
    }, rows);
    console.log(result);
    if (result.rows !== 733 || result.grades !== result.rows || result.referrals !== result.rows) process.exitCode = 1;
  } finally { await browser.close(); }
} finally { await server.close(); }
