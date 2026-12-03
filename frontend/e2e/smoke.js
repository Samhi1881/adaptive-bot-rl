const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1300, height: 900 } });
  const errs = []; p.on('pageerror', e => errs.push('pageerror ' + e.message)); p.on('console', m => { if (m.type() === 'error') errs.push('console ' + m.text()); });
  const B = 'http://localhost:3000';
  for (const [path, name] of [['/', 'overview'], ['/comparison', 'comparison'], ['/adaptive', 'adaptive'], ['/hpo', 'hpo'], ['/multi-agent', 'ma'], ['/llm', 'llm']]) {
    await p.goto(B + path); await p.waitForTimeout(2500); await p.screenshot({ path: `/tmp/e2e/shots/${name}.png` });
  }
  if (process.env.ONLY_REPORTS) { await p.goto(B + '/reports'); await p.waitForSelector('text=Run evaluation'); await p.click('text=Run evaluation'); await p.waitForSelector('table td >> text=rule_based', { timeout: 60000 }); await p.screenshot({ path: '/tmp/e2e/shots/reports.png' }); console.log('ERRORS:', JSON.stringify(errs)); await b.close(); return; }
  // training flow
  await p.goto(B + '/training'); await p.waitForSelector('text=Start training');
  await p.fill('input[type=number] >> nth=0', '6');
  await p.click('text=Start training');
  await p.waitForSelector('text=completed', { timeout: 120000 });
  await p.waitForTimeout(800); await p.screenshot({ path: '/tmp/e2e/shots/training.png' });
  // simulator flow
  await p.goto(B + '/simulator'); await p.waitForSelector('text=Start simulation');
  await p.click('text=Preview traffic'); await p.waitForTimeout(800);
  await p.click('text=Start simulation'); await p.waitForTimeout(3500); await p.screenshot({ path: '/tmp/e2e/shots/simulator.png' });
  // replay flow
  await p.goto(B + '/replay'); await p.waitForSelector('text=Run episode'); await p.click('text=Run episode'); await p.waitForSelector('text=step 1/'); await p.screenshot({ path: '/tmp/e2e/shots/replay.png' });
  // reports flow
  await p.goto(B + '/reports'); await p.waitForSelector('text=Run evaluation'); await p.click('text=Run evaluation'); await p.waitForSelector('table td >> text=rule_based', { timeout: 60000 }); await p.screenshot({ path: '/tmp/e2e/shots/reports.png' });
  console.log('ERRORS:', JSON.stringify(errs, null, 1));
  await b.close();
})().catch(e => { console.log('FAIL', e.message); process.exit(1); });
