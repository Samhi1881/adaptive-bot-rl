const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1300, height: 1000 } });
  const errs = []; p.on('pageerror', e => errs.push('pageerror ' + e.message)); p.on('console', m => { if (m.type() === 'error') errs.push('console ' + m.text()); });
  const B = 'http://localhost:3000';
  // multi-agent: train small, then rollout trained model
  await p.goto(B + '/multi-agent'); await p.waitForSelector('text=Train');
  await p.fill('input[type=number] >> nth=1', '4');           // episodes
  await p.click('button:has-text("Train")');
  await p.waitForSelector('span:has-text("completed")', { timeout: 120000 });
  await p.selectOption('select >> nth=2', { index: 0 });       // policy select: first baseline
  await p.click('text=Run episode'); await p.waitForSelector('text=Each row is one gateway', { timeout: 60000 });
  await p.screenshot({ path: '/tmp/e2e/shots/marl.png' });
  // llm
  await p.goto(B + '/llm'); await p.waitForSelector('text=Run episode'); await p.click('text=Run episode');
  await p.waitForSelector('text=Analyze this step'); await p.click('text=Analyze this step');
  await p.waitForSelector('text=Advisory suggestion', { timeout: 60000 }); await p.waitForTimeout(500);
  await p.screenshot({ path: '/tmp/e2e/shots/llm.png' });
  console.log('ERRORS:', JSON.stringify(errs, null, 1));
  await b.close();
})().catch(e => { console.log('FAIL', e.message); process.exit(1); });
