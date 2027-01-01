const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),{pathToFileURL}=require('node:url');
const root=path.resolve(__dirname,'..'),app=path.join(root,'outputs/app'),out=path.join(root,'outputs/browser',new Date().toISOString().replace(/\D/g,''));
fs.mkdirSync(out,{recursive:true});
const log=(...args)=>{console.log(...args);fs.appendFileSync(path.join(out,'result.log'),args.join(' ')+'\n')};
async function verify(browser,channel){
 const page=await browser.newPage({viewport:{width:1440,height:1080},acceptDownloads:true});
 page.setDefaultTimeout(9000);
 const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(pathToFileURL(path.join(app,'WineQC.html')).href);
 const snap=async name=>{await page.screenshot({path:path.join(out,name+'.png'),fullPage:true});log('Screenshot',name)};
 const contains=async (id,s)=>{assert.ok((await page.innerText('#'+id)).includes(s),id+' expected '+s);log('OK',id,s)};
 const fit=async()=>{
  const size=await page.evaluate(()=>({
   viewport:innerWidth, width:document.documentElement.scrollWidth,
   dialogOverflow:document.querySelector('dialog[open]') ? document.querySelector('dialog').scrollWidth-document.querySelector('dialog').clientWidth : 0,
   outside:[...document.querySelectorAll('body *')].filter(el=>!el.closest('.scroll')&&el.getBoundingClientRect().right>innerWidth+1).slice(0,10).map(el=>el.id||el.className||el.tagName)
  }));
  log('Layout',JSON.stringify(size));
  if(size.width>size.viewport+1||size.dialogOverflow>1)await snap('overflow_'+size.viewport);
  assert.ok(size.width<=size.viewport+1,'page wider than viewport');
  assert.ok(size.dialogOverflow<=1,'dialog content too wide');
 };
 log(channel,browser.version());
 await contains('cards','52.21%');await fit();await snap('01_overview');
 await page.click('#e10');await contains('cards','51.33%');await contains('modelNote','50%');
 await page.click('#next');await contains('count','11–20');
 const [dl]=await Promise.all([page.waitForEvent('download'),page.click('#save')]);
 const exportPath=path.join(out,'review.csv');await dl.saveAs(exportPath);
 const lines=fs.readFileSync(exportPath,'utf8').trim().split(/\r?\n/);
 assert.equal(lines.length,83);assert.ok(lines.slice(1).every(s=>s.includes(',1,E10_XGB_LR_blend,')));
 log('OK export 82 rows');
 await page.locator('#pct').fill('50');await contains('cards','136');await snap('02_fusion');
 await page.click('#single');await page.click('#form button');await contains('singleResult','E10');await snap('03_single');
 await page.locator('#fields input').nth(8).fill('15');await page.click('#form button');await contains('singleResult','请检查');await page.click('#close');
 await page.click('#monitor');await contains('table','氯化物');await snap('04_drift');
 await page.setInputFiles('#file',path.join(app,'template.csv'));
 await page.waitForFunction(()=>document.getElementById('source').textContent==='template.csv');
 await contains('cards','需要真实评分');assert.ok(await page.locator('#filter option[value=miss]').isDisabled());
 await page.setInputFiles('#file',{name:'invalid.csv',mimeType:'text/csv',buffer:Buffer.from('a,b\n1,2')});
 await page.waitForFunction(()=>document.getElementById('error').textContent.length>0);
 await contains('error','缺少列');await contains('source','template.csv');await snap('05_invalid');
 await page.setInputFiles('#file',path.join(app,'red_demo.csv'));
 await page.waitForFunction(()=>document.getElementById('source').textContent==='red_demo.csv');
 await contains('cards','136');
 await page.click('#demo');await page.selectOption('#filter','miss');await contains('count','54');
 for(const width of [820,768,360,320,390]){
  await page.setViewportSize({width,height:844});await fit();
 }
 await snap('06_mobile');
 await page.click('#monitor');await fit();await page.click('#queue');
 await page.click('#single');await page.click('#form button');await contains('singleResult','E6');await fit();
 await snap('07_mobile_single');
 assert.deepEqual(errors,[]);log('PASS');
}
(async()=>{
 log('Directory',out);
 for(const channel of ['msedge','chrome']){
  let browser;
  try{
   browser=await chromium.launch({channel,headless:true,chromiumSandbox:true,timeout:20000});
   await verify(browser,channel);return;
  }catch(e){log('ERROR',channel,String(e).slice(0,1000));if(browser)break}
  finally{if(browser)await browser.close()}
 }
 log('FAILED');process.exitCode=1;
})().catch(e=>{log('FAILED',e.message);process.exitCode=1});
