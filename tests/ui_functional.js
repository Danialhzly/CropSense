// In-app functional tests for CropSense (Playwright). Start the app first:
//   streamlit run app.py --server.port 8599
// then run:  node tests/ui_functional.js   (needs: npm install playwright)
const {chromium}=require('playwright');const fs=require('fs');
const URL='http://localhost:8599/';
const LIM={N:[0,140,1],P:[5,145,1],K:[5,205,1],temperature:[8,44,0.1],humidity:[14,100,0.1],ph:[3.5,10,0.1],rainfall:[20,300,1]};
const KEYS=['N','P','K','temperature','humidity','ph','rainfall'];
// one input per confidence band, found by tests/functional_backend.py
const conf={high:{N:70,P:92,K:110,temperature:23.3,humidity:86.4,ph:6.4,rainfall:97},
  moderate:{N:20,P:36,K:28,temperature:25.9,humidity:68.1,ph:7.0,rainfall:73},
  low:{N:61,P:101,K:128,temperature:23.2,humidity:87.5,ph:6.3,rainfall:100}};
const R={};
async function vals(p){return (await p.locator('[data-testid="stSliderThumbValue"]').allInnerTexts()).map(Number);}
async function setAll(p,v,offset=0){const sl=p.getByRole('slider');
 for(let i=0;i<7;i++){const k=KEYS[i];const [lo,hi,st]=LIM[k];const n=Math.round((v[k]-lo)/st);
  const s=sl.nth(i+offset);await s.focus();await p.keyboard.press('Home');
  for(let j=0;j<n;j++) await p.keyboard.press('ArrowRight');}
 await p.waitForTimeout(800);}
(async()=>{const b=await chromium.launch();const p=await b.newPage({viewport:{width:1400,height:1000}});
 const errs=[];p.on('pageerror',e=>errs.push(e.message));
 // 1. navigation
 R.nav=[];
 for(const n of ['home','single','check','batch','performance','about','xyz']){await p.goto(URL+'?nav='+n);await p.waitForTimeout(5000);
  const t=await p.locator('body').innerText();const active=(await p.locator('.topnav-links a.active').allInnerTexts()).join();
  R.nav.push({nav:n,active,error:/Traceback|Exception/.test(t)});}
 // 2. slider limits on Predict
 await p.goto(URL+'?nav=single');await p.waitForTimeout(6000);
 const sl=p.getByRole('slider');R.sliders=[];
 R.text_inputs_on_predict=await p.locator('input[type=text], input[type=number], textarea').count();
 for(let i=0;i<7;i++){const s=sl.nth(i);await s.focus();await p.keyboard.press('End');await p.waitForTimeout(300);
  for(let j=0;j<5;j++) await p.keyboard.press('ArrowRight');await p.waitForTimeout(300);const mx=(await vals(p))[i];
  await p.keyboard.press('Home');for(let j=0;j<5;j++) await p.keyboard.press('ArrowLeft');await p.waitForTimeout(300);const mn=(await vals(p))[i];
  R.sliders.push({feature:KEYS[i],min_reached:mn,max_reached:mx,expected:[LIM[KEYS[i]][0],LIM[KEYS[i]][1]]});}
 // 3. confidence messages in the UI
 R.confidence=[];
 for(const band of ['high','moderate','low']){await p.goto(URL+'?nav=single');await p.waitForTimeout(6000);
  const t0=Date.now();await setAll(p,conf[band]);const got=await vals(p);
  await p.waitForTimeout(4000);
  for(let w=0;w<60 && await p.locator('[data-testid="stStatusWidget"]').count();w++) await p.waitForTimeout(500);
  await p.getByRole('button',{name:'Get recommendation'}).click();
  await p.locator('.result-crop-name').first().waitFor({timeout:40000});await p.waitForTimeout(1500);
  const alert=(await p.locator('[data-testid="stAlert"]').allInnerTexts()).join(' ').replace(/\s+/g,' ').slice(0,90);
  const kind=await p.locator('[data-testid="stAlertContentSuccess"]').count()?'green (success)':await p.locator('[data-testid="stAlertContentInfo"]').count()?'blue (info)':await p.locator('[data-testid="stAlertContentWarning"]').count()?'yellow (warning)':'?';
  const crop=(await p.locator('.result-crop-name').allInnerTexts()).join();
  R.confidence.push({band,inputs_set:got,crop,alert,kind,seconds:Math.round((Date.now()-t0)/1000)});
  }
 // 4. Check Crop: rice with pH 8.5
 await p.goto(URL+'?nav=check');await p.waitForTimeout(6000);
 const ph=p.getByRole('slider').nth(5);await ph.focus();for(let j=0;j<20;j++) await p.keyboard.press('ArrowRight');
 await p.waitForTimeout(800);await p.getByRole('button',{name:'Check my crop'}).click();await p.waitForTimeout(9000);
 const tc=await p.locator('body').innerText();
 R.check_crop={ph_set:(await vals(p))[5],risk:(tc.match(/(Low|Medium|High) risk/)||[''])[0],sulphur:/elemental sulphur to lower the pH/.test(tc),ammonium:/ammonium/i.test(tc)};
 
 // 5. Dashboard tabs
 await p.goto(URL+'?nav=performance');await p.waitForTimeout(6000);R.dashboard=[];
 for(const tab of ['Model comparison','Confusion matrix','Full metrics']){await p.getByRole('tab',{name:new RegExp(tab)}).click();await p.waitForTimeout(2000);
  R.dashboard.push({tab,error:/Traceback|Exception/.test(await p.locator('body').innerText())});}
 // 6. Batch download button
 await p.goto(URL+'?nav=batch');await p.waitForTimeout(5000);await p.locator('input[type=file]').setInputFiles(__dirname+'/batch_csv/01_valid.csv');await p.waitForTimeout(7000);
 R.batch_download=await p.getByRole('button',{name:/Download results as CSV/}).count();
 R.page_errors=errs.length;
 fs.writeFileSync(__dirname+'/../results/functional_ui.json',JSON.stringify(R,null,1));console.log(JSON.stringify(R,null,1));await b.close();})();
