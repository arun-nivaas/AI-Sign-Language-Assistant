// Smoke test on a fresh Chrome profile. Only the test entry point is allowed.
const {spawn}=require('node:child_process');
const fs=require('node:fs'), path=require('node:path'), os=require('node:os');
const assert=require('node:assert/strict');
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const profile=fs.mkdtempSync(path.join(os.tmpdir(),'isl-chrome-'));
const server=spawn('.venv/bin/python',['-m','streamlit','run','tests/preview_fixture.py','--server.port=8594','--server.address=127.0.0.1'],{stdio:['ignore','ignore','inherit']});
const chrome=spawn('google-chrome',['--headless','--no-first-run','--disable-background-networking','--disable-sync','--disable-gpu','--disable-background-timer-throttling','--disable-renderer-backgrounding','--use-fake-device-for-media-stream','--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1','--user-data-dir='+profile,'--remote-debugging-pipe','about:blank'],{stdio:['ignore','ignore','inherit','pipe','pipe']});
let count=0, pending=new Map(), queue='',sessionId;
chrome.stdio[4].on('data',buf=>{
  queue+=buf.toString();
  for(let end;(end=queue.indexOf('\0'))>=0;){
    const msg=JSON.parse(queue.slice(0,end)); queue=queue.slice(end+1);
    if(pending.has(msg.id)){pending.get(msg.id)(msg);pending.delete(msg.id);}
  }
});
function send(method,params={}){
  return new Promise((resolve,reject)=>{
    let id=++count;
    let timer=setTimeout(()=>reject(Error('CDP timeout '+method)),5000);
    pending.set(id,msg=>{clearTimeout(timer);if(msg.error)reject(Error(msg.error.message));else resolve(msg.result);});
    chrome.stdio[3].write(JSON.stringify({method,params,id,sessionId})+'\0');
  });
}
async function js(expression){
  const r=await send('Runtime.evaluate',{expression,returnByValue:true});
  if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);
  return r.result.value;
}
async function until(expr, timeout=15000){
  const end=Date.now()+timeout;
  while(Date.now()<end){if(await js(expr))return;await wait(150);}
  throw Error('Timeout '+expr+' '+await js("document.body?.innerText.slice(0,800)"));
}
async function click(label){
  const target='Array.from(document.querySelectorAll("button")).find(e=>e.innerText.trim()==='+JSON.stringify(label)+')';
  await until('!!'+target);
  await send("Runtime.evaluate",{expression:target+'.click()',userGesture:true});
}
async function run(){
  const {targetId}=await send('Target.createTarget',{url:'about:blank'});
  ({sessionId}=await send('Target.attachToTarget',{targetId,flatten:true}));
  for(let i=0;i<50;i++){
    if(server.exitCode!==null)throw Error('Fixture failed to start');
    try{if((await fetch('http://127.0.0.1:8594/_stcore/health')).ok)break;}catch{}
    await wait(200);
  }
  await send('Page.bringToFront'); await send('Page.navigate',{url:'http://127.0.0.1:8594'});
  await until('document.body?.innerText.includes("TEST ONLY")');
  const img='document.querySelector(\'img[alt="Local camera preview"]\')';
  await until('document.body?.innerText.includes("Enable camera")',60000);
  assert.equal(await js('!!'+img),false);
  assert.equal(await js('document.querySelector("h1").innerText.trim()'), 'AI Sign Language Assistant');
  assert.doesNotMatch(await js('document.body.innerText'), /Sign guide|Public replay|Conversation|Supported signs|Camera number/i);
  await click("Enable camera");
  await until(img+'?.naturalWidth>0');
  await js(`window.voiceEvents = [];
    for(const event of ['play','ended']){
      document.addEventListener(event,e=>{
        if(e.target.tagName==='AUDIO')voiceEvents.push([
          event, e.target.currentTime,
          getComputedStyle(document.querySelector('.st-key-preview h1') || document.body).color,
          e.target.getClientRects().length
        ]);
      },true)
    }`);
  const frames=new Set(),seen=new Set();
  for(let i=0;i<65;i++){
    const value=await js('['+img+'?.src.slice(3200,3400),document.body?.innerText.includes("Reading sign"), document.body?.innerText.includes("Recognised"),!!Array.from(document.querySelectorAll("h1")).find(e=>e.innerText.trim()==="Hello")]');
    if(value[0])frames.add(value[0]);
    value.slice(1).forEach((v,k)=>{if(v)seen.add(['tracking','recognised','Hello'][k]);});

    await wait(120);
  }
  console.log('Public fixture only. Distinct image samples',frames.size,'states',Array.from(seen));
  const events=await js("voiceEvents");
  assert.ok(events.some(([name,time])=>name==="ended" && time>0));
  assert.equal(events[0][2],"rgb(8, 116, 67)");
  assert.equal(events[0][0],"play");
  assert.ok(events.every(([name],i)=>!i || name!==events[i-1][0]));
  assert.ok(events.every(event=>event[3]===0), "Audio player must stay hidden");
  console.log("PASS: green recognition and automatic speech without visible controls.");
  assert.ok(frames.size>10);
  assert.ok(seen.has('tracking') && seen.has('Hello'));
  await js('document.querySelector(".st-key-outlines input, .st-key-outlines [role=switch], .st-key-outlines button").click()');
  await until(img+'?.naturalWidth>0 && document.body.innerText.includes("Outlines on")');
  await click('Stop camera');
  await until('!'+img+' && document.body?.innerText.includes("Camera off")');
  await js('document.querySelector(".st-key-voice input").click()');
  await until('!document.querySelector(".st-key-voice input").checked');
  await js('voiceEvents.length=0');
  await click("Enable camera");
  await until(img+'?.naturalWidth>0 && document.body.innerText.includes("Recognised")');
  await wait(400);
  assert.equal(await js('!!document.querySelector("audio") || voiceEvents.length>0'),false);
  console.log("PASS: muted recognition.");
  await click('Stop camera');
  await until('!'+img+' && document.body?.innerText.includes("Camera off")');
  console.log('PASS: initial camera off, moving preview, automatic Hello, outline toggle, stop, restart and removal.');
}
run().catch(e=>{console.error(e);process.exitCode=1;}).finally(async()=>{
  server.kill('SIGTERM');chrome.kill('SIGTERM');
  await wait(800); fs.rmSync(profile,{force:true,recursive:true,maxRetries:3});
});
