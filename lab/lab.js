'use strict';
const element = id => document.getElementById(id);
const set = (id,value) => { element(id).textContent = value; };
const fmt = number => number.toLocaleString('en-US',{maximumFractionDigits:2});
const offline = location.protocol === 'file:';
const buttons = Array.from(document.querySelectorAll('[data-size]'));
const labels = {L0:'Boot instructions',L1:'State snapshot',D:'File update',H:'Conversation',L3:'Temporary evidence'};
const descriptions = {
  vllm_paged:'Only full 128-token pages can be reused. The last prompt token must run again.',
  openai:'Reuse starts at 1,024 matching tokens and grows in steps of 128.',
  gemini:'This simulation has a 1,024-token minimum and 64-token pages.',
  anthropic:'Up to four markers protect persistent blocks. A matching earlier marker can be reused.'
};
let budget = 240;
let paused = false;
let position = 2;
let rows = [];
let request = 0;
let seamRequest = 0;

async function getJSON(path, options) {
  const response = await fetch(path,options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error ?? 'Request failed with HTTP ' + response.status);
  return result;
}

function bar(name,arm,max) {
  const count = element(name+'-count');
  const hits = document.createElement('b');
  hits.textContent = fmt(arm.hit);
  count.replaceChildren(hits,' / '+fmt(arm.tokens)+' reused');
  const track = element(name+'-rail');
  track.replaceChildren();
  const wide = track.getBoundingClientRect().width;
  let start = 0;
  arm.layout.forEach(([tier,key,tokens,dead],i) => {
    const block = document.createElement('button');
    block.type = 'button';
    const cached = Math.max(0,Math.min(tokens,arm.hit-start));
    const fraction = (100*cached/tokens) + '%';
    const marker = arm.markers.includes(i);
    const nameTag = tier==='H' ? 'Turn ' + (Number(key.split(':')[1])+1) : key;
    const label = nameTag + ' · ' + labels[tier] + (dead ? ' (superseded)' : '') +
      ' · ' + fmt(cached)+' of '+fmt(tokens)+' reused' + (marker ? ' · Cache marker' : '');
    const stripe = dead ? 'repeating-linear-gradient(-55deg,transparent 0 4px,#544d3c66 4px 5px),' : '';
    block.style.setProperty('--fill',stripe+'linear-gradient(90deg,var(--hit) '+fraction+',var(--new) '+fraction+')');
    block.style.width = (100*tokens/max)+'%';
    block.classList.toggle('marked',marker);
    block.setAttribute('aria-label',label);
    block.title = label;
    const show = () => {
      document.querySelectorAll('.rail .active').forEach(b => b.classList.remove('active'));
      block.classList.add('active');
      set('inspector',label);
    };
    block.addEventListener('click',show);
    block.addEventListener('focus',show);
    block.addEventListener('pointerenter',show);
    const span = document.createElement('span');
    const fullLabel = tier === 'L0' ? 'Boot instructions' : nameTag;
    const width = wide*tokens/max;
    const short = dead ? 'Old' : ({L0:'Boot',L1:'File',D:'File',H:'Chat',L3:'Code'})[tier];
    span.textContent = width>fullLabel.length*7.6+12 ? fullLabel : (width>short.length*7+7 ? short : '');
    block.append(span);
    track.append(block);
    start += tokens;
  });
}

function evidence(row) {
  const list = element('slices');
  list.replaceChildren();
  for (const [atom,level,size] of row.slices) {
    const item = document.createElement('div');
    item.className = 'slice';
    const code = document.createElement('code');
    code.textContent = atom;
    const label = document.createElement('span');
    label.textContent = ['Signature','Contract','Body'][level]+' · LOD '+level;
    const amount = document.createElement('span');
    amount.textContent = size+' tokens';
    item.append(code,label,amount);
    list.append(item);
  }
  if (!row.slices.length) set('slices','No error triggered temporary code this turn. Try turn 03.');
  set('used',row.used+' / '+budget+' tokens · '+row.solver+' solver'+
    (row.slices.length ? ' · Request is required by '+row.slices.at(-1)[0]+'.' : ''));
}

function accounting(row) {
  const {mmu:a,inplace:b} = row;
  const diff = a.hit-b.hit;
  set('difference',(diff>0 ? '+' : '')+fmt(diff));
  set('explanation',row.cold
    ? 'The 300-second cache expired. ContextMMU discarded the obsolete file without losing any available hits.'
    : descriptions[element('profile').value]);
  for (const [id,value] of [['lcp',a.lcp],['aligned',a.hit],['writes',a.writes],['dead',row.dead]]) set(id,fmt(value));
  const savings = b.bill-a.bill;
  set('billing',savings===0 ? 'Both layouts cost the same this turn.' :
    'Appending costs '+fmt(Math.abs(savings)/100)+' units '+(savings>0 ? 'less' : 'more')+' this turn.');
  const pins = a.markers.map(i=>a.layout[i][1]);
  element('markers').hidden = !pins.length;
  element('marker-key').hidden = !pins.length;
  set('markers','Markers after '+pins.join(' · '));
  set('debt',row.reason==='ttl_cold_wake'
    ? 'Cold wake after 301 seconds. The rewrite lost zero available hits. The fresh prompt still needs prefill.'
    : 'Keeping old versions has accrued '+fmt(row.rent/100)+' units. Rebuilding the live state and history costs '+
      fmt(row.rewrite/100)+' units. The arena compacts when the accumulated cost reaches that threshold.');
  set('costs','This turn costs '+fmt(a.bill/100)+' units for ContextMMU and '+fmt(b.bill/100)+
    ' in place. Both arms use the same live files, history and temporary evidence.');
}

function render() {
  const row = rows[position];
  if (!row) return;
  const left = row.mmu;
  const right = row.inplace;
  const max = Math.max(left.tokens,right.tokens);
  for (const [i,button] of Array.from(element('steps').children).entries()) {
    if (i===position) button.setAttribute('aria-current','step');
    else button.removeAttribute('aria-current');
    button.classList.toggle('past',i<position);
  }
  element('previous').disabled = position===0;
  element('next').disabled = position===rows.length-1;
  set('turn','Turn '+String(position+1).padStart(2,'0')+' / 08'+(row.cold ? ' · Cold wake' : ''));
  set('title',row.title);
  set('event',row.event);
  bar('mmu',left,max);
  bar('inplace',right,max);
  set('inspector','Select a block to inspect it. Use the arrow keys to move between blocks.');
  accounting(row);
  evidence(row);
}

async function refresh() {
  const id = ++request;
  const provider = element('profile').value;
  element('pause').setAttribute('aria-pressed',String(paused));
  for (const button of buttons) button.setAttribute('aria-pressed',String(Number(button.dataset.size)===budget));
  element('replay').setAttribute('aria-busy','true');
  element('error').hidden = true;
  try {
    const query = new URLSearchParams({provider,budget,pause:Number(paused)});
    const result = offline ? globalThis.mmuReplays.traces[[provider,budget,paused].join('/')]
                           : await getJSON('/api/replay?'+query);
    if (id!==request) return;
    if (result.length!==8) throw new Error('Expected eight Rust turns');
    rows = result;
    element('replay').hidden = false;
    for (const [i,button] of Array.from(element('steps').children).entries()) {
      button.title = rows[i].title;
      button.setAttribute('aria-label','Turn '+(i+1)+' · '+rows[i].title);
    }
    render();
  } catch (error) {
    if (id!==request) return;
    rows = [];
    element('replay').hidden = true;
    set('error','Replay unavailable. '+error.message);
    element('error').hidden = false;
    set('slices','No replay available.');
    set('used','');
  } finally {
    if (id===request) element('replay').setAttribute('aria-busy','false');
  }
}

async function inspectSeam() {
  const id = ++seamRequest;
  const left = element('left').value;
  const right = element('right').value;
  try {
    const result = offline ? globalThis.localSeam(globalThis.mmuReplays.vocabulary,left,right)
      : await getJSON('/api/seam',{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({left,right})});
    if (id!==seamRequest) return;
    const {a,b,joined,fenced} = result;
    const merge = a.concat(b).join()!==joined.join();
    const tokens = ids => '['+ids.join(', ')+']';
    set('apart',tokens(a)+' + '+tokens(b));
    set('joined',tokens(joined));
    set('fence',(merge ? 'The boundary changed.' : 'The boundary held.')+
      ' With verified [context] fences, both blocks stay independent at '+fenced+' tokens total.');
    element('seam-error').hidden = true;
    element('seam').hidden = false;
  } catch (error) {
    if (id!==seamRequest) return;
    element('seam').hidden = true;
    set('seam-error','Tokenization unavailable. '+error.message);
    element('seam-error').hidden = false;
  }
}

set('mode',offline ? 'Rust replay' : 'Local Rust');
for (let i=0;i<8;i++) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = String(i+1).padStart(2,'0');
  button.addEventListener('click',()=>{ position=i; render(); });
  element('steps').append(button);
}
for (const id of ['mmu-rail','inplace-rail','steps']) {
  element(id).addEventListener('keydown',event=>{
    if (event.key!=='ArrowRight' && event.key!=='ArrowLeft') return;
    event.preventDefault();
    const target = event.key==='ArrowRight' ? event.target.nextElementSibling : event.target.previousElementSibling;
    target?.focus();
    if (id==='steps') target?.click();
  });
}
element('previous').addEventListener('click',()=>{ if (position>0) position--; render(); });
element('next').addEventListener('click',()=>{ if (position+1<rows.length) position++; render(); });
element('profile').addEventListener('change',refresh);
element('pause').addEventListener('click',()=>{ paused=!paused; position=2; refresh(); });
for (const b of buttons) b.addEventListener('click',()=>{ budget=Number(b.dataset.size); refresh(); });
for (const id of ['left','right']) element(id).addEventListener('input',inspectSeam);
element('reset').addEventListener('click',()=>{
  paused=false;
  position=2;
  budget=240;
  element('profile').value='vllm_paged';
  element('left').value='work';
  element('right').value='bench';
  document.querySelector('details').open=false;
  refresh();
  inspectSeam();
});
window.addEventListener('resize',render);
refresh();
inspectSeam();
