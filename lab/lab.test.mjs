import {test} from 'node:test';
import assert from 'node:assert/strict';
import {Readable} from 'node:stream';
import {ContextMMU} from '../bindings/node/index.mjs';
import {handler, start} from './server.mjs';
import './local-bpe.js';
import './replays.js';

async function openLab() {
  if (process.env.ECS_TEST_OFFLINE !== '1') return {...await start(0), fetch: globalThis.fetch};
  const engine = new ContextMMU();
  const dispatch = handler(engine);
  const url = 'http://127.0.0.1:8000';
  function request(address, {method='GET', headers, body}={}) {
    const target = new URL(address);
    const req = Object.assign(Readable.from(body ? [body] : []), {
      method, url: target.pathname + target.search, socket: {localPort: 8000},
      headers: {host: target.host, ...Object.fromEntries(new Headers(headers))},
    });
    return new Promise(resolve => {
      let options;
      dispatch(req, {
        writeHead(status, headers) { options = {status, headers}; },
        end(data) { resolve(new Response(data, options)); },
      });
    });
  }
  return {url, fetch: request, close: () => engine.close()};
}

test('the lab serves exactly the recorded Rust answers for all settings',async t => {
  const lab = await openLab();
  const {fetch} = lab;
  t.after(()=>lab.close());
  assert.equal((await fetch(lab.url)).status,200);
  const {traces,vocabulary} = globalThis.mmuReplays;
  assert.equal(Object.keys(traces).length,16);
  for (const [key,expected] of Object.entries(traces)) {
    const [provider,budget,paused] = key.split('/');
    const query = new URLSearchParams({provider,budget,pause:paused==='true' ? 1 : 0});
    const response = await fetch(lab.url+'/api/replay?'+query);
    assert.equal(response.status,200);
    const rows = await response.json();
    assert.deepEqual(rows,expected);
    const edit = rows[2];
    assert.equal(edit.cold,paused==='true');
    assert.equal(edit.slices.at(-1)[1],budget==='240' ? 2 : 0);
    if (edit.cold) {
      assert.equal(edit.reason,'ttl_cold_wake');
      assert.equal(edit.mmu.hit + edit.inplace.hit + edit.dead + edit.rewrite,0);
    } else {
      assert.ok(edit.mmu.hit>edit.inplace.hit);
      assert.ok(edit.dead>0);
    }
    assert.equal(edit.mmu.markers.length,provider==='anthropic' ? 4 : 0);
    for (const row of rows) {
      assert.ok(row.used<=Number(budget));
      for (const arm of [row.mmu,row.inplace]) {
        assert.equal(arm.layout.reduce((n,b)=>n+b[2],0),arm.tokens);
        assert.ok(arm.hit<=arm.lcp);
      }
    }
  }
  for (const [left,right] of [['work','bench'],['hello',' world'],['a','b'],['',''],
      ['Pre','fix'],['tok','enization'],['🌱','漢'],['ca','che'],['x','🙂'.repeat(20)]]) {
    const response=await fetch(lab.url+'/api/seam',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({left,right})});
    assert.deepEqual(await response.json(),globalThis.localSeam(vocabulary,left,right));
  }
});

test('bad settings are rejected and the next experiment still runs',async t => {
  const lab = await openLab();
  const {fetch} = lab;
  t.after(()=>lab.close());
  for (const [path,status] of [['/api/replay?provider=unknown&budget=96&pause=1',400],
       ['/api/replay?provider=openai&budget=-1&pause=0',400],['/nonexistent',404]]) {
    const res=await fetch(lab.url+path);
    assert.equal(res.status,status);
    assert.ok((await res.json()).error);
  }
  const call = body => fetch(lab.url+'/api/seam',{method:'POST',headers:{'Content-Type':'application/json'},body});
  assert.equal((await call('invalid')).status,400);
  assert.equal((await call(JSON.stringify({left:'x'.repeat(41),right:''}))).status,400);
  assert.equal((await call(' '.repeat(1100))).status,413);
  const result=await call(JSON.stringify({left:'work',right:'bench'}));
  assert.deepEqual((await result.json()).joined,[273]);
});
