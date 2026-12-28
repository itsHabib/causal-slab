import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';

const source = '../sdk/go/studio/recorder.js';
const {snapshot, edges, cone, pathTo, firstChange, changeGroups, kind, label, rowLabels, lastInvalidation, timeLabel, segments} =
  createRequire(import.meta.url)(source);
const fact = (id, rev = 1) => ({id, rev, kind: 'fact'});
const claim = (id, deps, status = 'VALID') =>
  ({id, rev: 1, kind: 'claim', status, requires: deps.map(d => [d, 1])});
const frame = (revision, nodes, workers = []) => ({revision, nodes, workers});

test('the embedded UI uses inert text and no external resources', () => {
  const code = readFileSync(new URL(source, import.meta.url), 'utf8');
  assert.doesNotMatch(code, /innerHTML|outerHTML|new Function|eval\(|\bfetch\(|XMLHttpRequest|WebSocket|https?:\/\//);
  assert.match(code, /\.textContent/);
  assert.equal(label('auto:symbol:source%20code.py#check'), 'source code.py#check');
  assert.equal(label('odd%input'), 'odd%input');
  assert.deepEqual(rowLabels('auto:symbol:pkg%23one.py#cost%23tax'), ['cost#tax', 'pkg#one.py']);
  assert.deepEqual(rowLabels('issue#42'), ['issue#42']);
  assert.equal(timeLabel(210), '210 ns');
  assert.equal(timeLabel(3100), '3.10 µs');
  assert.equal(timeLabel(10050000), '10.05 ms');
  assert.equal(timeLabel(null), 'No timing recorded');
});

test('an unrelated earlier edit does not hide the file that made a test stale', () => {
  const initial = [fact('auto:file:a.py'), fact('auto:body:a.py#new'),
    fact('auto:file:b.py'), fact('auto:body:b.py#pay'), claim('check', ['auto:body:b.py#pay'])];
  const edited = initial.map(n => n.id === 'check' ? {...n, status:'STALE'} : {...n, rev:2});
  const view = snapshot([frame(1,initial), frame(2,edited)],1);
  assert.equal(firstChange(view,edges(view)), 'auto:file:b.py');
  assert.equal(firstChange(snapshot([frame(1,[])],0),new Map()), null);
});

test('a file only lights edited bodies and their stale dependencies, including every hop', () => {
  const file = 'auto:file:lib.py', body = 'auto:body:lib.py#cost', sibling = 'auto:body:lib.py#tax';
  const chain = ['auto:symbol:lib.py#cost', 'auto:symbol:ui.py#quote', 'auto:test:test_ui.py#test_quote', 'ready'];
  const originals = chain.map((id,i) => claim(id,[chain[i-1] ?? body]));
  const frames = [
    frame(1, [fact(file),fact(body),fact(sibling),claim('other',[sibling]),...originals]),
    frame(2, [fact(file,2), fact(body,2), ...originals.map(n => ({...n,status:'STALE'}))]),
    frame(3, [fact('x')]),
  ];
  const at = snapshot(frames,1);
  assert.equal(lastInvalidation(frames),1);
  assert.deepEqual([...at.stale],chain);
  assert.deepEqual([...at.edits],[file,body]);
  const graph = cone(edges(at),file);
  assert.deepEqual(graph.waves,[file,body,...chain].map(id=>[id]));
  assert.deepEqual(pathTo(graph.parent,'ready'),[file,body,...chain]);
  assert.deepEqual(pathTo(graph.parent,'other'),[]);
  assert.equal(kind(at.nodes.get(chain[2])),'Test');
  assert.equal(snapshot(frames,0).nodes.get('ready').status,'VALID');
  assert.equal(snapshot(frames,2).stale.size,0);
  assert.equal(snapshot(frames,2).nodes.get('ready').status,'STALE');
});

test('after a passing repair the outstanding conclusion is visible and still pins the prior test', () => {
  const check = 'auto:test:check.py#test_write', run = 'test:test_write', file = 'auto:file:check.py';
  const source = claim(check, ['body']), conclusion = claim('ready', [check]);
  const frames = [
    frame(1, [fact(file), fact('body'), source, conclusion, {...fact(run), outcome:'Passed'}]),
    frame(2, [fact(file, 2), fact('body', 2), {...source, status:'STALE'},
      {...conclusion, status:'STALE'}, {...fact(run, 2), outcome:'Failed'}]),
    frame(3, [fact(file, 3), fact('body', 3), {...source, rev:2, requires:[['body', 3]]},
      {...fact(run, 3), outcome:'Passed'}]),
  ];
  const repaired = snapshot(frames, 2);
  assert.deepEqual([...repaired.stale], []);
  assert.deepEqual([...repaired.outstanding], ['ready']);
  assert.deepEqual(changeGroups(repaired, 'ready'), [['Still stale', ['ready']]]);
  assert.deepEqual(changeGroups(repaired).slice(0, 3), [
    ['Files', [file]], ['Test results', [run]], ['Still stale', ['ready']],
  ]);
  assert.equal(kind(repaired.nodes.get(run)), 'Test run');
  assert.equal(kind(repaired.nodes.get(check)), 'Test');
  assert.equal(firstChange(repaired, edges(repaired)), check);
  assert.deepEqual(cone(edges(repaired), check).waves, [[check], ['ready']]);
  assert.equal(lastInvalidation(frames), 1);
});

test('unrelated stale roots, diamonds and a fresh revision pin are not conflated', () => {
  const view = snapshot([frame(1, [
    fact('root',2), fact('__proto__',2), claim('first',['root'],'STALE'),
    claim('second',['root'],'STALE'), claim('both',['first','second'],'STALE'),
    {...claim('other',['__proto__'],'STALE'),requires:[['__proto__',1],['root',2]]},
  ])],0);
  const children = edges(view);
  assert.deepEqual(cone(children,'root').waves,[['root'],['first','second'],['both']]);
  assert.deepEqual(cone(children,'__proto__').waves,[['__proto__'],['other']]);
  assert.deepEqual(cone(children,null).waves,[]);
  assert.deepEqual(cone(new Map([['a',['b']],['b',['a']]]),'a').waves,[['a'],['b']]);
});

test('worker lanes preserve the last real observation and distinguish lost prior pages', () => {
  const a = {id:'a',blocks:5,frozen:3,reused:2,invalidated:4};
  const b = {...a,id:'b',frozen:null};
  const frames = [frame(1,[],[a,b]),frame(2,[],[{...a,blocks:4,invalidated:0}])];
  const view = snapshot(frames,1);
  assert.equal(view.workers.get('a').revision,2);
  assert.equal(view.workers.get('b').revision,1);
  assert.deepEqual(segments(a),[['frozen',3],['tail',2],['lost',4]]);
  assert.deepEqual(segments(b),[['frozen',0],['tail',5],['lost',4]]);
  assert.equal(lastInvalidation(frames),-1);
});

test('a worker checkpoint keeps the prior failed fix in the inspector', () => {
  const failure = {id:'proposal',kind:'hypothesis',rev:1,status:'FALSIFIED',trace:'short write'};
  const frames = [frame(1,[failure]),frame(2,[],[{id:'writer',blocks:12,reused:10,invalidated:2}])];
  const view = snapshot(frames,1);
  assert.equal(view.edits.size,0);
  assert.equal(firstChange(view,edges(view)),failure.id);
  assert.equal(view.workers.get('writer').reused,10);
});
