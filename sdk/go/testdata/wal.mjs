// Cold Node reader and writer for TestWALRoundTrip.
import assert from 'node:assert/strict';
import { ECS, KVBlockTablePlanner } from '../../../bindings/node/ecs.mjs';

const [, , path, phase] = process.argv;
const mem = ECS.open(path);
try {
  assert.equal(mem.graph.getInvariant('policy').predicateDesc, 'Keep the independent check');
  assert.equal(mem.graph.getFact('unicode').content, 'A\n🐚\u0000漢');
  mem.transaction(tx => {
    if (phase === 'edit') {
      assert.equal(mem.storeRevision, 1);
      assert.equal(tx.graph.getClaim('user').status, 'VALID');
      const diff = tx.syncFiles({ 'main.go': 'version two' });
      assert.deepEqual(diff.changed, [['repo:file:main.go', 2]]);
      assert.deepEqual(diff.stale_cone, ['api', 'user']);
      tx.observeFact('annotation', 'long description', { summary: 'Short' });
      tx.deriveClaim('extra', 'decorated', { confidence: 0.2, dependsOn: ['annotation'] });
      tx.recordTest('compat', { passed: false, trace: 'expected v1', hypothesisId: 'unchanged' });
    } else {
      assert.equal(mem.storeRevision, 5);
      assert.equal(tx.graph.getFact('annotation').summary, 'Short');
      assert.equal(tx.graph.getClaim('extra').confidence, 0.2);
      assert.equal(tx.graph.getFact('metadata').content, 'edited');
      assert.equal(tx.graph.getFact('metadata').rev, 2);
      assert.equal(tx.graph.getHypothesis('confirmed').status, 'CONFIRMED');
      assert.deepEqual(tx.graph.getHypothesis('unchanged').evidenceRefs, [['test:compat', 1]]);
      assert.equal(tx.graph.getFact('test:compat').rev, 2);
      assert.deepEqual(tx.staleCone(), ['user']);
      tx.deriveClaim('user', 'client uses v2', { dependsOn: ['api'] });
    }
    assert.equal(tx.stepPrompt({ query: 'check' }).kv.reused, 0);
  });
  const planner = new KVBlockTablePlanner({ pageSize: 4, cacheSalt: 'test' });
  console.log(JSON.stringify(planner.blockHashes('const π = calculate(42) + 🐚;\r\n')));
} finally {
  mem.close();
}
