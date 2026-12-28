'use strict';

(() => {
  // Reconstruct only the selected view. Each frame contains changed nodes
  // and worker samples, not a duplicate of the entire graph.
  function snapshot(frames, index) {
    const nodes = new Map(), workers = new Map(), edits = new Set(), stale = new Set();
    for (let i = 0; i <= index; i++) {
      const frame = frames[i];
      for (const node of frame.nodes) {
        const old = nodes.get(node.id);
        if (i === index) {
          if (!old || old.rev !== node.rev) edits.add(node.id);
          if (node.status === 'STALE' && old?.status !== 'STALE') stale.add(node.id);
        }
        nodes.set(node.id, node);
      }
      for (const worker of frame.workers) workers.set(worker.id, {...worker, revision: frame.revision});
    }
    const outstanding = new Set();
    for (const node of nodes.values()) {
      if (node.status === 'STALE' && !stale.has(node.id)) outstanding.add(node.id);
    }
    return {nodes, workers, edits, stale, outstanding, frame: frames[index]};
  }

  function kind(node) {
    if (node.outcome) return 'Test run';
    if (/^(auto|repo):file:/.test(node.id)) return 'File';
    if (/^(auto:body|repo:symbol):/.test(node.id)) return 'Source';
    if (node.id.startsWith('auto:symbol:')) return 'Symbol';
    if (node.id.startsWith('auto:test:')) return 'Test';
    if (node.id.startsWith('auto:claim:')) return 'Coverage';
    if (node.status === 'FALSIFIED') return 'RuledOut';
    return node.kind.charAt(0).toUpperCase() + node.kind.slice(1);
  }

  function label(id) {
    const raw = id.replace(/^(auto|repo):(file|symbol|body|test|claim):/, '');
    try { return decodeURIComponent(raw); }
    catch { return raw; }
  }

  function rowLabels(id) {
    const separator = /^(?:auto|repo):(?:symbol|body|test|claim):/.test(id) ? id.indexOf('#') : -1;
    return separator < 0 ? [label(id)] : [label(id.slice(separator + 1)), label(id.slice(0, separator))];
  }

  // File membership is not a causal pin. Connect only declarations that
  // changed alongside the file. Never light up an untouched sibling.
  function edges(view) {
    const children = new Map();
    function connect(from, to) {
      if (!children.has(from)) children.set(from, []);
      children.get(from).push(to);
    }
    for (const node of view.nodes.values()) {
      if (view.edits.has(node.id) && kind(node) === 'Source') {
        const file = node.id.split('#')[0].replace(/^auto:body:/, 'auto:file:').replace(/^repo:symbol:/, 'repo:file:');
        if (view.edits.has(file)) connect(file, node.id);
      }
      if (node.status !== 'STALE') continue;
      for (const [id, pin] of node.requires || []) {
        const parent = view.nodes.get(id);
        if (parent && (parent.rev !== pin || parent.status === 'STALE' || parent.status === 'FALSIFIED')) {
          connect(id, node.id);
        }
      }
    }
    return children;
  }

  function cone(children, origin) {
    const parent = new Map(), waves = [];
    if (origin == null) return {parent, waves};
    parent.set(origin, null);
    let wave = [origin];
    while (wave.length) {
      waves.push(wave);
      const next = [];
      for (const id of wave) {
        for (const to of children.get(id) || []) {
          if (parent.has(to)) continue;
          parent.set(to, id);
          next.push(to);
        }
      }
      wave = next;
    }
    return {parent, waves};
  }

  function pathTo(parent, id) {
    const path = [];
    while (id != null && parent.has(id)) {
      path.push(id);
      id = parent.get(id);
    }
    return path.reverse();
  }

  // Prefer the change that actually invalidated evidence. A batch can
  // contain unrelated file edits and older, already-stale branches.
  function firstChange(view, children) {
    const changed = [...view.edits];
    // A telemetry-only checkpoint may follow a failed fix. Keep its
    // evidence inspectable alongside the worker samples on first open.
    if (!changed.length && !view.stale.size && !view.outstanding.size) {
      return [...view.nodes.values()].find(node => node.status === 'FALSIFIED')?.id ?? null;
    }
    const parents = new Map();
    for (const [id, targets] of children) {
      for (const target of targets) {
        if (!parents.has(target)) parents.set(target, []);
        parents.get(target).push(id);
      }
    }
    const leadsToStale = new Set(view.stale.size ? view.stale : view.outstanding);
    for (const id of leadsToStale) {
      for (const parent of parents.get(id) || []) leadsToStale.add(parent);
    }
    const file = key => kind(view.nodes.get(key)) === 'File';
    return changed.find(key => file(key) && leadsToStale.has(key)) ??
      changed.find(key => leadsToStale.has(key)) ??
      changed.find(key => file(key) && children.has(key)) ??
      changed.find(key => children.has(key)) ?? changed[0] ?? [...view.stale][0] ?? [...view.outstanding][0] ?? null;
  }

  function changeGroups(view, filter = '') {
    const matches = id => !filter || label(id).toLowerCase().includes(filter);
    const files = [], results = [], other = [];
    for (const id of view.edits) {
      if (!matches(id) || view.nodes.get(id).status === 'STALE') continue;
      const type = kind(view.nodes.get(id));
      if (type === 'File') files.push(id);
      else if (type === 'Test run') results.push(id);
      else other.push(id);
    }
    const groups = [['Files', files], ['Test results', results],
      ['Newly stale', [...view.stale].filter(matches)],
      ['Still stale', [...view.outstanding].filter(matches)], ['Observations', other]];
    if (filter || !view.edits.size) {
      groups.push(['Other nodes', Array.from(view.nodes.keys()).filter(id =>
        !view.edits.has(id) && view.nodes.get(id).status !== 'STALE' && matches(id))]);
    }
    return groups.filter(([, ids]) => ids.length);
  }

  function lastInvalidation(frames) {
    for (let i = frames.length - 1; i >= 0; i--) {
      if (frames[i].nodes.some(n => n.status === 'STALE')) return i;
    }
    return -1;
  }

  function timeLabel(ns) {
    if (ns == null) return 'No timing recorded';
    if (ns < 1000) return ns + ' ns';
    if (ns < 1000000) return (ns / 1000).toFixed(2) + ' µs';
    return (ns / 1000000).toFixed(2) + ' ms';
  }

  function segments(worker) {
    // Keep the invalidated pages of the preceding plan separate from
    // the new allocation. Legacy journals may lack a frozen boundary.
    const frozen = worker.frozen ?? 0;
    return [['frozen', frozen], ['tail', worker.blocks - frozen], ['lost', worker.invalidated]];
  }

  if (typeof module === 'object' && module.exports) {
    module.exports = {snapshot, edges, cone, pathTo, firstChange, changeGroups, kind, label, rowLabels, lastInvalidation, timeLabel, segments};
    return;
  }

  const $ = id => document.getElementById(id);
  const {session, frames} = JSON.parse($('recording').textContent);
  const recent = lastInvalidation(frames);
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let view, children, graph, root, active, index, step, timer;

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }
  function button(cls, text, action) {
    const b = el('button', cls, text);
    b.type = 'button';
    b.addEventListener('click', action);
    return b;
  }
  function pill(text, cls = '') { return el('span', 'pill ' + cls, text); }
  function headline(title) { return el('h3', 'eyebrow', title); }
  function empty(text) { return el('p', 'empty', text); }
  function status(node) {
    if (node.deleted) return 'Deleted';
    if (node.outcome) return node.outcome;
    if (node.status === 'STALE') return view.stale.has(node.id) ? 'Newly stale' : 'Still stale';
    if (node.status === 'FALSIFIED') return 'Ruled out';
    if (node.status === 'VALID') return 'Valid';
    if (node.status) return node.status.toLowerCase();
    return node.rev === 1 ? 'Added' : 'Revised';
  }
  function row(id, action, cls = '', showRev = true) {
    const node = view.nodes.get(id);
    const b = button('row ' + cls, null, () => action(id));
    b.title = id;
    const [title, file] = rowLabels(id);
    const main = el('span', 'row-main');
    main.append(el('span', 'row-title', title));
    if (node?.outcome) {
      main.append(el('small', node.outcome === 'Failed' ? 'bad' : 'good', node.outcome));
    } else if (file) {
      const hint = cls === 'change' && node ? kind(node) + ' · ' : '';
      main.append(el('small', '', hint + file));
    }
    b.append(main);
    if (node && showRev) b.append(el('span', 'rev', 'r' + node.rev));
    return b;
  }
  function page(container, list, render, size = 40) {
    let i = 0;
    function append(before = null) {
      const end = Math.min(i + size, list.length);
      let first;
      for (; i < end; i++) {
        const item = render(list[i]);
        first ??= item;
        container.insertBefore(item, before);
      }
      if (i < list.length) {
        const more = button('more', 'Show more · ' + (list.length - i), () => append(more));
        container.insertBefore(more, before);
      }
      if (before) {
        before.remove();
        (first?.matches('button') ? first : first?.querySelector('button'))?.focus();
      }
    }
    append();
  }

  function showChanges() {
    const list = $('changes');
    list.replaceChildren();
    const filter = $('filter').value.trim().toLowerCase();
    if (!view.edits.size && !filter) list.append(empty('No graph edits at this revision. Browse recorded nodes below.'));
    for (const [title, ids] of changeGroups(view, filter)) {
      list.append(headline(title + ' · ' + ids.length));
      ids.sort((a, b) => label(a).localeCompare(label(b)));
      page(list, ids, id => {
        const b = row(id, choose, 'change');
        b.dataset.id = id;
        b.setAttribute('aria-pressed', String(id === root));
        const node = view.nodes.get(id);
        b.prepend(el('span', 'dot ' + (node.status === 'STALE' || node.outcome === 'Failed' ? 'stale' : '')));
        return b;
      });
    }
    if (!list.childElementCount) list.append(empty('No matching names in this revision.'));
    $('legend').textContent = view.nodes.size + ' recorded nodes';
  }

  function showDetail(id) {
    active = id;
    const pane = $('detail'), node = view.nodes.get(id);
    pane.replaceChildren();
    $('kind').textContent = node ? kind(node) : '';
    for (const item of $('cone').querySelectorAll('button[data-id]')) {
      item.setAttribute('aria-pressed', String(item.dataset.id === id));
    }
    if (!node) {
      pane.append(empty('Select a node or a failed fix to inspect the evidence.'));
      return;
    }
    pane.append(el('h3', 'selected-title', label(id)));
    const flags = el('div', 'flags');
    flags.append(pill('r' + node.rev), pill(status(node),
      node.status === 'STALE' || node.outcome === 'Failed' ? 'alert' : ''));
    if (view.edits.has(id) && node.invalidation_ns != null) flags.append(pill(timeLabel(node.invalidation_ns)));
    pane.append(flags);
    if (node.text) pane.append(el('p', 'statement', node.text));
    if (node.digest) pane.append(el('p', 'mono', 'SHA-256 · ' + node.digest));
    if (node.trace) pane.append(headline('Falsifying trace'), el('pre', 'trace', node.trace));
    const path = pathTo(graph.parent, id);
    if (path.length > 1) {
      pane.append(headline('Path from change'));
      const steps = el('ol', 'path');
      for (const key of path) steps.append(el('li', '', kind(view.nodes.get(key)) + ' · ' + label(key)));
      pane.append(steps);
    }
    if (node.requires?.length) {
      pane.append(headline(node.trace ? 'Evidence' : 'Pinned revisions'));
      page(pane, node.requires, ([key, rev]) => {
        const dep = view.nodes.get(key);
        const b = row(key, showDetail, 'pin', false);
        b.disabled = !dep;
        const changed = dep && rev !== dep.rev;
        b.append(el('span', changed ? 'pin-diff' : 'rev',
          'r' + rev + (changed ? ' → r' + dep.rev : !dep ? ' · absent' : '')));
        return b;
      }, 8);
    }
    if (id !== root && children.has(id)) {
      pane.append(button('focus', 'Follow this node', () => choose(id)));
    }
    pane.scrollTop = 0;
  }

  function showFailures() {
    const failed = [...view.nodes.values()].filter(n => n.status === 'FALSIFIED');
    $('ruledCount').textContent = String(failed.length);
    $('ruled').replaceChildren();
    if (!failed.length) $('ruled').append(empty('No fixes ruled out by this revision.'));
    page($('ruled'), failed, n => row(n.id, key => {
      showDetail(key);
      $('failures').open = false;
    }, 'failure'), 12);
  }

  function showGraph() {
    const panel = $('cone');
    const max = Math.max(0, graph.waves.length - 1);
    $('hop').max = String(max);
    $('hop').value = String(step);
    $('hop').disabled = !max;
    $('back').disabled = !step;
    $('forward').disabled = step >= max;
    $('play').disabled = !max;
    $('play').textContent = timer ? 'Pause' : step < max ? 'Continue' : 'Replay';
    $('progress').textContent = max ? 'Hop ' + step + ' of ' + max : 'No downstream changes';
    const node = view.nodes.get(root);
    const time = view.edits.has(root) ? node?.invalidation_ns : null;
    $('latency').textContent = time != null ? 'Invalidation · ' + timeLabel(time) : '';
    if (node && kind(node) === 'File' && time != null) $('latency').textContent = 'File only · ' + timeLabel(time);
    panel.replaceChildren();
    if (!node) {
      panel.append(empty('Choose a file, observation or claim to trace its effects.'));
      return;
    }
    const visible = graph.waves.slice(0, step + 1);
    let depth = 0;
    page(panel, visible, wave => {
      const layer = el('div', 'layer');
      layer.append(el('span', 'depth', String(depth++).padStart(2, '0')));
      const stack = el('div', 'stack');
      page(stack, wave, key => {
        const target = view.nodes.get(key);
        const b = row(key, showDetail, 'node' + (target.status === 'STALE' ? ' affected' : ''));
        b.dataset.id = key;
        b.setAttribute('aria-pressed', String(key === active));
        b.prepend(el('span', 'type', kind(target)));
        if (view.edits.has(key) && target.invalidation_ns != null) {
          b.append(el('span', 'sample', timeLabel(target.invalidation_ns)));
        }
        return b;
      }, 16);
      layer.append(stack);
      return layer;
    }, 80);
    if (!max) panel.append(empty('No stale dependents are linked to this change.'));
    if (timer) panel.scrollTop = panel.scrollHeight;
  }

  function stop() {
    clearInterval(timer);
    timer = null;
  }

  function setStep(value) {
    stop();
    step = Math.min(Math.max(0, value), Math.max(0, graph.waves.length - 1));
    if (pathTo(graph.parent, active).length > step + 1) showDetail(root);
    showGraph();
  }

  function play() {
    if (timer) { stop(); showGraph(); return; }
    if (step >= graph.waves.length - 1) {
      step = 0;
      showDetail(root);
      $('cone').scrollTop = 0;
    }
    timer = setInterval(() => {
      step += 1;
      showGraph();
      if (step >= graph.waves.length - 1) {
        stop();
        $('play').textContent = 'Replay';
      }
    }, 650);
    showGraph();
  }

  function choose(id, animate = true) {
    stop();
    root = id;
    graph = cone(children, id);
    step = Math.max(0, graph.waves.length - 1);
    // Keep the selected row, keyboard focus and any expanded pages intact.
    for (const item of $('changes').querySelectorAll('button[data-id]')) {
      item.setAttribute('aria-pressed', String(item.dataset.id === root));
    }
    showDetail(id);
    $('cone').scrollTop = 0;
    if (animate && step && !reduced.matches) play();
    else showGraph();
  }

  function showWorkers() {
    const content = $('workers');
    content.replaceChildren();
    if (!view.workers.size) {
      content.append(empty('No block plan yet. Pack a prompt or flush a worker sample to record cache activity.'));
    }
    for (const w of view.workers.values()) {
      const line = el('div', 'worker');
      const name = el('div', 'worker-name');
      name.append(el('strong', '', w.id), el('small', '', w.block_size + ' tokens per block · r' + w.revision));
      line.append(name);
      const meter = el('div', 'meter');
      meter.setAttribute('aria-hidden', 'true');
      const scale = Math.max(1, Math.ceil((w.blocks + w.invalidated) / 90));
      for (const [state, n] of segments(w)) {
        for (let j = 0; j < n; j += scale) meter.append(el('span', state));
      }
      line.append(meter);
      const stats = el('div', 'stats');
      stats.append(el('strong', '', w.reused + ' / ' + w.blocks + ' reused'));
      const frozen = w.frozen == null ? 'Frozen count unavailable' : w.frozen + ' frozen';
      stats.append(el('small', '', frozen + ' · ' + w.invalidated + ' invalidated'));
      if (scale > 1) stats.append(el('small', '', 'Up to ' + scale + ' blocks per mark'));
      line.append(stats);
      content.append(line);
    }
  }

  function scrub(n) {
    stop();
    index = Math.min(frames.length - 1, Math.max(0, n));
    view = snapshot(frames, index);
    children = edges(view);
    $('timeline').value = String(index + 1);
    $('timeline').setAttribute('aria-valuetext', 'Revision ' + (index + 1) + ' of ' + frames.length);
    $('position').textContent = (index + 1) + ' / ' + frames.length;
    $('prev').disabled = index === 0;
    $('next').disabled = index === frames.length - 1;
    $('jump').disabled = recent < 0 || index === recent;
    $('source').textContent = view.frame.sdk;
    const claims = [...view.nodes.values()].filter(n => n.kind === 'claim');
    $('summary').replaceChildren();
    const stats = [[view.stale.size, 'newly stale', 'bad']];
    if (view.outstanding.size) stats.push([view.outstanding.size, 'still stale', 'bad']);
    stats.push([claims.filter(n => n.status === 'VALID').length, 'valid claims', 'good']);
    for (const [total, text, cls] of stats) {
      const stat = el('div', cls);
      stat.append(el('strong', '', total), el('span', '', text));
      $('summary').append(stat);
    }
    $('filter').value = '';
    $('changes').scrollTop = 0;
    showFailures();
    showWorkers();
    showChanges();
    choose(firstChange(view, children), false);
  }

  $('session').textContent = 'Session · ' + session;
  $('timeline').max = String(frames.length);
  $('timeline').disabled = frames.length === 1;
  $('ticks').append(el('span', '', 'r1'), el('span', '', frames.length > 1 ? 'r' + frames.length : ''));
  $('timeline').addEventListener('input', e => scrub(Number(e.target.value) - 1));
  $('prev').addEventListener('click', () => scrub(index - 1));
  $('next').addEventListener('click', () => scrub(index + 1));
  $('jump').addEventListener('click', () => scrub(recent));
  $('filter').addEventListener('input', showChanges);
  $('play').addEventListener('click', play);
  $('hop').addEventListener('input', e => setStep(Number(e.target.value)));
  $('back').addEventListener('click', () => setStep(step - 1));
  $('forward').addEventListener('click', () => setStep(step + 1));
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && timer) { stop(); showGraph(); }
  });
  scrub(recent < 0 ? frames.length - 1 : recent);
})();
