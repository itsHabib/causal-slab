// Standalone file:// mode uses the same tiny vocabulary as the Rust lab.
// IDs 0..255 are UTF-8 bytes. Each subsequent ID joins two previous ones.
globalThis.localSeam = function localSeam(vocabulary, left, right) {
  if (![left,right].every(s=>typeof s === 'string' && s.length <= 40 && s.isWellFormed())) {
    throw new TypeError('Use at most 40 characters in each block');
  }
  const rules = [];
  const fold = s => rules.reduce((text,[pair,id]) => text.split(pair).join(id),s);
  for (const word of vocabulary) {
    const pair = fold(word);
    if (pair.length !== 2) throw new Error('Unreachable BPE rule');
    rules.push([pair,String.fromCharCode(256 + rules.length)]);
  }
  const encode = text => Array.from(fold(String.fromCharCode(...new TextEncoder().encode(text))),
    symbol => symbol.charCodeAt(0));
  const frame = s => '[context]\n' + s + '\n[/context]\n';
  const fenced = encode(frame(left)+frame(right));
  if (fenced.join() !== encode(frame(left)).concat(encode(frame(right))).join()) {
    throw new Error('Delimiter verification failed');
  }
  return {a:encode(left),b:encode(right),joined:encode(left+right),fenced:fenced.length};
};
