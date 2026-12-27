// Local JSON-RPC client. One CLI process owns a session until close().
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

function localBinary() {
  const name = process.platform === 'win32' ? 'context-mmu.exe' : 'context-mmu';
  const target = process.env.CARGO_TARGET_DIR || fileURLToPath(new URL('../../target/', import.meta.url));
  const path = mode => resolve(target, mode, name);
  return existsSync(path('release')) ? path('release') : path('debug');
}

// JSON.stringify otherwise turns NaN into null and silently drops undefined.
function toWire(key, value) {
  if (typeof value === 'bigint') return value.toString();
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new TypeError('Expected a finite JSON number');
    if (Number.isInteger(value) && !Number.isSafeInteger(value)) {
      throw new RangeError('Pass wide telemetry integers as decimal strings or bigint');
    }
  }
  if (!key.isWellFormed() || (typeof value === 'string' && !value.isWellFormed())) {
    throw new TypeError('Expected well-formed Unicode');
  }
  if (['undefined', 'function', 'symbol'].includes(typeof value)) {
    throw new TypeError('Expected JSON values. Omit optional fields instead of using undefined');
  }
  return value;
}

function fromWire(key, value, context) {
  if (typeof value === 'number' && !Number.isSafeInteger(value)) {
    if (!Number.isFinite(value)) throw new RangeError('Non-finite RPC response');
    // Node 22+ exposes the original numeric spelling, before binary64 rounding.
    if (Number.isInteger(value) && /^-?\d+$/.test(context.source)) return context.source;
  }
  return value;
}

export class ContextMMU {
  #child;
  #done;
  #closing = false;
  #failure;
  #id = 0n;
  #pending = new Map();

  constructor({ binary = process.env.CONTEXT_MMU_BIN ?? localBinary() } = {}) {
    this.#child = spawn(binary, [], { stdio: ['pipe', 'pipe', 'inherit'] });
    const lines = createInterface({ input: this.#child.stdout, crlfDelay: Infinity });
    lines.on('line', line => this.#receive(line));
    for (const stream of [this.#child, this.#child.stdin, lines]) {
      stream.on('error', error => this.#fail(error));
    }
    this.#done = new Promise(resolve => {
      // 'close' follows stdout drain. 'exit' can precede the last response.
      this.#child.once('close', (code, signal) => {
        if (!this.#closing || this.#pending.size || code !== 0) {
          this.#fail(new Error('ContextMMU CLI terminated (' + (signal ?? code) + ')'));
        }
        resolve();
      });
    });
  }

  #fail(error) {
    if (this.#failure) return;
    this.#failure = error;
    for (const { reject } of this.#pending.values()) reject(error);
    this.#pending.clear();
    if (this.#child.pid && this.#child.exitCode === null && !this.#child.signalCode) {
      this.#child.kill();
    }
  }

  #receive(line) {
    try {
      const reply = JSON.parse(line, fromWire);
      const pending = this.#pending.get(reply?.id);
      if (!pending || reply.jsonrpc !== '2.0' || ('error' in reply) === ('result' in reply)) {
        throw new Error('Invalid or unmatched ContextMMU RPC response');
      }
      if ('error' in reply) {
        const { code, message } = reply.error;
        if (!Number.isInteger(code) || typeof message !== 'string') {
          throw new Error('Invalid ContextMMU RPC error');
        }
        pending.reject(Object.assign(new Error(message), { code }));
      } else {
        pending.resolve(reply.result);
      }
      this.#pending.delete(reply.id);
    } catch (cause) {
      this.#fail(new Error('ContextMMU protocol failure', { cause }));
    }
  }

  async #call(method, params) {
    if (this.#failure) throw this.#failure;
    if (this.#closing) throw new Error('ContextMMU session is closed');
    if (this.#pending.size >= 128) throw new Error('Too many pending requests. Await earlier calls');
    const id = String(++this.#id);
    const line = JSON.stringify({ jsonrpc: '2.0', id, method, params }, toWire);
    const { promise, resolve, reject } = Promise.withResolvers();
    this.#pending.set(id, { resolve, reject });
    try {
      this.#child.stdin.write(line + '\n');
    } catch (error) {
      this.#fail(error);
    }
    return promise;
  }

  init(config) { return this.#call('init', config); }
  step(turn) { return this.#call('step', turn); }
  pack(params) { return this.#call('pack', params); }
  replay(config, turns, { compareInPlace = false } = {}) {
    return this.#call('replay', { config, turns, compare_inplace: compareInPlace });
  }
  encode(tokenizer, texts) { return this.#call('encode', { tokenizer, texts }); }

  async close() {
    if (!this.#closing) {
      this.#closing = true;
      this.#child.stdin.end();
    }
    await this.#done;
    if (this.#failure) throw this.#failure;
  }
}
