// Serve only the lab, two bounded experiments, and one private local Rust process.
import {createServer} from 'node:http';
import {readFile} from 'node:fs/promises';
import {once} from 'node:events';
import {pathToFileURL} from 'node:url';
import {ContextMMU} from '../bindings/node/index.mjs';
import {replay, seam} from './scenario.mjs';

const files = new Map([
  ['/index.html','text/html'], ['/lab.css','text/css'], ['/lab.js','text/javascript'],
  ['/replays.js','text/javascript'], ['/local-bpe.js','text/javascript']
]);

function send(res, code, body, type='application/json') {
  res.writeHead(code, {
    'Content-Type': type + '; charset=utf-8', 'Cache-Control':'no-store',
    'X-Content-Type-Options':'nosniff', 'Cross-Origin-Resource-Policy':'same-origin',
    'Content-Security-Policy': "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
  });
  res.end(type==='application/json' ? JSON.stringify(body) : body);
}

async function route(engine, req, res) {
  const host = '127.0.0.1:' + req.socket.localPort;
  if (req.headers.host !== host || (req.headers.origin && req.headers.origin !== 'http://' + host)) {
    return send(res,403,{error:'This service accepts local, same-origin requests only'});
  }
  const url = new URL(req.url,'http://' + host);
  const path = url.pathname==='/' ? '/index.html' : url.pathname;
  if (['GET','HEAD'].includes(req.method) && files.has(path)) {
    return send(res,200,await readFile(new URL('.'+path,import.meta.url)),files.get(path));
  }
  if (req.method === 'GET' && path === '/api/replay') {
    const param = name => url.searchParams.get(name);
    if (!['0','1'].includes(param('pause'))) throw new TypeError('Expected pause=0 or 1');
    const result = await replay(engine,param('provider'),Number(param('budget')),param('pause')==='1');
    return send(res,200,result);
  }
  if (req.method === 'POST' && path === '/api/seam') {
    if (req.headers['content-type'] !== 'application/json') return send(res,415,{error:'Expected JSON'});
    let payload = '';
    req.setEncoding('utf8');
    for await (const chunk of req) {
      payload += chunk;
      if (payload.length > 1024) return send(res,413,{error:'Input too large'});
    }
    const {left,right} = JSON.parse(payload);
    return send(res,200,await seam(engine,left,right));
  }
  send(res,404,{error:'Unknown lab route'});
}

// Keep request handling independent of TCP so the same lab can run on pipes.
export function handler(engine) {
  return (req,res) => {
    route(engine,req,res).catch(error => {
      const badInput = error instanceof TypeError || error instanceof SyntaxError;
      if (!badInput) console.error(error);
      send(res,badInput ? 400 : 500,{error:error.message});
    });
  };
}

export async function start(port=8765) {
  const engine = new ContextMMU();
  const server = createServer(handler(engine));
  try {
    await engine.encode({kind:'demo'},['ready']);
    server.listen(port,'127.0.0.1');
    await once(server,'listening');
  } catch (error) {
    await engine.close();
    throw error;
  }
  return {
    url:'http://127.0.0.1:' + server.address().port,
    async close() {
      await new Promise((resolve,reject)=>server.close(err=>err ? reject(err) : resolve()));
      await engine.close();
    }
  };
}

if (process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  const lab = await start(Number(process.env.PORT ?? 8765));
  console.log('ContextMMU lab running at ' + lab.url);
  const close = () => lab.close().catch(error => { console.error(error); process.exitCode=1; });
  process.once('SIGTERM',close);
  process.once('SIGINT',close);
}
