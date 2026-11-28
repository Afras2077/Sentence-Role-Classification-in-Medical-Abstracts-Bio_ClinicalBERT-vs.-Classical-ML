import { spawn } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import classifier from '../api/classify.mjs';

const host = '127.0.0.1';
const port = Number(process.env.PORT || 3000);
const home = new URL('../index.html', import.meta.url);
const sentenceModule = new URL('../sentences.mjs', import.meta.url);
const project = fileURLToPath(new URL('../', import.meta.url));

let baselineServer;

function baselineUrl() {
  baselineServer ??= new Promise((resolve, reject) => {
    const environment = { ...process.env, OMP_NUM_THREADS: '1', OPENBLAS_NUM_THREADS: '1' };
    delete environment.HF_TOKEN;
    const runner = spawn('python', ['-m', 'api.baselines'], {
      cwd: project, env: environment, stdio: ['pipe', 'pipe', 'inherit'], windowsHide: true,
    });
    createInterface({ input: runner.stdout }).once('line', port => resolve(`http://127.0.0.1:${port}`));
    const stopped = (error) => {
      baselineServer = undefined;
      reject(error);
    };
    runner.once('error', stopped);
    runner.once('exit', code => stopped(new Error(`Classical model server exited (${code})`)));
  });
  return baselineServer;
}

createServer(async (request, response) => {
  try {
    const url = new URL(request.url, `http://${host}:${port}`);
    if (url.pathname === '/api/classify') {
      const options = { method: request.method, headers: request.headers };
      if (request.method === 'POST') Object.assign(options, { body: request, duplex: 'half' });
      const result = await classifier.fetch(new Request(url, options));
      const body = await result.text();
      response.writeHead(result.status, Object.fromEntries(result.headers)).end(body);
    } else if (url.pathname === '/api/baselines' && request.method === 'POST') {
      const chunks = [];
      for await (const chunk of request) chunks.push(chunk);
      const result = await fetch(await baselineUrl(), { method: 'POST', body: Buffer.concat(chunks) });
      response.writeHead(result.status, { 'Content-Type': 'application/json' }).end(await result.text());
    } else if (url.pathname === '/sentences.mjs') {
      const source = await readFile(sentenceModule);
      response.writeHead(200, { 'Content-Type': 'text/javascript; charset=utf-8' }).end(source);
    } else if (url.pathname === '/' || url.pathname === '/index.html') {
      const html = await readFile(home);
      response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }).end(html);
    } else {
      response.writeHead(404).end('Page not found');
    }
  } catch (error) {
    console.error(error);
    response.writeHead(500, { 'Content-Type': 'application/json' }).end(JSON.stringify({ error: 'Local server error.' }));
  }
}).listen(port, host, () => {
  console.log(`Open http://${host}:${port}`);
  baselineUrl().catch(error => console.error(error.message));
});
