import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import classifier from '../api/classify.mjs';

const host = '127.0.0.1';
const port = Number(process.env.PORT || 3000);
const home = new URL('../index.html', import.meta.url);

createServer(async (request, response) => {
  try {
    const url = new URL(request.url, `http://${host}:${port}`);
    if (url.pathname === '/api/classify') {
      const options = { method: request.method, headers: request.headers };
      if (request.method === 'POST') Object.assign(options, { body: request, duplex: 'half' });
      const result = await classifier.fetch(new Request(url, options));
      const body = await result.text();
      response.writeHead(result.status, Object.fromEntries(result.headers)).end(body);
    } else if (url.pathname === '/' || url.pathname === '/index.html') {
      const html = await readFile(home);
      response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }).end(html);
    } else {
      response.writeHead(404).end('Page not found');
    }
  } catch (error) {
    console.error(error);
    response.writeHead(500).end('Local server error');
  }
}).listen(port, host, () => console.log(`Open http://${host}:${port}`));
