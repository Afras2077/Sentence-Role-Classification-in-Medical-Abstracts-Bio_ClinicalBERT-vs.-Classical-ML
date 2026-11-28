import { maxAbstractLength, maxSentences, splitSentences } from '../sentences.mjs';

const modelUrl = 'https://codergamax-medical-abstract-api.hf.space/gradio_api/call/predict';
const roles = new Set(['BACKGROUND', 'OBJECTIVE', 'METHODS', 'RESULTS', 'CONCLUSIONS']);

function error(message, status, headers) {
  return Response.json({ error: message }, { status, headers });
}

async function requestModel(url, payload, options) {
  const response = await fetch(url, {
    ...options,
    method: 'POST',
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw Object.assign(new Error('Model request failed'), { status: response.status });
  }
  return response.json();
}

async function requestSpace(url, input, options) {
  const { event_id: eventId } = await requestModel(url, { data: [input] }, options);
  if (!/^[\w-]+$/.test(eventId ?? '')) throw new Error('Missing Gradio event ID');

  const response = await fetch(`${url}/${eventId}`, options);
  if (!response.ok) {
    throw Object.assign(new Error('Model request failed'), { status: response.status });
  }
  const stream = await response.text();
  const completed = stream.split(/\r?\n\r?\n/).find(frame => /^event: complete\r?$/m.test(frame));
  const result = completed?.match(/^data: (.+)$/m)?.[1];
  if (!result) {
    if (/ZeroGPU quota/i.test(stream)) {
      throw Object.assign(new Error('Space GPU quota exceeded'), { status: 429 });
    }
    throw new Error('Gradio prediction did not complete');
  }
  return JSON.parse(result);
}

async function classifySentence(sentence, index, total, url, isSpace, options) {
  const position = (index / total) * 100;
  const whole = Math.floor(position);
  // Python's training pipeline rounds ties to even.
  const percent = position - whole === 0.5 ? whole + (whole % 2) : Math.round(position);
  const input = `[LINE ${index} OF ${total}] [PCT ${percent}%] ${sentence}`;
  const payload = isSpace
    ? await requestSpace(url, input, options)
    : await requestModel(url, {
      inputs: input,
      parameters: { top_k: 1, truncation: true, max_length: 128 },
    }, options);
  const { label, score } = (Array.isArray(payload?.[0]) ? payload[0][0] : payload?.[0]) ?? {};
  if (!roles.has(label) || !Number.isFinite(score) || score < 0 || score > 1) {
    throw new Error('Unexpected model response');
  }
  return { sentence, label, score };
}

export default {
  async fetch(request) {
    if (request.method !== 'POST') {
      return error('Use POST to classify an abstract.', 405, { Allow: 'POST' });
    }
    if (!request.headers.get('content-type')?.toLowerCase().startsWith('application/json')) {
      return error('Send the abstract as JSON.', 415);
    }

    const body = await request.json().catch(() => null);
    const abstract = body?.abstract;
    const sentences = body?.sentences ?? (typeof abstract === 'string' && abstract.length <= maxAbstractLength
      ? splitSentences(abstract) : []);
    if (!Array.isArray(sentences) || !sentences.length || sentences.length > maxSentences ||
        !sentences.every(sentence => typeof sentence === 'string' && sentence.trim()) ||
        sentences.join(' ').length > maxAbstractLength) {
      return error('Enter an abstract up to 6,000 characters and 30 sentences.', 400);
    }

    const url = (process.env.HF_INFERENCE_URL?.trim() || modelUrl).replace(/\/+$/, '');
    const isSpace = url.includes('/gradio_api/call/');
    const token = process.env.HF_TOKEN?.trim();
    const headers = { 'Content-Type': 'application/json' };
    if (token) headers.Authorization = `Bearer ${token}`;
    const options = { headers, signal: AbortSignal.timeout(50000) };
    try {
      const predictions = [];
      // Space jobs reserve GPU quota while they are queued, so submit them one at a time.
      const batchSize = isSpace ? 1 : 4;
      for (let start = 0; start < sentences.length; start += batchSize) {
        const batch = await Promise.all(sentences.slice(start, start + batchSize).map((sentence, index) =>
          classifySentence(sentence, start + index, sentences.length, url, isSpace, options)));
        predictions.push(...batch);
      }
      return Response.json({ predictions });
    } catch (failure) {
      if (options.signal.aborted) return error('The model took too long to respond. Try again.', 504);
      if (failure.status === 429) return error('The Hugging Face Space is rate limited or out of GPU quota. Try again later.', 429);
      if (failure.status === 404) return error('The Hugging Face inference endpoint is unavailable.', 503);
      if (failure.status === 503) return error('The model is temporarily unavailable. Try again shortly.', 503);
      return error('Hugging Face could not classify this abstract.', 502);
    }
  },
};
