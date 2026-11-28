const modelUrl = 'https://router.huggingface.co/hf-inference/models/CoderGamax/medical-paper-abstract-classifier';
const roles = new Set(['BACKGROUND', 'OBJECTIVE', 'METHODS', 'RESULTS', 'CONCLUSIONS']);
const segmenter = new Intl.Segmenter('en', { granularity: 'sentence' });

function error(message, status, headers) {
  return Response.json({ error: message }, { status, headers });
}

async function classifySentence(sentence, index, total, url, token, signal) {
  const position = (index / total) * 100;
  const whole = Math.floor(position);
  // The training pipeline uses Python's round, which rounds ties to even.
  const percent = position - whole === 0.5 ? whole + (whole % 2) : Math.round(position);
  const response = await fetch(url, {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      inputs: `[LINE ${index} OF ${total}] [PCT ${percent}%] ${sentence}`,
      parameters: { top_k: 1, truncation: true, max_length: 128 },
    }),
    signal,
  });

  if (!response.ok) {
    throw Object.assign(new Error('Model request failed'), { status: response.status });
  }

  const payload = await response.json();
  const prediction = Array.isArray(payload?.[0]) ? payload[0][0] : payload?.[0];
  const label = prediction?.label;
  const score = prediction?.score;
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
    if (typeof abstract !== 'string' || !abstract.trim() || abstract.length > 6000) {
      return error('Enter an abstract between 1 and 6,000 characters.', 400);
    }

    const sentences = [];
    for (const { segment } of segmenter.segment(abstract.trim().replace(/\s+/g, ' '))) {
      const previous = sentences.at(-1);
      if (/\b(?:Dr|Mr|Mrs|Ms|Prof|Fig|Figs)\.$/i.test(previous ?? '')) {
        sentences[sentences.length - 1] = `${previous} ${segment.trim()}`;
      } else {
        sentences.push(segment.trim());
      }
    }
    if (sentences.length > 30) {
      return error('Enter an abstract with 30 sentences or fewer.', 400);
    }

    const token = process.env.HF_TOKEN?.trim();
    if (!token) return error('The live classifier has no Hugging Face token configured.', 503);

    const url = process.env.HF_INFERENCE_URL?.trim() || modelUrl;
    const signal = AbortSignal.timeout(25000);
    try {
      const predictions = [];
      for (let start = 0; start < sentences.length; start += 4) {
        const batch = await Promise.all(sentences.slice(start, start + 4).map((sentence, index) =>
          classifySentence(sentence, start + index, sentences.length, url, token, signal)));
        predictions.push(...batch);
      }
      return Response.json({ predictions });
    } catch (failure) {
      if (signal.aborted) return error('The model took too long to respond. Try again.', 504);
      if (failure.status === 429) return error('Hugging Face is rate limiting requests. Try again shortly.', 429);
      if (failure.status === 404) return error('The Hugging Face inference endpoint is unavailable.', 503);
      if (failure.status === 503) return error('The model is temporarily unavailable. Try again shortly.', 503);
      return error('Hugging Face could not classify this abstract.', 502);
    }
  },
};
