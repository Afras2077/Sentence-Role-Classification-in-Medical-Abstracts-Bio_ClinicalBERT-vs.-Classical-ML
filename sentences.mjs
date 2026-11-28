export const maxSentences = 30;
export const maxAbstractLength = 6000;

const segmenter = new Intl.Segmenter('en', { granularity: 'sentence' });

export function splitSentences(text) {
  const sentences = [];
  for (const { segment } of segmenter.segment(text.trim().replace(/\s+/g, ' '))) {
    const previous = sentences.at(-1);
    if (/\b(?:Dr|Mr|Mrs|Ms|Prof|Fig|Figs)\.$/i.test(previous ?? '')) {
      sentences[sentences.length - 1] = `${previous} ${segment.trim()}`;
    } else {
      sentences.push(segment.trim());
    }
  }
  return sentences;
}
