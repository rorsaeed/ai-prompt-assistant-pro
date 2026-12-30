import { describe, expect, it } from 'vitest'
import {
  parseAnthropicStream,
  parseGoogleStream,
  parseOllamaStream,
  parseOpenAiStream
} from '../../src/main/providers/streams'

/**
 * streaming framing is per-provider, and **only the Google
 * parser buffers partial chunks**. These tests pin that divergence, because it
 * is exactly where a "helpful" unification would silently change output.
 */

function streamOf(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder()
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk))
      controller.close()
    }
  })
}

async function collect(generator: AsyncGenerator<string>): Promise<string[]> {
  const out: string[] = []
  for await (const value of generator) out.push(value)
  return out
}

const signal = new AbortController().signal

describe('parseOpenAiStream', () => {
  it('yields delta content and skips [DONE]', async () => {
    const chunks = [
      'data: {"choices":[{"delta":{"content":"Hel"}}]}\n',
      'data: {"choices":[{"delta":{"content":"lo"}}]}\n',
      'data: [DONE]\n'
    ]
    expect(await collect(parseOpenAiStream(streamOf(chunks), signal))).toEqual(['Hel', 'lo'])
  })

  it('ignores malformed JSON rather than failing the stream', async () => {
    const chunks = ['data: {broken\n', 'data: {"choices":[{"delta":{"content":"ok"}}]}\n']
    expect(await collect(parseOpenAiStream(streamOf(chunks), signal))).toEqual(['ok'])
  })

  it('drops an event split across a chunk boundary, as the original does', async () => {
    // The Dart parser splits each network chunk independently, so half an SSE
    // line is discarded. Reproduced, not fixed.
    const chunks = ['data: {"choices":[{"delta":{"con', 'tent":"x"}}]}\n']
    expect(await collect(parseOpenAiStream(streamOf(chunks), signal))).toEqual([])
  })
})

describe('parseOllamaStream', () => {
  it('reads NDJSON message content', async () => {
    const chunks = [
      '{"message":{"content":"a"}}\n{"message":{"content":"b"}}\n',
      '{"message":{"content":"c"}}\n'
    ]
    expect(await collect(parseOllamaStream(streamOf(chunks), signal))).toEqual(['a', 'b', 'c'])
  })

  it('skips lines without a message', async () => {
    const chunks = ['{"done":true}\n{"message":{"content":"z"}}\n']
    expect(await collect(parseOllamaStream(streamOf(chunks), signal))).toEqual(['z'])
  })
})

describe('parseGoogleStream', () => {
  const blocked = (reason: string): never => {
    throw new Error(`blocked:${reason}`)
  }

  it('buffers a partial trailing line across chunks', async () => {
    // The behaviour that distinguishes this parser from the other two.
    const chunks = [
      'data: {"candidates":[{"content":{"parts":[{"text":"he',
      'llo"}]}}]}\n'
    ]
    expect(await collect(parseGoogleStream(streamOf(chunks), signal, blocked))).toEqual([
      'hello'
    ])
  })

  it('wraps thought parts in think tags', async () => {
    const chunks = [
      'data: {"candidates":[{"content":{"parts":[{"text":"reasoning","thought":true},{"text":"answer"}]}}]}\n'
    ]
    expect(await collect(parseGoogleStream(streamOf(chunks), signal, blocked))).toEqual([
      '<think>reasoning</think>',
      'answer'
    ])
  })

  it('raises on a prompt block reason', async () => {
    const chunks = ['data: {"promptFeedback":{"blockReason":"SAFETY"}}\n']
    await expect(
      collect(parseGoogleStream(streamOf(chunks), signal, blocked))
    ).rejects.toThrow('blocked:SAFETY')
  })
})

describe('parseAnthropicStream', () => {
  it('reads only text_delta events', async () => {
    const chunks = [
      'data: {"type":"message_start"}\n',
      'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}\n',
      'data: {"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{}"}}\n'
    ]
    expect(await collect(parseAnthropicStream(streamOf(chunks), signal))).toEqual(['hi'])
  })
})
