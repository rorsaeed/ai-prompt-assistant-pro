import { describe, expect, it } from 'vitest'
import {
  isCurrentlyThinking,
  parseThinkingContent,
  streamingView,
  stripHiddenReasoning
} from '@shared/thinking'

/**
 * `<think>` filtering has divergent implementations that must
 * be ported separately, divergences included. The source's third stripper
 * belonged to the Skills tab and left with it, so the two pinned here
 * are the two the port ships. These tests assert that they differ.
 */
describe('parseThinkingContent', () => {
  it('returns the raw text untouched when there is no think block', () => {
    expect(parseThinkingContent('hello world')).toEqual({
      thinking: '',
      content: 'hello world'
    })
  })

  it('separates a single think block', () => {
    const raw = '<think>reasoning here</think>final answer'
    expect(parseThinkingContent(raw)).toEqual({
      thinking: 'reasoning here',
      content: 'final answer'
    })
  })

  it('joins multiple think blocks with a newline', () => {
    const raw = '<think>one</think>A<think>two</think>B'
    expect(parseThinkingContent(raw)).toEqual({ thinking: 'one\ntwo', content: 'AB' })
  })

  it('spans newlines inside a block (dotAll behaviour)', () => {
    const raw = '<think>line one\nline two</think>result'
    expect(parseThinkingContent(raw).thinking).toBe('line one\nline two')
  })

  it('leaves an unclosed block in the content, matching the original', () => {
    const raw = 'prefix<think>still thinking'
    expect(parseThinkingContent(raw)).toEqual({
      thinking: '',
      content: 'prefix<think>still thinking'
    })
  })
})

describe('isCurrentlyThinking', () => {
  it('is false with balanced tags', () => {
    expect(isCurrentlyThinking('<think>a</think>')).toBe(false)
  })

  it('is true with an unclosed tag', () => {
    expect(isCurrentlyThinking('<think>a</think><think>b')).toBe(true)
  })

  it('is false for text with no tags', () => {
    expect(isCurrentlyThinking('plain')).toBe(false)
  })
})

describe('streamingView', () => {
  it('surfaces the partial thinking text while a block is open', () => {
    const view = streamingView('<think>closed</think>visible<think>partial')
    expect(view.thinking).toBe('closed\npartial')
    // The unclosed block stays in displayContent, exactly as the original does.
    expect(view.displayContent).toBe('visible<think>partial')
  })

  it('returns null thinking once nothing has been reasoned', () => {
    expect(streamingView('just text')).toEqual({
      thinking: null,
      displayContent: 'just text'
    })
  })
})

describe('stripHiddenReasoning diverges from parseThinkingContent', () => {
  it('also removes an OpenAI-harmony thought channel', () => {
    const raw = '<|channel|>thought secret<|end|>answer'
    expect(stripHiddenReasoning(raw)).toBe('answer')
    // The streaming implementation leaves it alone — that divergence is real.
    expect(parseThinkingContent(raw).content).toBe(raw)
  })

  it('also strips a leading assistant: prefix', () => {
    expect(stripHiddenReasoning('assistant: hello')).toBe('hello')
    expect(parseThinkingContent('assistant: hello').content).toBe('assistant: hello')
  })

  it('is case-insensitive on think tags, unlike the streaming parser', () => {
    expect(stripHiddenReasoning('<THINK>x</THINK>y')).toBe('y')
    expect(parseThinkingContent('<THINK>x</THINK>y').content).toBe('<THINK>x</THINK>y')
  })

  it('both keep an unterminated tail — only a *closed* block is removed', () => {
    const unterminated = 'Doing it.\n<think>I could also delete everything'

    expect(parseThinkingContent(unterminated).content).toContain('delete everything')
    expect(stripHiddenReasoning(unterminated)).toContain('delete everything')
  })

  it('both agree on a plain closed block', () => {
    expect(stripHiddenReasoning('<think>reasoning</think>answer')).toBe('answer')
    expect(parseThinkingContent('<think>reasoning</think>answer').content).toBe('answer')
  })
})
