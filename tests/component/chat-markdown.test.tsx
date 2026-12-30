import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { MarkdownWithCodeBlocks } from '@/components/chat/Markdown'

/**
 * `preserveLineBreaks`, for what the user typed: a single newline is a line break, not the space
 * markdown makes of it. Without it a model's markdown is read as markdown.
 */

describe('MarkdownWithCodeBlocks line breaks', () => {
  it('turns every single newline into a line break when asked', () => {
    const { container } = render(<MarkdownWithCodeBlocks data={'a\nb\nc'} preserveLineBreaks />)
    expect(container.querySelectorAll('p')).toHaveLength(1)
    expect(container.querySelectorAll('br')).toHaveLength(2)
    expect(container.querySelector('p')?.textContent).toBe('a\nb\nc')
  })

  it('keeps standard markdown otherwise', () => {
    const { container } = render(<MarkdownWithCodeBlocks data={'a\nb'} />)
    expect(container.querySelectorAll('br')).toHaveLength(0)
  })

  it('still reads markdown, and leaves code alone', () => {
    const text = 'Make it:\n**bold** and `x\ny`\n\n- one\n- two\n\n```\nline 1\nline 2\n```\nafter\nend'
    const { container } = render(<MarkdownWithCodeBlocks data={text} preserveLineBreaks />)
    expect(container.querySelector('strong')?.textContent).toBe('bold')
    expect(container.querySelectorAll('li')).toHaveLength(2)
    expect(container.querySelector('[data-testid="code-block"] pre')?.textContent).toBe('line 1\nline 2')
    expect(container.querySelector('[data-testid="code-block"] br')).toBeNull()
    expect(container.querySelector('p code br')).toBeNull()
    expect(container.querySelectorAll('br')).toHaveLength(2)
  })
})
