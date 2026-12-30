import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import postcss from 'postcss'
import tailwindcss, { type Config } from 'tailwindcss'
import { beforeAll, describe, expect, it } from 'vitest'
import { COLOR_TOKEN_NAMES } from '../../src/renderer/src/theme/design-tokens'

/**
 * Tailwind speaks the token contract — a colour utility per
 * contract token, the design's type, radius, duration and easing scales, the
 * `state-layer-*` utilities of the alpha strategy (tokens.md §2.4), and the
 * `signal:` / `workbench:` variants — while every utility a component uses
 * today keeps its meaning. jsdom cannot see CSS, so this compiles real
 * class names through the app's own Tailwind config.
 */

let config: Config

beforeAll(async () => {
  const url = pathToFileURL(join(process.cwd(), 'tailwind.config.js')).href
  const loaded = (await import(url)) as { default: Config }
  config = loaded.default
})

async function compile(classes: string): Promise<string> {
  const result = await postcss([
    tailwindcss({ ...config, content: [{ raw: `<div class="${classes}"></div>`, extension: 'html' }] })
  ]).process('@tailwind utilities;', { from: undefined })
  return result.css.replace(/\s+/g, ' ')
}

function colorKeys(): string[] {
  const colors = config.theme?.extend?.['colors'] as Record<string, unknown> | undefined
  return Object.keys(colors ?? {})
}

describe('Tailwind config', () => {
  it('has a colour utility for every contract token, named after it', () => {
    const keys = colorKeys()
    for (const token of COLOR_TOKEN_NAMES) expect(keys, token).toContain(token)
  })

  it('maps each contract colour to its inline custom property', async () => {
    const css = await compile('bg-surface-raised text-fg-muted border-line-strong bg-state-hover')
    expect(css).toContain('.bg-surface-raised { background-color: var(--surface-raised) }')
    expect(css).toContain('.text-fg-muted { color: var(--fg-muted) }')
    expect(css).toContain('.border-line-strong { border-color: var(--line-strong) }')
    expect(css).toContain('.bg-state-hover { background-color: var(--state-hover) }')
  })

  it('has no colour but the contract: no legacy Material name and no legacy custom property', async () => {
    expect([...colorKeys()].sort()).toEqual([...COLOR_TOKEN_NAMES].sort())
    expect(JSON.stringify(config)).not.toMatch(/--c-[a-z]/)
    // A name the old palette used compiles to nothing now.
    const css = await compile('text-primary bg-surface-container text-success border-outline-variant')
    expect(css.trim()).toBe('')
  })

  it('leaves the utilities components use today unchanged', async () => {
    const css = await compile('text-sm text-xs font-mono p-2 px-md gap-sm')
    expect(css).toContain('.text-sm { font-size: 0.875rem; line-height: 1.25rem }')
    expect(css).toContain('.text-xs { font-size: 0.75rem; line-height: 1rem }')
    expect(css).toContain('font-family: Consolas, "Cascadia Code", "Courier New", monospace')
    expect(css).toContain('.p-2 { padding: 0.5rem }')
    expect(css).toContain('.px-md { padding-left: 16px; padding-right: 16px }')
    expect(css).toContain('.gap-sm { gap: 8px }')
  })

  it('keeps no override of the old radii or shadows, which nothing uses', async () => {
    const css = await compile('rounded-md shadow-md')
    expect(css).toContain('.rounded-md { border-radius: 0.375rem }')
    expect(css).not.toContain('rgba(0,0,0,0.08)')
  })

  it('exposes the design scales: type, leading, radius, duration, easing, z, shadows', async () => {
    const css = await compile(
      'text-fs-sm leading-lh-read rounded-ui-2xl rounded-s-ui-md duration-dur-3 ease-spring ease-out z-popover ' +
        'shadow-dock shadow-focus-halo font-ui font-code bg-magic-gradient'
    )
    expect(css).toContain('.text-fs-sm { font-size: var(--fs-sm) }')
    expect(css).toContain('.leading-lh-read { line-height: var(--lh-read) }')
    expect(css).toContain('.rounded-ui-2xl { border-radius: var(--r-2xl) }')
    // Tailwind's side utilities still compose with the design's radii.
    expect(css).toMatch(/\.rounded-s-ui-md \{ border-start-start-radius: var\(--r-md\)/)
    expect(css).toContain('.duration-dur-3 { transition-duration: var(--dur-3) }')
    expect(css).toContain('.ease-spring { transition-timing-function: var(--ease-spring) }')
    expect(css).toContain('.ease-out { transition-timing-function: var(--ease-out) }')
    expect(css).toContain('.z-popover { z-index: var(--z-popover) }')
    expect(css).toContain('.font-ui { font-family: var(--font-ui) }')
    expect(css).toContain('.font-code { font-family: var(--font-mono) }')
    expect(css).toContain('.bg-magic-gradient { background-image: var(--magic-gradient) }')
    expect(css).toMatch(/\.shadow-dock \{[^}]*var\(--shadow-dock\)/)
    expect(css).toMatch(/\.shadow-focus-halo \{[^}]*var\(--focus-halo\)/)
  })

  it('stacks a state layer as an image over a control that has its own fill', async () => {
    const css = await compile('state-layer-hover state-layer-active state-layer-selected')
    for (const state of ['hover', 'active', 'selected']) {
      expect(css).toContain(
        `.state-layer-${state} { background-image: linear-gradient(var(--state-${state}), var(--state-${state})) }`
      )
    }
  })

  it('registers no per-design variant (one version of every part outside the shell)', async () => {
    const css = await compile('signal:rounded-ui-lg workbench:rounded-ui-md workbench:hover:bg-accent rounded-ui-lg')
    // The plain utility compiles; the design-prefixed candidates produce nothing.
    expect(css).toContain('.rounded-ui-lg { border-radius: var(--r-lg) }')
    expect(css).not.toContain('data-design')
    expect(css).not.toContain('signal\\:')
    expect(css).not.toContain('workbench\\:')
  })

  it('emits nothing for an opacity modifier on a contract colour (the alpha strategy)', async () => {
    const css = await compile('bg-accent/50')
    expect(css).not.toContain('bg-accent\\/50')
  })
})
