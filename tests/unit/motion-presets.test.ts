import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DESIGN_STYLES } from '@shared/config'
import {
  prefersReducedMotion,
  scrollBehavior
} from '../../src/renderer/src/theme/motion'

/**
 * the motion presets (the measurements, §4).
 *
 * Each preset is one class in theme/motion.css with one implementation: motion is unified on
 * Workbench's set, so nothing in the file is keyed on a design and every design gets the same
 * values. jsdom cannot evaluate a media query or a cascade, so this reads the stylesheet: with
 * reduced motion requested, every preset that animates resolves to `animation: none`, every
 * motion amount (a press scale, a lift, a spring, a drawer's slide) becomes neutral in every
 * design, and the still pictures keep busy states visible. The e2e audit proves the same
 * in Chromium (tests/e2e/design-audit.spec.ts, "reduced motion").
 */

const css = readFileSync(join('src', 'renderer', 'src', 'theme', 'motion.css'), 'utf8')
  .replace(/\r\n/g, '\n')
  .replace(/\/\*[\s\S]*?\*\//g, '')

const mediaStart = css.indexOf('@media (prefers-reduced-motion: reduce)')
const outside = css.slice(0, mediaStart)
const media = css.slice(mediaStart)

/** The rules of a block of CSS with no nesting left in it, keyed by normalised selector. */
function rules(source: string): { selectors: string[]; body: Map<string, string> }[] {
  const out: { selectors: string[]; body: Map<string, string> }[] = []
  for (const [, selector, body] of source.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    out.push({
      selectors: (selector ?? '')
        .split(',')
        .map((s) => s.trim().replace(/\s+/g, ' '))
        .filter((s) => s !== ''),
      body: new Map(
        [...(body ?? '').matchAll(/(-?-?[a-z][a-z0-9-]*)\s*:\s*([^;]+);/g)].map(([, n, v]) => [
          n!,
          v!.trim().replace(/\s+/g, ' ')
        ])
      )
    })
  }
  return out
}

const outsideRules = rules(outside)
const mediaRules = rules(media.slice(media.indexOf('{') + 1))

/**
 * The motion tokens a design gets. There is one rule, on `html[data-design]`, so every design
 * gets the same; a rule keyed on one design fails the "keys nothing on one design" test below.
 */
function designTokens(design: string): Map<string, string> {
  const rule = outsideRules.find((r) => r.selectors.length === 1 && r.selectors[0] === 'html[data-design]')
  expect(rule, `motion.css declares the motion tokens ${design} uses`).toBeDefined()
  return rule!.body
}

/** The tokens that say how far something moves, as opposed to how long or how it eases. */
const AMOUNT = /^--(press-scale-[a-z]+|lift-(chip|card|drop)|spring-hover-scale|swatch-hover-scale|drawer-shift)$/

describe('the motion presets', () => {

  it('keys nothing on one design: no selector names signal, workbench or a skin', () => {
    expect(css).not.toMatch(/data-design='(signal|workbench)'/)
    expect(css).not.toMatch(/data-skin=/)
  })

  it.each(DESIGN_STYLES)("gives %s Workbench's motion tokens", (design) => {
    const tokens = designTokens(design)
    expect(tokens.get('--hover-dur')).toBe('var(--dur-2)')
    expect(tokens.get('--press-scale-icon')).toBe('0.97')
    expect(tokens.get('--press-scale-tool')).toBe('0.97')
    expect(tokens.get('--press-scale-chip')).toBe('0.98')
    expect(tokens.get('--press-scale-nav')).toBe('0.9')
    expect(tokens.get('--press-scale-send')).toBe('0.94')
    expect(tokens.get('--lift-card')).toBe('-2px')
    expect(tokens.get('--lift-drop')).toBe('-2px')
    expect(tokens.get('--swatch-hover-scale')).toBe('1.1')
    expect(tokens.get('--drawer-shift')).toBe('24px')
    expect(tokens.get('--drawer-fade-dur')).toBe('var(--dur-3)')
    expect(tokens.get('--panel-props')).toBe('width, opacity, margin, border-width')
    expect(tokens.get('--focus-dur')).toBe('var(--dur-2)')
    expect(tokens.get('--spin-dur')).toBe('900ms')
  })

  it('enters a toast from the top edge it is anchored to, and sends it back toward it', () => {
    const enter = outsideRules.find((r) => r.selectors.length === 1 && r.selectors[0] === '.motion-toast-in')
    expect(enter?.body.get('--enter-y')).toBe('-12px')
    expect(enter?.body.get('animation-timing-function')).toBe('var(--ease-spring)')
    const exit = outsideRules.find((r) => r.selectors.length === 1 && r.selectors[0] === '.motion-toast-out')
    expect(exit?.body.get('--exit-y')).toBe('-8px')
  })

  it('only refers to keyframes it declares, and declares none it does not use', () => {
    const declared = [...outside.matchAll(/@keyframes ([a-z0-9-]+)/g)].map((m) => m[1]!)
    expect(declared.every((name) => name.startsWith('apa-'))).toBe(true)
    const used = new Set<string>()
    for (const r of outsideRules) {
      for (const property of ['animation', 'animation-name']) {
        const value = r.body.get(property)
        if (value === undefined) continue
        for (const match of value.matchAll(/apa-[a-z0-9-]+/g)) used.add(match[0])
      }
    }
    expect([...used].sort()).toEqual([...new Set(declared)].sort())
  })

  it.each(DESIGN_STYLES)("draws Workbench's busy signals in %s", (design) => {
    // One unkeyed rule each, so the design under test gets exactly these.
    expect(designTokens(design)).toBeDefined()
    // The conic edge that turns through @property --angle, and the rewrite shimmer.
    expect(css).toMatch(/@property --angle \{[^}]*syntax: '<angle>'/)
    expect(css).toMatch(/\n\.motion-generating::after \{[^}]*conic-gradient\(\s*from var\(--angle\)/)
    expect(css).toMatch(/\n\.motion-rewrite \{[^}]*apa-shimmer-text 1\.2s linear infinite/)
    // The status dots bounce; an error shakes, mirrored under rtl.
    expect(css).toMatch(/\n\.motion-dots > \* \{[^}]*apa-bounce 1s/)
    expect(css).toMatch(/\n\.motion-error \{[^}]*apa-shake 360ms/)
    expect(css).toMatch(/@keyframes apa-shake \{[^]*?calc\(-5px \* var\(--dir\)\)/)
    // Signal's hairline, pulse and nudge are gone.
    expect(css).not.toMatch(/apa-dots|apa-nudge|block-size: 2px/)
  })

  it('keeps the rewrite shimmer off a scrolling text field, whose clipped text would not scroll', () => {
    // Chromium paints text clipped to a background at the field's unscrolled position, so a
    // scrolled prompt editor would show its first lines while its scrollbar sat at the end.
    const field = outsideRules.find((r) => r.selectors.includes('textarea.motion-rewrite'))
    expect(field).toBeDefined()
    expect(field!.body.get('color')).toBe('var(--magic-text)')
    expect(field!.body.get('background')).toBe('none')
    expect(field!.body.get('animation')).toBe('none')
    expect(field!.body.get('background-clip') ?? 'border-box').not.toBe('text')
    expect(field!.body.get('-webkit-background-clip') ?? 'border-box').not.toBe('text')
  })
})

describe('with reduced motion requested', () => {
  const reducedTokens = mediaRules.find((r) => r.selectors.length === 1 && r.selectors[0] === 'html[data-design]')
  const none = mediaRules.find((r) => r.body.get('animation') === 'none !important')

  it.each(DESIGN_STYLES)('neutralises every motion amount of %s', (design) => {
    expect(reducedTokens).toBeDefined()
    const amounts = [...designTokens(design).keys()].filter((name) => AMOUNT.test(name))
    expect(amounts.length).toBeGreaterThan(10)
    for (const name of amounts) {
      const neutral = /scale/.test(name) ? '1' : '0px'
      expect(reducedTokens!.body.get(name), name).toBe(neutral)
    }
  })

  it('turns the generating edge and the status dots off too, which animate their parts', () => {
    expect(none!.selectors).toEqual(expect.arrayContaining(['.motion-generating::after', '.motion-dots > *', '.motion-spinner']))
  })

  it('keeps busy states as still pictures instead of hiding them', () => {
    const flat = mediaRules.find((r) => r.selectors.includes('.motion-skeleton') && r.body.has('background'))
    expect(flat?.body.get('background')).toBe('var(--surface-muted) !important')
    const rewrite = mediaRules.find((r) => r.selectors.includes('.motion-rewrite') && r.body.has('color'))
    expect(rewrite?.body.get('color')).toBe('var(--magic-text) !important')
    expect(rewrite?.body.get('background')).toBe('none !important')
    // No preset starts from a held-hidden pose: entrances fill nothing backwards.
    for (const r of outsideRules) {
      const value = r.body.get('animation') ?? r.body.get('animation-fill-mode') ?? ''
      expect(value, r.selectors.join(', ')).not.toMatch(/\b(backwards|both)\b/)
    }
  })
})

describe('motion that JavaScript starts', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  function stubReducedMotion(matches: boolean): void {
    const matchMedia = vi.fn((query: string) => ({
      matches: matches && query === '(prefers-reduced-motion: reduce)',
      media: query
    }))
    vi.stubGlobal('window', { matchMedia })
  }

  it('scrolls smoothly unless the user asked for less motion', () => {
    stubReducedMotion(false)
    expect(prefersReducedMotion()).toBe(false)
    expect(scrollBehavior()).toBe('smooth')
    stubReducedMotion(true)
    expect(prefersReducedMotion()).toBe(true)
    expect(scrollBehavior()).toBe('auto')
  })
})
