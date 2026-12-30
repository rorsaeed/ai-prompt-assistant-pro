import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DESIGN_SKINS, DESIGN_STYLES } from '@shared/config'
import {
  BODY_TYPE,
  DURATION_TOKENS,
  REDUCED_MOTION_DURATION,
  SKIN_STATIC_OVERRIDES,
  STATIC_TOKENS
} from '../../src/renderer/src/theme/design-static-tokens'
import {
  COMPOSITE_TEMPLATES,
  SKIN_COMPOSITE_TEMPLATES
} from '../../src/renderer/src/theme/design-token-data'
import { COMPOSITE_TOKEN_NAMES, tokenVar } from '../../src/renderer/src/theme/design-tokens'

/**
 * the non-colour tokens reach the page as static CSS
 * (`design-tokens.css`), keyed on `html[data-design]` and, for the composites,
 * `[data-theme]`. JavaScript and tests cannot see CSS, so the typed tables are
 * the source; this proves the stylesheet declares exactly their values.
 */

const css = readFileSync(
  join('src', 'renderer', 'src', 'theme', 'design-tokens.css'),
  'utf8'
).replace(/\r\n/g, '\n')

/** Every top-level rule, keyed by its selector, with its declarations. */
function rules(source: string): Map<string, Map<string, string>> {
  const out = new Map<string, Map<string, string>>()
  const withoutComments = source.replace(/\/\*[\s\S]*?\*\//g, '')
  for (const [, selector, body] of withoutComments.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const key = (selector ?? '').trim().replace(/\s+/g, ' ')
    const declarations = new Map(
      [...(body ?? '').matchAll(/([a-z-]+|--[a-z0-9-]+)\s*:\s*([^;]+);/g)].map(([, name, value]) => [
        name!,
        value!.trim().replace(/\s+/g, ' ')
      ])
    )
    out.set(key, declarations)
  }
  return out
}

const parsed = rules(css)

describe('design-tokens.css', () => {
  it.each(DESIGN_STYLES)('declares exactly the static tokens of %s', (design) => {
    const block = parsed.get(`html[data-design='${design}']`)
    expect(block).toBeDefined()
    expect(Object.fromEntries(block!)).toEqual(STATIC_TOKENS[design])
  })

  it('gives the designs a different type scale, and the same grid and motion', () => {
    expect(STATIC_TOKENS.signal['--fs-lg']).not.toBe(STATIC_TOKENS.workbench['--fs-lg'])
    // Motion is Workbench's in every design: its 380ms longest step and its cubic-bezier spring.
    for (const design of DESIGN_STYLES) {
      expect(STATIC_TOKENS[design]['--dur-4']).toBe('380ms')
      expect(STATIC_TOKENS[design]['--ease-spring']).toBe('cubic-bezier(0.34, 1.4, 0.64, 1)')
    }
    expect(STATIC_TOKENS.signal['--sp-4']).toBe(STATIC_TOKENS.workbench['--sp-4'])
    expect(STATIC_TOKENS.signal['--r-2xl']).toBe(STATIC_TOKENS.workbench['--r-2xl'])
  })

  it.each(DESIGN_STYLES.flatMap((design) => [`${design}:dark`, `${design}:light`]))(
    'declares the composites of %s as COMPOSITE_TEMPLATES gives them',
    (key) => {
      const [design, mode] = key.split(':') as [(typeof DESIGN_STYLES)[number], 'dark' | 'light']
      const block = parsed.get(`html[data-design='${design}'][data-theme='${mode}']`)
      expect(block).toBeDefined()
      const expected = Object.fromEntries(
        COMPOSITE_TOKEN_NAMES.map((name) => [tokenVar(name), COMPOSITE_TEMPLATES[design][mode][name]])
      )
      expect(Object.fromEntries(block!)).toEqual(expected)
    }
  )

  // a skin's block names only what it changes, and outranks its design's block.
  it.each(DESIGN_SKINS)('declares exactly the static overrides of the %s skin', (skin) => {
    const block = parsed.get(`html[data-design][data-skin='${skin}']`)
    expect(block).toBeDefined()
    expect(Object.fromEntries(block!)).toEqual(SKIN_STATIC_OVERRIDES[skin])
    for (const name of Object.keys(SKIN_STATIC_OVERRIDES[skin])) {
      expect(STATIC_TOKENS.signal[name as `--${string}`], name).toBeDefined()
    }
  })

  it.each(DESIGN_SKINS.flatMap((skin) => [`${skin}:dark`, `${skin}:light`]))(
    'declares the composites of the %s skin as SKIN_COMPOSITE_TEMPLATES gives them',
    (key) => {
      const [skin, mode] = key.split(':') as [(typeof DESIGN_SKINS)[number], 'dark' | 'light']
      const block = parsed.get(`html[data-design][data-skin='${skin}'][data-theme='${mode}']`)
      expect(block).toBeDefined()
      const expected = Object.fromEntries(
        COMPOSITE_TOKEN_NAMES.map((name) => [tokenVar(name), SKIN_COMPOSITE_TEMPLATES[skin][mode][name]])
      )
      expect(Object.fromEntries(block!)).toEqual(expected)
    }
  )

  // the unified composer card (composer.css) draws its edge with --shadow-dock
  // alone, so every design's and skin's dock must open with the 1px --line-strong ring.
  it.each([
    ...DESIGN_STYLES.flatMap((design) => [`${design}:dark`, `${design}:light`]),
    ...DESIGN_SKINS.flatMap((skin) => [`${skin}:dark`, `${skin}:light`])
  ])('opens the --shadow-dock of %s with the 1px --line-strong ring that frames the composer card', (key) => {
    const [name, mode] = key.split(':') as [string, 'dark' | 'light']
    const selector = (DESIGN_STYLES as readonly string[]).includes(name)
      ? `html[data-design='${name}'][data-theme='${mode}']`
      : `html[data-design][data-skin='${name}'][data-theme='${mode}']`
    expect(parsed.get(selector)?.get('--shadow-dock')).toMatch(/^var\(--line-strong\) 0px 0px 0px 1px, /)
  })

  it('multiplies horizontal motion by --dir, which flips under rtl', () => {
    expect(parsed.get(':root')?.get('--dir')).toBe('1')
    expect(parsed.get("[dir='rtl']")?.get('--dir')).toBe('-1')
  })

  it.each(DESIGN_STYLES)('sets the body type of %s from its tokens', (design) => {
    const block = parsed.get(`html[data-design='${design}'] body`)
    expect(block?.get('font-size')).toBe(`var(${BODY_TYPE[design].fontSize})`)
    expect(block?.get('line-height')).toBe(`var(${BODY_TYPE[design].lineHeight})`)
  })

  it('gives the two bodies different sizes, so switching design is visible at once', () => {
    expect(STATIC_TOKENS.signal[BODY_TYPE.signal.fontSize]).toBe('13px')
    expect(STATIC_TOKENS.workbench[BODY_TYPE.workbench.fontSize]).toBe('14px')
  })
})

/**
 * moved the reduced-motion block into theme/motion.css, beside the presets it
 * turns off; tests/unit/motion-presets.test.ts proves what it does to them. Here: it still
 * collapses every duration token, and it is still the only such rule in the app.
 */
describe('reduced motion, once and centrally', () => {
  const motionCss = readFileSync(join('src', 'renderer', 'src', 'theme', 'motion.css'), 'utf8').replace(
    /\r\n/g,
    '\n'
  )
  const media = /@media \(prefers-reduced-motion: reduce\) \{([\s\S]*)\}\s*$/.exec(motionCss)?.[1] ?? ''
  const inside = rules(media)

  it('collapses every duration token in both designs', () => {
    const block = inside.get('html[data-design]')
    expect(block).toBeDefined()
    for (const name of DURATION_TOKENS) expect(block!.get(name)).toBe(REDUCED_MOTION_DURATION)
  })

  it('loads after design-tokens.css, so its overrides win at equal specificity', () => {
    const main = readFileSync(join('src', 'renderer', 'src', 'main.tsx'), 'utf8')
    const tokens = main.indexOf("import './theme/design-tokens.css'")
    const motion = main.indexOf("import './theme/motion.css'")
    const index = main.indexOf("import './index.css'")
    expect(tokens).toBeGreaterThan(-1)
    expect(motion).toBeGreaterThan(tokens)
    expect(index).toBeGreaterThan(motion)
  })

  it('stops every animation after one near-instant cycle', () => {
    const block = inside.get('*, *::before, *::after')
    expect(block?.get('animation-duration')).toBe(`${REDUCED_MOTION_DURATION} !important`)
    expect(block?.get('animation-iteration-count')).toBe('1 !important')
    expect(block?.get('transition-duration')).toBe(`${REDUCED_MOTION_DURATION} !important`)
    expect(block?.get('scroll-behavior')).toBe('auto !important')
  })

  it('is the only reduced-motion rule in the app stylesheets', () => {
    const index = readFileSync(join('src', 'renderer', 'src', 'index.css'), 'utf8')
    expect(index).not.toContain('prefers-reduced-motion')
    expect(css).not.toContain('prefers-reduced-motion')
    expect(motionCss.match(/prefers-reduced-motion/g)).toHaveLength(1)
  })
})
