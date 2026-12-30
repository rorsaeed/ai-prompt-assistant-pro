import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { z } from 'zod'
import { DESIGN_STYLES } from '@shared/config'
import {
  SIGNAL_ACCENTS,
  WORKBENCH_DERIVED_ACCENTS,
  WORKBENCH_OWN_ACCENTS,
  type SignalAccentId,
  type WorkbenchAccentId
} from '../../src/renderer/src/theme/design-token-data'
import {
  COLOR_TOKEN_GROUPS,
  COLOR_TOKEN_NAMES,
  COMPOSITE_TOKEN_NAMES,
  DESIGN_THEME_IDS,
  THEME_TRAITS,
  designThemeIdOf,
  resolveDesignTokens,
  resolveDesignVariant,
  type ColorMode,
  type ColorTokenName,
  type ColorTokens,
  type DesignVariant
} from '../../src/renderer/src/theme/design-tokens'
import {
  TRANSPARENT,
  compositeOver,
  contrastRatio,
  isPaintableColor,
  parseColor
} from '../../src/renderer/src/theme/srgb'

/**
 * The colour tokens of the two visual identities.
 *
 * - completeness: every design x mode x theme id resolves every contract token;
 * - fidelity: every colour a prototype paints itself comes out of the resolver
 *   as the prototype paints it (the captures in tests/fixtures/design-tokens/),
 *   except the text levels raised in, which must out-contrast it;
 * - readability: the levels those text tokens hold on --surface;
 * - contrast: WCAG AA for every pair the designs draw, in every combination;
 * - distinctness: the two designs' own colours are not the same colours.
 */

const MODES: readonly ColorMode[] = ['light', 'dark']
const AA = 4.5
/** WCAG 1.4.11: user-interface components and meaningful graphics. */
const NON_TEXT = 3

const fixtures = join(dirname(fileURLToPath(import.meta.url)), '..', 'fixtures', 'design-tokens')

const matrixSchema = z.object({
  design: z.string(),
  variants: z.record(z.string(), z.record(z.string(), z.string()))
})
const tokensSchema = z.object({
  design: z.string(),
  theme: z.string(),
  accent: z.string(),
  amoled: z.boolean(),
  contrast: z.boolean(),
  tokens: z.record(z.string(), z.object({ raw: z.string(), css: z.string().optional() }))
})

function readJson(file: string): unknown {
  return JSON.parse(readFileSync(join(fixtures, file), 'utf8'))
}

const signalMatrix = matrixSchema.parse(readJson('signal-matrix.json'))
const workbenchMatrix = matrixSchema.parse(readJson('workbench-matrix.json'))
const signalAmoledContrast = tokensSchema.parse(readJson('signal-dark-amoled-contrast.json'))

function every<T>(fn: (design: (typeof DESIGN_STYLES)[number], mode: ColorMode, theme: string) => T): T[] {
  return DESIGN_STYLES.flatMap((design) =>
    MODES.flatMap((mode) => DESIGN_THEME_IDS.map((theme) => fn(design, mode, theme)))
  )
}

// ── Fixture variants → resolver variants ────────────────────────────────────

function isSignalAccent(id: string): id is SignalAccentId {
  return Object.hasOwn(SIGNAL_ACCENTS, id)
}

function isWorkbenchAccent(id: string): id is WorkbenchAccentId {
  return Object.hasOwn(WORKBENCH_OWN_ACCENTS, id) || Object.hasOwn(WORKBENCH_DERIVED_ACCENTS, id)
}

function variantOf(design: string, key: string): DesignVariant {
  const match = /^(light|dark)\/([a-z]+)((?:\+amoled|\+contrast)*)$/.exec(key)
  if (!match?.[1] || !match[2]) throw new Error(`Unexpected fixture variant: ${key}`)
  const mode = match[1] === 'dark' ? 'dark' : 'light'
  const accent = match[2]
  const switches = match[3] ?? ''
  const surface = switches.includes('+amoled') ? 'amoled' : 'normal'
  const contrast = switches.includes('+contrast') ? 'high' : 'normal'
  if (design === 'signal' && isSignalAccent(accent)) {
    return { design, mode, accent, surface, contrast }
  }
  if (design === 'workbench' && isWorkbenchAccent(accent)) {
    return { design, mode, accent, surface, contrast }
  }
  throw new Error(`Fixture accent ${accent} is not a ${design} accent family`)
}

/**
 * Which contract tokens each prototype colour token becomes (tokens.md §4).
 * A prototype colour that is not listed must be in the dropped table.
 */
const SIGNAL_TOKEN_MAP: Readonly<Record<string, readonly ColorTokenName[]>> = {
  '--bg-app': ['surface-app'],
  '--bg-surface': ['surface'],
  '--bg-raised': ['surface-raised'],
  '--bg-overlay': ['surface-overlay'],
  '--bg-sunken': ['surface-sunken', 'surface-muted'],
  '--bg-inset': ['surface-inset'],
  '--bg-glass': ['surface-glass'],
  '--bg-glass-strong': ['surface-glass-strong'],
  '--fg': ['fg'],
  '--fg-muted': ['fg-muted'],
  '--fg-subtle': ['fg-subtle'],
  '--fg-faint': ['fg-faint'],
  '--line': ['line'],
  '--line-strong': ['line-strong'],
  '--hover': ['state-hover'],
  '--active': ['state-active'],
  '--selected': ['state-selected'],
  '--accent': ['accent', 'accent-pressed', 'magic-start', 'magic-end'],
  '--accent-hover': ['accent-hover'],
  '--accent-ink': ['fg-on-accent'],
  '--accent-text': ['accent-text', 'focus-ring', 'magic-text'],
  '--accent-soft': ['accent-soft', 'accent-softer', 'magic-soft'],
  '--accent-line': ['accent-line'],
  '--accent-glow': ['accent-glow'],
  '--danger': ['danger'],
  '--danger-text': ['danger-text'],
  '--danger-soft': ['danger-soft'],
  '--danger-line': ['danger-line'],
  '--warn-text': ['warning-text'],
  '--warn-soft': ['warning-soft'],
  '--warn-line': ['warning-line'],
  '--ok-text': ['success-text'],
  '--ok-soft': ['success-soft'],
  '--info-text': ['info-text'],
  '--info-soft': ['info-soft'],
  '--inverse-bg': ['surface-inverse'],
  '--inverse-fg': ['fg-inverse'],
  '--scrim': ['scrim'],
  '--syn-key': ['syntax-key', 'syntax-function'],
  '--syn-str': ['syntax-string'],
  '--syn-num': ['syntax-number'],
  '--syn-kw': ['syntax-keyword'],
  '--syn-punct': ['syntax-punct', 'syntax-comment']
}

const WORKBENCH_TOKEN_MAP: Readonly<Record<string, readonly ColorTokenName[]>> = {
  '--bg': ['surface-app', 'fg-inverse'],
  '--surface': ['surface-raised', 'surface-overlay'],
  '--surface-2': ['surface', 'surface-sunken'],
  '--surface-3': ['surface-muted'],
  '--surface-hover': ['state-hover'],
  '--surface-active': ['state-active'],
  '--glass': ['surface-glass', 'surface-glass-strong'],
  '--scrim': ['scrim'],
  '--border': ['line'],
  '--border-strong': ['line-strong'],
  '--text': ['fg', 'surface-inverse'],
  '--text-2': ['fg-muted'],
  '--text-3': ['fg-subtle', 'syntax-punct'],
  '--text-on-accent': ['fg-on-accent'],
  '--accent': ['accent'],
  '--accent-hover': ['accent-hover'],
  '--accent-press': ['accent-pressed'],
  '--accent-soft': ['accent-soft'],
  '--accent-softer': ['accent-softer', 'state-selected'],
  '--accent-text': ['accent-text'],
  '--focus': ['focus-ring'],
  '--magic-a': ['magic-start'],
  '--magic-b': ['magic-end'],
  '--magic-text': ['magic-text'],
  '--magic-soft': ['magic-soft'],
  '--success': ['success-text'],
  '--success-soft': ['success-soft'],
  '--warning': ['warning-text'],
  '--warning-soft': ['warning-soft'],
  '--danger': ['danger', 'danger-text'],
  '--danger-soft': ['danger-soft'],
  '--code-bg': ['surface-inset'],
  '--code-kw': ['syntax-keyword'],
  '--code-str': ['syntax-string'],
  '--code-fn': ['syntax-function', 'syntax-key'],
  '--code-com': ['syntax-comment'],
  '--code-num': ['syntax-number']
}

/** Prototype colours with no contract role, and why (tokens.md §4). */
const DROPPED: Readonly<Record<string, Readonly<Record<string, string>>>> = {
  signal: {},
  workbench: {
    '--bg-sunken': 'declared but painted by no rule; --surface-app and --surface-sunken cover the role'
  }
}

/**
 * Contract tokens deliberately moved off the prototype's colour: the four text levels and the two syntax tokens that
 * follow --fg-subtle. For these the resolver may differ from the painted value
 * only by reading better: it must match or out-contrast it on --surface. The
 * levels themselves are held by the readability tests below.
 */
const RAISED: ReadonlySet<ColorTokenName> = new Set<ColorTokenName>([
  'fg',
  'fg-muted',
  'fg-subtle',
  'fg-faint',
  'syntax-comment',
  'syntax-punct'
])

function expectRaised(actual: string, painted: string, surface: string, label: string): void {
  const now = contrastRatio(actual, surface)
  const was = contrastRatio(painted, surface)
  expect(
    now >= was,
    `${label}: resolver ${actual} (${now.toFixed(2)}) reads worse than the prototype's ${painted} (${was.toFixed(2)})`
  ).toBe(true)
}

function expectSameColor(actual: string, painted: string, label: string): void {
  const a = parseColor(actual)
  const p = parseColor(painted)
  const close =
    Math.abs(a.r - p.r) <= 1 &&
    Math.abs(a.g - p.g) <= 1 &&
    Math.abs(a.b - p.b) <= 1 &&
    Math.abs(a.a - p.a) <= 0.005
  expect(close, `${label}: resolver ${actual}, prototype paints ${painted}`).toBe(true)
}

function checkFidelity(
  variant: DesignVariant,
  painted: Readonly<Record<string, string>>,
  label: string
): number {
  const map = variant.design === 'signal' ? SIGNAL_TOKEN_MAP : WORKBENCH_TOKEN_MAP
  const { colors } = resolveDesignVariant(variant)
  let compared = 0
  for (const [prototypeToken, value] of Object.entries(painted)) {
    if (!isPaintableColor(value)) continue
    const targets = map[prototypeToken]
    if (!targets) {
      expect(
        DROPPED[variant.design]?.[prototypeToken],
        `${label}: ${prototypeToken} is painted but neither mapped nor dropped`
      ).toBeTypeOf('string')
      continue
    }
    for (const target of targets) {
      const pair = `${label} ${prototypeToken} -> ${target}`
      if (RAISED.has(target)) expectRaised(colors[target], value, colors.surface, pair)
      else expectSameColor(colors[target], value, pair)
      compared++
    }
  }
  return compared
}

// ── Composites as Chromium reports them ─────────────────────────────────────

/** OKLCH -> sRGB (CSS Color 4), for Signal's shadow inks. */
function oklchToCss(l: number, c: number, hue: number, alpha: number): string {
  const h = (hue * Math.PI) / 180
  const a = c * Math.cos(h)
  const b = c * Math.sin(h)
  const l1 = (l + 0.3963377774 * a + 0.2158037573 * b) ** 3
  const m1 = (l - 0.1055613458 * a - 0.0638541728 * b) ** 3
  const s1 = (l - 0.0894841775 * a - 1.291485548 * b) ** 3
  const linear = [
    4.0767416621 * l1 - 3.3077115913 * m1 + 0.2309699292 * s1,
    -1.2684380046 * l1 + 2.6097574011 * m1 - 0.3413193965 * s1,
    -0.0041960863 * l1 - 0.7034186147 * m1 + 1.707614701 * s1
  ]
  const [r, g, bl] = linear.map((x) => {
    const v = Math.min(1, Math.max(0, x))
    const encoded = v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055
    return Math.round(encoded * 255)
  })
  return `rgba(${r ?? 0}, ${g ?? 0}, ${bl ?? 0}, ${alpha})`
}

function normaliseOklch(css: string): string {
  return css.replace(
    /oklch\(([\d.]+) ([\d.]+) ([\d.]+)(?: \/ ([\d.]+))?\)/g,
    (_m, l: string, c: string, h: string, a: string | undefined) =>
      oklchToCss(Number(l), Number(c), Number(h), a === undefined ? 1 : Number(a))
  )
}

interface ShadowLayer {
  readonly color: string
  readonly geometry: string
}

function shadowLayers(css: string): ShadowLayer[] {
  return normaliseOklch(css)
    .split(/,(?![^(]*\))/)
    .map((layer) => {
      const trimmed = layer.trim()
      const color = /rgba\([^)]*\)|#[0-9a-f]{6}/.exec(trimmed)?.[0]
      if (!color) throw new Error(`No colour in shadow layer: ${trimmed}`)
      return { color, geometry: trimmed.replace(color, '').replace(/\s+/g, ' ').trim() }
    })
}

function expectSameShadow(actual: string, painted: string, label: string): void {
  const a = shadowLayers(actual)
  const p = shadowLayers(painted)
  expect(a.map((x) => x.geometry), label).toEqual(p.map((x) => x.geometry))
  a.forEach((layer, i) => {
    const other = p[i]
    if (other) expectSameColor(layer.color, other.color, `${label} layer ${i}`)
  })
}

// ── Contrast ────────────────────────────────────────────────────────────────

type ContrastRole =
  | { readonly kind: 'text' }
  | { readonly kind: 'non-text' }
  | { readonly kind: 'backdrop' }
  | { readonly kind: 'exempt'; readonly reason: string }

const TEXT: ContrastRole = { kind: 'text' }
const NON_TEXT_ROLE: ContrastRole = { kind: 'non-text' }
const BACKDROP: ContrastRole = { kind: 'backdrop' }

/**
 * Every contract token's part in the contrast check. A `Record` over the whole
 * contract, so a new token cannot be added without saying how it is checked —
 * or, for the few that are decorative by definition, why it is not.
 */
const CONTRAST_ROLES: Readonly<Record<ColorTokenName, ContrastRole>> = {
  'surface-app': BACKDROP,
  surface: BACKDROP,
  'surface-raised': BACKDROP,
  'surface-overlay': BACKDROP,
  'surface-sunken': BACKDROP,
  'surface-muted': BACKDROP,
  'surface-inset': BACKDROP,
  'surface-glass': BACKDROP,
  'surface-glass-strong': BACKDROP,
  'surface-inverse': BACKDROP,
  fg: TEXT,
  'fg-muted': TEXT,
  'fg-subtle': TEXT,
  'fg-faint': {
    kind: 'exempt',
    reason:
      'decoration and disabled glyphs only, never readable text (tokens.md §2.2); WCAG 1.4.3 exempts inactive components'
  },
  'fg-on-accent': TEXT,
  'fg-inverse': TEXT,
  'fg-on-danger': TEXT,
  line: {
    kind: 'exempt',
    reason:
      'hairline dividers and resting edges; no control is identified by its edge alone (its label, fill or glyph carries it)'
  },
  'line-strong': {
    kind: 'exempt',
    reason: 'emphasised hairlines on hover and outline buttons, which also carry a label'
  },
  'state-hover': BACKDROP,
  'state-active': BACKDROP,
  'state-selected': BACKDROP,
  accent: BACKDROP,
  'accent-hover': BACKDROP,
  'accent-pressed': BACKDROP,
  'accent-text': TEXT,
  'accent-soft': BACKDROP,
  'accent-softer': BACKDROP,
  'accent-line': {
    kind: 'exempt',
    reason:
      'an edge drawn together with a soft accent fill or the focus halo; the focus indicator itself is --focus-ring, checked at 3:1'
  },
  'accent-glow': { kind: 'exempt', reason: 'the colour of a shadow under an accent fill: decoration' },
  'accent-text-inverse': TEXT,
  'focus-ring': NON_TEXT_ROLE,
  'magic-start': {
    kind: 'exempt',
    reason:
      'a gradient stop: it strokes a glyph that always sits beside its --magic-text label (Signal: it is the accent fill)'
  },
  'magic-end': {
    kind: 'exempt',
    reason:
      'a gradient stop: it strokes a glyph that always sits beside its --magic-text label (Signal: it is the accent fill)'
  },
  'magic-text': TEXT,
  'magic-soft': BACKDROP,
  danger: BACKDROP,
  'danger-text': TEXT,
  'danger-soft': BACKDROP,
  'danger-line': {
    kind: 'exempt',
    reason: 'the edge of a field or card in error, always shown with --danger-text explaining it'
  },
  'warning-text': TEXT,
  'warning-soft': BACKDROP,
  'warning-line': {
    kind: 'exempt',
    reason: 'the edge of a control needing attention, always shown with --warning-text explaining it'
  },
  'success-text': TEXT,
  'success-soft': BACKDROP,
  'info-text': TEXT,
  'info-soft': BACKDROP,
  'syntax-key': TEXT,
  'syntax-string': TEXT,
  'syntax-number': TEXT,
  'syntax-keyword': TEXT,
  'syntax-function': TEXT,
  'syntax-comment': TEXT,
  'syntax-punct': TEXT,
  scrim: { kind: 'exempt', reason: 'dims the page behind a dialog; nothing is read on the scrim itself' },
  'glow-start': { kind: 'exempt', reason: 'a faint decorative wash behind the window' },
  'glow-end': { kind: 'exempt', reason: 'a faint decorative wash behind the window' },
  'shadow-umbra': { kind: 'exempt', reason: 'shadow ink: decoration' }
}

const OPAQUE_SURFACES = [
  'surface-app',
  'surface',
  'surface-raised',
  'surface-overlay',
  'surface-sunken',
  'surface-muted',
  'surface-inset'
] as const satisfies readonly ColorTokenName[]

/** The surfaces a translucent layer is laid over when a check composites it. */
const PAGE_SURFACES = ['surface-app', 'surface', 'surface-raised'] as const satisfies readonly ColorTokenName[]

interface Backdrop {
  readonly name: string
  readonly color: string
  /** The contract tokens painted to make this backdrop. */
  readonly tokens: readonly ColorTokenName[]
}

interface ContrastPair {
  readonly fg: ColorTokenName
  readonly on: Backdrop
  readonly min: number
}

function contrastPairs(colors: ColorTokens): ContrastPair[] {
  const plain = (token: ColorTokenName): Backdrop => ({ name: token, color: colors[token], tokens: [token] })
  const layered = (layer: ColorTokenName, under: ColorTokenName): Backdrop => ({
    name: `${layer} over ${under}`,
    color: compositeOver(colors[layer], colors[under]),
    tokens: [layer, under]
  })
  const over = (layers: readonly ColorTokenName[], under: readonly ColorTokenName[]): Backdrop[] =>
    layers.flatMap((layer) => under.map((u) => layered(layer, u)))

  const surfaces = OPAQUE_SURFACES.map(plain)
  const glass = over(['surface-glass', 'surface-glass-strong'], ['surface-app', 'surface'])
  const hover = over(['state-hover'], PAGE_SURFACES)
  const states = over(['state-hover', 'state-active', 'state-selected'], PAGE_SURFACES)
  const pairs: ContrastPair[] = []
  const add = (fg: ColorTokenName, on: readonly Backdrop[], min = AA): void => {
    for (const backdrop of on) pairs.push({ fg, on: backdrop, min })
  }

  // Reading text on every surface, glass panel and state layer it is drawn on.
  for (const fg of ['fg', 'fg-muted'] as const) add(fg, [...surfaces, ...glass, ...states])
  // Tertiary text is not drawn on a pressed or selected layer: there, secondary
  // text steps up to --fg-muted (tokens.md §2.2). Both prototypes' painted
  // --fg-subtle measures 4.07–4.49 on those layers, so the rule is what keeps
  // them at AA without repainting either design.
  add('fg-subtle', [...surfaces, ...glass, ...hover])
  // Accent as text: links, selected icons, checked chips (accent-soft) and
  // Workbench's selected history row (accent-softer).
  add('accent-text', [
    ...surfaces,
    ...states,
    ...over(['accent-soft', 'accent-softer'], PAGE_SURFACES)
  ])
  // Text on the accent fill, resting, hovered and pressed.
  add('fg-on-accent', [plain('accent'), plain('accent-hover'), plain('accent-pressed')])
  add('fg-on-danger', [plain('danger')])
  // Tooltips and toasts.
  add('fg-inverse', [plain('surface-inverse')])
  add('accent-text-inverse', [plain('surface-inverse')])
  // Status and magic text on the page and on its own soft fill.
  for (const [text, soft] of [
    ['danger-text', 'danger-soft'],
    ['warning-text', 'warning-soft'],
    ['success-text', 'success-soft'],
    ['info-text', 'info-soft'],
    ['magic-text', 'magic-soft']
  ] as const) {
    add(text, [...surfaces, ...over([soft], PAGE_SURFACES)])
  }
  // Code: blocks sit on the inset well, editors on the sunken field.
  for (const token of COLOR_TOKEN_GROUPS.syntax) add(token, [plain('surface-inset'), plain('surface-sunken')])
  // The focus outline is drawn outside the control, on the surface around it.
  add('focus-ring', surfaces, NON_TEXT)
  return pairs
}

// ── The tests ───────────────────────────────────────────────────────────────

describe('the token contract', () => {
  it('names every token of tokens.md §2 once', () => {
    expect(new Set(COLOR_TOKEN_NAMES).size).toBe(COLOR_TOKEN_NAMES.length)
    expect(COLOR_TOKEN_NAMES).toHaveLength(58)
    expect(COMPOSITE_TOKEN_NAMES).toHaveLength(8)
  })

  it('covers the ten existing theme ids plus signature, signature first', () => {
    expect(DESIGN_THEME_IDS).toEqual([
      'signature',
      'stitch',
      'ocean',
      'forest',
      'sunset',
      'rose',
      'slate',
      'corporate',
      'high_contrast_light',
      'amoled',
      'winui3'
    ])
    expect(Object.keys(THEME_TRAITS).sort()).toEqual([...DESIGN_THEME_IDS].sort())
  })

  it('reads an unknown theme_name as signature', () => {
    expect(designThemeIdOf('no-such-theme')).toBe('signature')
    expect(designThemeIdOf('')).toBe('signature')
    for (const design of DESIGN_STYLES) {
      for (const mode of MODES) {
        expect(resolveDesignTokens(design, mode, 'no-such-theme')).toEqual(
          resolveDesignTokens(design, mode, 'signature')
        )
      }
    }
  })
})

describe('completeness', () => {
  it('resolves every token to a paintable colour for every design x mode x theme', () => {
    const combos = every((design, mode, theme) => {
      const { colors, composites } = resolveDesignTokens(design, mode, theme)
      for (const token of COLOR_TOKEN_NAMES) {
        const value = colors[token]
        expect(isPaintableColor(value), `${design} ${mode} ${theme} --${token} = ${value}`).toBe(true)
      }
      expect(Object.keys(colors).sort()).toEqual([...COLOR_TOKEN_NAMES].sort())
      for (const name of COMPOSITE_TOKEN_NAMES) {
        const value = composites[name]
        expect(value.length, `${design} ${mode} ${theme} --${name}`).toBeGreaterThan(0)
        expect(value, `${design} ${mode} ${theme} --${name}`).not.toMatch(/var\(|undefined|oklch|color-mix/)
      }
      return 1
    })
    expect(combos).toHaveLength(2 * 2 * 11)
  })
})

describe('fidelity to the prototypes', () => {
  it('captured both prototypes in full', () => {
    expect(signalMatrix.design).toBe('signal')
    expect(Object.keys(signalMatrix.variants)).toHaveLength(21)
    expect(workbenchMatrix.design).toBe('workbench')
    expect(Object.keys(workbenchMatrix.variants)).toHaveLength(8)
    expect(signalAmoledContrast).toMatchObject({ design: 'signal', theme: 'dark', amoled: true, contrast: true })
  })

  for (const [design, matrix] of [
    ['signal', signalMatrix],
    ['workbench', workbenchMatrix]
  ] as const) {
    for (const [key, painted] of Object.entries(matrix.variants)) {
      it(`${design} ${key}: every colour the prototype paints`, () => {
        const compared = checkFidelity(variantOf(design, key), painted, `${design} ${key}`)
        expect(compared).toBeGreaterThan(40)
      })
    }
  }

  it('signal dark + AMOLED + high contrast (what high_contrast_light paints in dark)', () => {
    const painted: Record<string, string> = {}
    for (const [token, entry] of Object.entries(signalAmoledContrast.tokens)) {
      if (entry.css !== undefined) painted[token] = entry.css
    }
    const variant = variantOf('signal', `dark/${signalAmoledContrast.accent}+amoled+contrast`)
    expect(checkFidelity(variant, painted, 'signal dark amoled contrast')).toBeGreaterThan(40)
    expect(resolveDesignTokens('signal', 'dark', 'high_contrast_light').colors).toEqual(
      resolveDesignVariant(variant).colors
    )
  })

  it("workbench's window glow is its painted --app-glow", () => {
    for (const [key, painted] of Object.entries(workbenchMatrix.variants)) {
      const glow = painted['--app-glow']
      expect(glow, key).toBeTypeOf('string')
      const { colors, composites } = resolveDesignVariant(variantOf('workbench', key))
      const backdrop = composites['app-backdrop'].replaceAll('transparent', TRANSPARENT)
      expect(backdrop, key).toBe(`${glow ?? ''}, ${colors['surface-app']}`)
    }
  })

  it('every shadow and the focus halo match what the prototype paints', () => {
    const SIGNAL_SHADOWS = ['shadow-1', 'shadow-2', 'shadow-3', 'shadow-dock'] as const
    for (const [key, painted] of Object.entries(signalMatrix.variants)) {
      const { composites } = resolveDesignVariant(variantOf('signal', key))
      for (const name of SIGNAL_SHADOWS) {
        expectSameShadow(composites[name], painted[`--${name}`] ?? '', `signal ${key} --${name}`)
      }
    }
    for (const [key, painted] of Object.entries(workbenchMatrix.variants)) {
      const { composites } = resolveDesignVariant(variantOf('workbench', key))
      for (const name of ['shadow-1', 'shadow-2', 'shadow-3'] as const) {
        expectSameShadow(composites[name], painted[`--${name}`] ?? '', `workbench ${key} --${name}`)
      }
      expectSameShadow(composites['focus-halo'], painted['--ring'] ?? '', `workbench ${key} --ring`)
    }
  })
})

describe('readability', () => {
  /** What each text level keeps on --surface, in every design, mode and theme. */
  const LEVELS = [
    ['fg', 15],
    ['fg-muted', 12],
    ['fg-subtle', 8],
    ['fg-faint', 4.6]
  ] as const
  const THEMES = [...DESIGN_THEME_IDS, 'custom']

  it('holds every text level well above AA on --surface', () => {
    const failures: string[] = []
    for (const design of DESIGN_STYLES) {
      for (const mode of MODES) {
        for (const theme of THEMES) {
          const { colors } = resolveDesignTokens(design, mode, theme)
          for (const [token, min] of LEVELS) {
            const ratio = contrastRatio(colors[token], colors.surface)
            if (ratio < min) failures.push(`${design} ${mode} ${theme}: --${token} = ${ratio.toFixed(2)} (< ${min})`)
          }
        }
      }
    }
    expect(failures).toEqual([])
  })

  it('keeps the levels apart: each one reads more strongly than the next', () => {
    for (const design of DESIGN_STYLES) {
      for (const mode of MODES) {
        for (const theme of THEMES) {
          const { colors } = resolveDesignTokens(design, mode, theme)
          const ratios = LEVELS.map(([token]) => contrastRatio(colors[token], colors.surface))
          const label = `${design} ${mode} ${theme}`
          // High contrast makes muted text the full ink, so the first step may be level.
          expect(ratios[0], label).toBeGreaterThanOrEqual(ratios[1] ?? 0)
          expect(ratios[1], label).toBeGreaterThan(ratios[2] ?? 0)
          expect(ratios[2], label).toBeGreaterThan(ratios[3] ?? 0)
        }
      }
    }
  })

  it('reads more strongly than the prototypes did, at every text level', () => {
    const painted = [
      ['signal', signalMatrix, ['--fg', '--fg-muted', '--fg-subtle', '--fg-faint']],
      ['workbench', workbenchMatrix, ['--text', '--text-2', '--text-3']]
    ] as const
    const levels = ['fg', 'fg-muted', 'fg-subtle', 'fg-faint'] as const
    let compared = 0
    for (const [design, matrix, tokens] of painted) {
      for (const [key, variant] of Object.entries(matrix.variants)) {
        if (key.includes('+contrast')) continue
        const { colors } = resolveDesignVariant(variantOf(design, key))
        tokens.forEach((prototypeToken, index) => {
          const was = variant[prototypeToken]
          const level = levels[index]
          if (was === undefined || level === undefined) throw new Error(`${design} ${key}: no ${prototypeToken}`)
          expect(
            contrastRatio(colors[level], colors.surface),
            `${design} ${key} --${level}`
          ).toBeGreaterThan(contrastRatio(was, colors.surface))
          compared++
        })
      }
    }
    expect(compared).toBeGreaterThan(80)
  })
})

describe('contrast (WCAG 2.x AA)', () => {
  it('gives every contract token a role, and checks every text, non-text and backdrop token', () => {
    const pairs = contrastPairs(resolveDesignTokens('signal', 'dark', 'signature').colors)
    const foregrounds = new Set(pairs.map((p) => p.fg))
    const backdrops = new Set(pairs.flatMap((p) => p.on.tokens))
    for (const token of COLOR_TOKEN_NAMES) {
      const role = CONTRAST_ROLES[token]
      if (role.kind === 'text' || role.kind === 'non-text') {
        expect(foregrounds.has(token), `--${token} is ${role.kind} but never checked`).toBe(true)
      } else if (role.kind === 'backdrop') {
        expect(backdrops.has(token), `--${token} is a backdrop but nothing is checked on it`).toBe(true)
      } else {
        expect(role.reason.length, `--${token} needs a reason`).toBeGreaterThan(20)
        expect(foregrounds.has(token)).toBe(false)
      }
    }
    for (const pair of pairs) {
      const role = CONTRAST_ROLES[pair.fg]
      expect(pair.min, `--${pair.fg}`).toBe(role.kind === 'non-text' ? NON_TEXT : AA)
    }
  })

  it('clears AA for every pair in every design x mode x theme', () => {
    const failures = every((design, mode, theme) => {
      const { colors } = resolveDesignTokens(design, mode, theme)
      return contrastPairs(colors)
        .map((pair) => ({ pair, ratio: contrastRatio(colors[pair.fg], pair.on.color) }))
        .filter(({ pair, ratio }) => ratio < pair.min)
        .map(
          ({ pair, ratio }) =>
            `${design} ${mode} ${theme}: --${pair.fg} on ${pair.on.name} = ${ratio.toFixed(2)} (< ${pair.min})`
        )
    }).flat()
    expect(failures).toEqual([])
  })
})

describe('distinctness', () => {
  it('the two designs do not share an accent or a surface for signature', () => {
    for (const mode of MODES) {
      const signal = resolveDesignTokens('signal', mode, 'signature').colors
      const workbench = resolveDesignTokens('workbench', mode, 'signature').colors
      // Raised cards are not compared: both prototypes paint them pure white in light mode.
      for (const token of ['accent', 'accent-hover', 'accent-text', 'surface-app', 'surface'] as const) {
        expect(signal[token], `${mode} --${token}`).not.toBe(workbench[token])
      }
      const surfaceSet = (colors: ColorTokens): string =>
        COLOR_TOKEN_GROUPS.surface.map((token) => colors[token]).join(' ')
      expect(surfaceSet(signal), mode).not.toBe(surfaceSet(workbench))
    }
  })

  it('no two theme ids paint the same accent within a design, except the documented pairs', () => {
    // themes.md §1: amoled shares stitch's family, high_contrast_light shares corporate's.
    const shared = new Map([
      ['amoled', 'stitch'],
      ['high_contrast_light', 'corporate']
    ])
    for (const design of DESIGN_STYLES) {
      for (const mode of MODES) {
        const seen = new Map<string, string>()
        for (const theme of DESIGN_THEME_IDS) {
          const accent = resolveDesignTokens(design, mode, theme).colors.accent
          const previous = seen.get(accent)
          if (previous !== undefined) {
            expect(shared.get(theme), `${design} ${mode}: ${theme} repeats ${previous}`).toBe(previous)
          } else {
            seen.set(accent, theme)
          }
        }
      }
    }
  })
})

describe('the rules of themes.md', () => {
  it('amoled is stitch in light mode, and black in dark mode', () => {
    for (const design of DESIGN_STYLES) {
      expect(resolveDesignTokens(design, 'light', 'amoled')).toMatchObject({
        colors: resolveDesignTokens(design, 'light', 'stitch').colors
      })
      const dark = resolveDesignTokens(design, 'dark', 'amoled').colors
      expect(dark['surface-app']).toBe('#000000')
      expect(dark.accent).toBe(resolveDesignTokens(design, 'dark', 'stitch').colors.accent)
    }
  })

  it('turns the window glow off on black surfaces and in high contrast, and only there', () => {
    for (const design of DESIGN_STYLES) {
      for (const mode of MODES) {
        for (const theme of DESIGN_THEME_IDS) {
          const { colors } = resolveDesignTokens(design, mode, theme)
          const traits = THEME_TRAITS[theme]
          const off = traits.contrast === 'high' || (mode === 'dark' && traits.surface === 'amoled')
          const label = `${design} ${mode} ${theme}`
          expect(colors['glow-start'] === TRANSPARENT, label).toBe(off)
          expect(colors['glow-end'] === TRANSPARENT, label).toBe(off)
        }
      }
    }
  })

  it("keeps Workbench's magic pair in every theme and makes Signal's the accent", () => {
    for (const mode of MODES) {
      const reference = resolveDesignTokens('workbench', mode, 'signature').colors
      for (const theme of DESIGN_THEME_IDS) {
        const wb = resolveDesignTokens('workbench', mode, theme).colors
        expect(wb['magic-start'], `${mode} ${theme}`).toBe(reference['magic-start'])
        expect(wb['magic-end'], `${mode} ${theme}`).toBe(reference['magic-end'])
        expect(wb['magic-text'], `${mode} ${theme}`).toBe(reference['magic-text'])
        const s = resolveDesignTokens('signal', mode, theme)
        expect(s.colors['magic-start']).toBe(s.colors.accent)
        expect(s.colors['magic-end']).toBe(s.colors.accent)
        expect(s.composites['magic-gradient']).toBe(
          `linear-gradient(135deg, ${s.colors.accent}, ${s.colors.accent})`
        )
      }
    }
    expect(resolveDesignTokens('workbench', 'light', 'rose').composites['magic-gradient']).toBe(
      'linear-gradient(135deg, #7c3aed, #db2763)'
    )
  })

  it("reproduces the derived values themes.md quotes", () => {
    const wbHigh = (mode: ColorMode): ColorTokens =>
      resolveDesignTokens('workbench', mode, 'high_contrast_light').colors
    // Mixed from the raised --fg, so these follow it.
    expect(wbHigh('light')).toMatchObject({
      'fg-muted': '#0b0c0e',
      'fg-subtle': '#2c2d2f',
      'fg-faint': '#666667',
      line: 'rgba(11, 12, 14, 0.34)',
      'line-strong': 'rgba(11, 12, 14, 0.6)',
      accent: '#0231c9'
    })
    expect(wbHigh('dark')).toMatchObject({
      'surface-app': '#000000',
      surface: '#050506',
      'fg-subtle': '#d4d4d6',
      'fg-faint': '#9a9a9c',
      line: 'rgba(246, 246, 248, 0.34)'
    })
    const cobalt = (mode: ColorMode): ColorTokens => resolveDesignTokens('workbench', mode, 'signature').colors
    expect(cobalt('light')['accent-text-inverse']).toBe('#ced1ec')
    expect(cobalt('dark')['accent-text-inverse']).toBe('#242840')
    expect(cobalt('dark')['accent-line']).toBe('rgba(132, 146, 255, 0.65)')
    expect(cobalt('dark')['accent-glow']).toBe('rgba(132, 146, 255, 0.7)')
    expect(cobalt('light')['state-selected']).toBe(cobalt('light')['accent-softer'])
    expect(resolveDesignTokens('workbench', 'light', 'stitch').colors).toMatchObject({
      accent: '#6e2edc',
      'accent-soft': 'rgba(110, 46, 220, 0.1)',
      'accent-softer': 'rgba(110, 46, 220, 0.055)',
      'focus-ring': '#6e2edc'
    })
    expect(resolveDesignTokens('workbench', 'dark', 'winui3').colors).toMatchObject({
      accent: '#60ccfc',
      'accent-soft': 'rgba(96, 204, 252, 0.15)',
      'focus-ring': '#94dcff'
    })
    const volt = (mode: ColorMode): ColorTokens => resolveDesignTokens('signal', mode, 'signature').colors
    expect(volt('dark')['accent-text-inverse']).toBe('#3f6600')
    expect(volt('light')['accent-text-inverse']).toBe('#b9f55a')
    expect(volt('dark')['accent-pressed']).toBe(volt('dark').accent)
    expect(volt('dark')['glow-start']).toBe('rgba(178, 243, 64, 0.07)')
  })

  it('seeds the main window with the resolved --surface-app (themes.md §6)', () => {
    const app = (design: (typeof DESIGN_STYLES)[number], mode: ColorMode, theme: string): string =>
      resolveDesignTokens(design, mode, theme).colors['surface-app']
    expect(app('signal', 'dark', 'signature')).toBe('#0b0c10')
    expect(app('signal', 'light', 'signature')).toBe('#eeede8')
    expect(app('signal', 'dark', 'amoled')).toBe('#000000')
    expect(app('workbench', 'dark', 'signature')).toBe('#0c0d10')
    expect(app('workbench', 'light', 'signature')).toBe('#f4f4f1')
    expect(app('workbench', 'dark', 'amoled')).toBe('#000000')
  })
})
