import ts from 'typescript'

/**
 * The design-conformance scanner.
 *
 * `scanSource` reads one renderer source file and reports the habits the two designs
 * replace: a legacy colour name, a raw colour literal, a physical left / right utility or
 * inline property, an arbitrary pixel font size, and an element that removes its outline
 * without giving a focus-visible ring in its place.
 *
 * It works on the TypeScript syntax tree, not on raw lines, so a comment never counts as a
 * violation, an interface field called `left` is not a style, and the context a class string
 * sits in (its element, the ancestors' `focus-within:` rings) is known.
 *
 * Per-line waivers are comments of the form
 *
 *     design-waiver(colour): <reason>     waives a raw colour (data, not styling)
 *     design-waiver(geometry): <reason>   waives a physical left / right (true geometry)
 *
 * on the offending line itself, or alone on the line directly above it (a JSX comment
 * `{ /* … *\/ }` counts as alone). A waiver needs a reason. Nothing else can be waived per
 * line: a legacy name, a pixel font size or a missing focus ring is always fixed in place.
 */

export const RULE_IDS = [
  'legacy-colour',
  'raw-colour',
  'physical-direction',
  'pixel-font-size',
  'outline-without-ring',
  'waiver-malformed',
  'waiver-unused'
] as const
export type RuleId = (typeof RULE_IDS)[number]

/** Each waiver kind and the one rule it may silence. */
export const WAIVER_KINDS = {
  colour: 'raw-colour',
  geometry: 'physical-direction'
} as const satisfies Record<string, RuleId>
export type WaiverKind = keyof typeof WAIVER_KINDS

export interface Finding {
  readonly rule: RuleId
  /** 1-based. */
  readonly line: number
  /** The offending text. */
  readonly match: string
}

export interface LineWaiver {
  readonly kind: WaiverKind
  readonly reason: string
  /** 1-based line of the comment. */
  readonly line: number
  /** 1-based line the waiver applies to. */
  readonly target: number
}

export interface ScanResult {
  /** Violations left after waivers, plus malformed and unused waivers. */
  readonly findings: readonly Finding[]
  /** Every well-formed waiver comment in the file. */
  readonly waivers: readonly LineWaiver[]
}

// ─── patterns ────────────────────────────────────────────────────────────────

/**
 * The legacy Material colour names the old tailwind.config.js mapped to `--c-*`. They were removed
 * them from the config, so a utility built on one paints nothing; the scan still reports it.
 */
export const LEGACY_UTILITY_COLOURS = [
  'primary',
  'on-primary',
  'primary-container',
  'on-primary-container',
  'secondary',
  'on-secondary',
  'secondary-container',
  'on-secondary-container',
  'tertiary',
  'on-tertiary',
  'tertiary-container',
  'on-tertiary-container',
  'error',
  'on-error',
  'error-container',
  'on-error-container',
  'on-surface',
  'on-surface-variant',
  'surface-container',
  'surface-container-highest',
  'outline',
  'outline-variant',
  'shadow',
  'sidebar-bg',
  'card-surface',
  'success'
]

const COLOUR_UTILITY_PREFIX =
  '(?:bg|text|border(?:-[xytrblse])?|ring|ring-offset|fill|stroke|from|via|to|outline|divide|decoration|placeholder|caret|accent|shadow)'

const byLengthDesc = (a: string, b: string): number => b.length - a.length

const LEGACY_VAR = /--c-[a-z][\w-]*/g
const LEGACY_UTILITY = new RegExp(
  `(?<![\\w-])-?${COLOUR_UTILITY_PREFIX}-(?:${[...LEGACY_UTILITY_COLOURS].sort(byLengthDesc).join('|')})(?:\\/\\d+)?(?![\\w-])`,
  'g'
)

const TAILWIND_PALETTE =
  'slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose'
const HEX_COLOUR = /(?<![\w&#])#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3,4})(?![\w-])/g
const COLOUR_FUNCTION = /(?<![\w-])(?:rgba?|hsla?|hwb|oklch|oklab|lab|lch)\(\s*[-+.\d]/gi
const PALETTE_UTILITY = new RegExp(
  `(?<![\\w-])-?${COLOUR_UTILITY_PREFIX}-(?:white|black|(?:${TAILWIND_PALETTE})-\\d{2,3})(?:\\/\\d+)?(?![\\w-])`,
  'g'
)
const NAMED_COLOURS =
  /(?<![\w-])(?:white|black|red|green|blue|yellow|orange|purple|gray|grey|pink|silver|gold|navy|teal|maroon|olive|lime|aqua|fuchsia|cyan|magenta|brown)(?![\w-])/i

/** Physical left / right in a class string or a CSS string. */
const PHYSICAL_IN_STRINGS: readonly RegExp[] = [
  // ml- mr- pl- pr- scroll-ml- …, negative forms included
  /(?<![\w-])-?(?:scroll-)?[mp][lr]-[\w[.]/g,
  // left-0, -right-2, left-1/2, right-[3px], left-full, right-xs (the named spacing scale)
  /(?<![\w-])-?(?:left|right)-(?:\d|\[|(?:px|auto|full|xs|sm|md|lg|xl)(?![\w-]))/g,
  // rounded-l, rounded-tr-md, border-l, border-r-2
  /(?<![\w-])(?:rounded-[lr]|rounded-[tb][lr]|border-[lr])(?=-|(?![\w-]))/g,
  /(?<![\w-])(?:text|float|clear)-(?:left|right)(?![\w-])/g,
  // CSS written as text
  /(?<![\w-])(?:margin|padding|border|scroll-margin|scroll-padding)-(?:left|right)(?![\w-])/g,
  /(?<![\w-])(?:left|right)\s*:\s*-?[\d.]/g,
  /(?<![\w-])text-align\s*:\s*(?:left|right)(?![\w-])/g
]

const PIXEL_FONT_IN_STRINGS: readonly RegExp[] = [
  /(?<![\w-])text-\[\d*\.?\d+px\]/g,
  /(?<![\w-])font-size\s*:\s*\d*\.?\d+px/g
]

/** An outline removed by a class: `outline-none`, `outline-0`, with any variant. */
const OUTLINE_REMOVAL = /(?<![\w-])(?:[\w-]+:)*outline-(?:none|0)(?![\w-])/g

const RING_KINDS = /(?<![\w-])(?:group-|peer-)?focus-(visible|within):(ring|shadow|border|outline)(?:-([\w[\]/.#()%,-]+))?(?![\w-])/g

/**
 * A menu item moved by roving focus shows its focus as the highlighted state the menu
 * library sets, not as `:focus-visible`; a fill or ring on that state is its focus indicator.
 */
const HIGHLIGHT_STATE = /(?<![\w-])data-\[highlighted\]:(?:bg|ring|shadow|outline|border|state-layer)-/

/** True when `text` names a focus ring for `state` (`visible` on the element, `within` on an ancestor). */
export function hasFocusRing(text: string, state: 'visible' | 'within'): boolean {
  for (const m of text.matchAll(RING_KINDS)) {
    if (m[1] !== state) continue
    const kind = m[2]
    const suffix = m[3] ?? ''
    if (kind === 'outline' && (suffix === 'none' || suffix === '0')) continue
    if ((kind === 'ring' || kind === 'border') && suffix === '0') continue
    // A ring draws only with a width: `ring`, `ring-2`, `ring-[3px]`. `ring-offset-*` and a
    // colour alone (`ring-accent`) set a custom property and paint nothing.
    if (kind === 'ring' && suffix !== '' && !/^(?:\d+|\[(?:length:[^\]]+|\d*\.?\d+(?:px|r?em)?)\])$/.test(suffix)) continue
    if (kind === 'shadow' && suffix === 'none') continue
    return true
  }
  return false
}

/** Inline style keys that are always physical. `left` / `right` need a style context. */
const PHYSICAL_STYLE_KEYS = new Set([
  'marginLeft',
  'marginRight',
  'paddingLeft',
  'paddingRight',
  'borderLeft',
  'borderRight',
  'borderLeftWidth',
  'borderRightWidth',
  'borderLeftColor',
  'borderRightColor',
  'borderLeftStyle',
  'borderRightStyle',
  'borderTopLeftRadius',
  'borderTopRightRadius',
  'borderBottomLeftRadius',
  'borderBottomRightRadius',
  'scrollMarginLeft',
  'scrollMarginRight',
  'scrollPaddingLeft',
  'scrollPaddingRight'
])
const AMBIGUOUS_PHYSICAL_KEYS = new Set(['left', 'right'])
const SIDE_VALUED_KEYS = new Set(['textAlign', 'float', 'clear'])

/** Keys that make an object literal recognisably a style object. */
const CSS_HINT_KEYS = new Set([
  'position',
  'top',
  'bottom',
  'width',
  'height',
  'minWidth',
  'maxWidth',
  'minHeight',
  'maxHeight',
  'transform',
  'zIndex',
  'inset',
  'insetInline',
  'insetBlock',
  'margin',
  'padding',
  'display',
  'opacity',
  'pointerEvents',
  'transition',
  'background',
  'backgroundColor',
  'color',
  'border',
  'borderRadius',
  'overflow'
])

const COLOUR_KEY = /^(?:color|background|fill|stroke|outline|border(?:Top|Bottom|Left|Right|Block|Inline)?(?:Start|End)?|boxShadow|textShadow)$|Color$/
const COLOUR_JSX_ATTRIBUTES = new Set(['fill', 'stroke', 'color', 'stopColor', 'floodColor', 'lightingColor'])

const WAIVER = /design-waiver\(([^)]*)\)\s*:?\s*([\s\S]*)$/

// ─── scanner ─────────────────────────────────────────────────────────────────

interface RawFinding {
  rule: RuleId
  pos: number
  match: string
}

function propertyNameText(name: ts.PropertyName | undefined): string | undefined {
  if (!name) return undefined
  if (ts.isIdentifier(name) || ts.isStringLiteral(name) || ts.isNoSubstitutionTemplateLiteral(name)) {
    return name.text
  }
  return undefined
}

function stringValue(node: ts.Node): string | undefined {
  if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) return node.text
  return undefined
}

/** The value expressions a property can resolve to: through parentheses, `? :`, `??` and `||`. */
function valueLeaves(node: ts.Expression): ts.Expression[] {
  if (ts.isParenthesizedExpression(node)) return valueLeaves(node.expression)
  if (ts.isAsExpression(node) || ts.isSatisfiesExpression(node)) return valueLeaves(node.expression)
  if (ts.isConditionalExpression(node)) return [...valueLeaves(node.whenTrue), ...valueLeaves(node.whenFalse)]
  if (
    ts.isBinaryExpression(node) &&
    (node.operatorToken.kind === ts.SyntaxKind.QuestionQuestionToken ||
      node.operatorToken.kind === ts.SyntaxKind.BarBarToken)
  ) {
    return [...valueLeaves(node.left), ...valueLeaves(node.right)]
  }
  return [node]
}

type FunctionLike = ts.FunctionDeclaration | ts.FunctionExpression | ts.ArrowFunction | ts.MethodDeclaration

function isFunctionBoundary(node: ts.Node): node is FunctionLike {
  return (
    ts.isFunctionDeclaration(node) ||
    ts.isFunctionExpression(node) ||
    ts.isArrowFunction(node) ||
    ts.isMethodDeclaration(node)
  )
}

function findAncestor<T extends ts.Node>(node: ts.Node, test: (n: ts.Node) => n is T): T | undefined {
  for (let n: ts.Node | undefined = node.parent; n; n = n.parent) {
    if (test(n)) return n
  }
  return undefined
}

/** The JSX element (opening or self-closing) whose attribute contains `node`, if any. */
function ownerElement(node: ts.Node): ts.JsxOpeningLikeElement | undefined {
  const attribute = findAncestor(node, ts.isJsxAttribute)
  if (!attribute) return undefined
  const owner = attribute.parent.parent
  return ts.isJsxOpeningElement(owner) || ts.isJsxSelfClosingElement(owner) ? owner : undefined
}

/**
 * Whether an outline removed at `node` is replaced by a visible focus ring: on the same
 * element (any of its attributes), on an ancestor element through `focus-within:`, or — for
 * a class string that is not inside JSX — in the same declaration.
 */
function outlineHasReplacement(node: ts.Node, sf: ts.SourceFile): boolean {
  const element = ownerElement(node)
  if (element) {
    const own = element.attributes.getText(sf)
    // `:focus-within` matches the focused element itself, so the element's own counts too.
    if (hasFocusRing(own, 'visible') || hasFocusRing(own, 'within') || HIGHLIGHT_STATE.test(own)) return true
    for (let n: ts.Node | undefined = element.parent; n; n = n.parent) {
      if (ts.isJsxElement(n) && n.openingElement !== element) {
        if (hasFocusRing(n.openingElement.attributes.getText(sf), 'within')) return true
      }
    }
    return false
  }
  for (let n: ts.Node | undefined = node.parent; n && !ts.isSourceFile(n); n = n.parent) {
    if (
      ts.isVariableDeclaration(n) ||
      ts.isPropertyAssignment(n) ||
      ts.isReturnStatement(n) ||
      ts.isExportAssignment(n)
    ) {
      return hasFocusRing(n.getText(sf), 'visible')
    }
  }
  return hasFocusRing(node.getText(sf), 'visible')
}

/** Whether an object literal is recognisably an inline style. */
function isStyleObject(object: ts.ObjectLiteralExpression, sf: ts.SourceFile): boolean {
  for (let n: ts.Node | undefined = object.parent; n && !isFunctionBoundary(n); n = n.parent) {
    if (ts.isJsxAttribute(n)) return n.name.getText(sf) === 'style'
  }
  const typed = (type: ts.TypeNode | undefined): boolean =>
    type !== undefined && /CSSProperties|CSS\.Properties/.test(type.getText(sf))
  const parent = object.parent
  if (ts.isVariableDeclaration(parent) && typed(parent.type)) return true
  if ((ts.isAsExpression(parent) || ts.isSatisfiesExpression(parent)) && typed(parent.type)) return true
  const fn = findAncestor(object, isFunctionBoundary)
  if (fn && typed(fn.type)) return true
  return object.properties.some((p) => {
    const name = propertyNameText(p.name)
    return name !== undefined && CSS_HINT_KEYS.has(name)
  })
}

function scanStringish(raw: string, start: number, out: RawFinding[]): void {
  const each = (re: RegExp, rule: RuleId): void => {
    re.lastIndex = 0
    for (const m of raw.matchAll(re)) out.push({ rule, pos: start + (m.index ?? 0), match: m[0] })
  }
  each(LEGACY_VAR, 'legacy-colour')
  each(LEGACY_UTILITY, 'legacy-colour')
  each(HEX_COLOUR, 'raw-colour')
  each(COLOUR_FUNCTION, 'raw-colour')
  each(PALETTE_UTILITY, 'raw-colour')
  for (const re of PHYSICAL_IN_STRINGS) each(re, 'physical-direction')
  for (const re of PIXEL_FONT_IN_STRINGS) each(re, 'pixel-font-size')
}

function isOutlineRemovalValue(key: string, value: ts.Expression): boolean {
  return valueLeaves(value).some((leaf) => {
    const text = stringValue(leaf)
    const isZero = (ts.isNumericLiteral(leaf) && Number(leaf.text) === 0) || (text !== undefined && /^\s*0(?:px)?\s*$/.test(text))
    if (key === 'outline') return isZero || (text !== undefined && /^\s*none\b/.test(text))
    if (key === 'outlineStyle') return text !== undefined && /^\s*none\b/.test(text)
    if (key === 'outlineWidth') return isZero
    return false
  })
}

interface CommentSpan {
  readonly pos: number
  readonly end: number
}

/**
 * Every comment in the file. The leaf tokens cover all of the source except trivia, so the
 * gaps between consecutive tokens hold only whitespace and comments; JSX text is a token of
 * its own and so never mistaken for a comment.
 */
function collectComments(sf: ts.SourceFile): CommentSpan[] {
  const tokens: ts.Node[] = []
  const visit = (node: ts.Node): void => {
    if (node.kind >= ts.SyntaxKind.FirstJSDocNode && node.kind <= ts.SyntaxKind.LastJSDocNode) return
    const children = node.getChildren(sf)
    if (children.length === 0) {
      if (node.pos !== node.end || node.kind === ts.SyntaxKind.EndOfFileToken) tokens.push(node)
      return
    }
    for (const child of children) visit(child)
  }
  visit(sf)
  const text = sf.getFullText()
  const spans: CommentSpan[] = []
  let gapStart = 0
  for (const token of tokens) {
    const gapEnd = token.getStart(sf)
    if (gapEnd > gapStart) {
      const gap = text.slice(gapStart, gapEnd)
      for (const m of gap.matchAll(/\/\/[^\r\n]*|\/\*[\s\S]*?\*\//g)) {
        const pos = gapStart + (m.index ?? 0)
        spans.push({ pos, end: pos + m[0].length })
      }
    }
    gapStart = Math.max(gapStart, token.end)
  }
  return spans
}

/** Scans one source file. `fileName` decides TSX versus TS parsing. */
export function scanSource(source: string, fileName = 'source.tsx'): ScanResult {
  const kind = fileName.endsWith('.tsx') ? ts.ScriptKind.TSX : ts.ScriptKind.TS
  const sf = ts.createSourceFile(fileName, source, ts.ScriptTarget.Latest, true, kind)
  const lineOf = (pos: number): number => sf.getLineAndCharacterOfPosition(pos).line + 1
  const raw: RawFinding[] = []

  const visit = (node: ts.Node): void => {
    if (
      ts.isStringLiteral(node) ||
      ts.isNoSubstitutionTemplateLiteral(node) ||
      ts.isTemplateHead(node) ||
      ts.isTemplateMiddle(node) ||
      ts.isTemplateTail(node)
    ) {
      const start = node.getStart(sf)
      const text = node.getText(sf)
      scanStringish(text, start, raw)
      OUTLINE_REMOVAL.lastIndex = 0
      for (const m of text.matchAll(OUTLINE_REMOVAL)) {
        if (!outlineHasReplacement(node, sf)) {
          raw.push({ rule: 'outline-without-ring', pos: start + (m.index ?? 0), match: m[0] })
        }
      }
    }

    if (ts.isImportDeclaration(node) && ts.isStringLiteral(node.moduleSpecifier)) {
      if (/legacy-bridge$/.test(node.moduleSpecifier.text)) {
        raw.push({ rule: 'legacy-colour', pos: node.getStart(sf), match: node.moduleSpecifier.text })
      }
    }

    if (ts.isPropertyAccessExpression(node)) {
      const name = node.name.text
      if (name === 'legacy') {
        raw.push({ rule: 'legacy-colour', pos: node.name.getStart(sf), match: node.getText(sf) })
      }
      if (
        (PHYSICAL_STYLE_KEYS.has(name) || AMBIGUOUS_PHYSICAL_KEYS.has(name)) &&
        ts.isPropertyAccessExpression(node.expression) &&
        node.expression.name.text === 'style'
      ) {
        raw.push({ rule: 'physical-direction', pos: node.name.getStart(sf), match: node.getText(sf) })
      }
    }

    if (ts.isBindingElement(node) && ts.isObjectBindingPattern(node.parent)) {
      const name = node.propertyName ? propertyNameText(node.propertyName) : node.name.getText(sf)
      if (name === 'legacy') raw.push({ rule: 'legacy-colour', pos: node.getStart(sf), match: node.getText(sf) })
    }

    if ((ts.isPropertyAssignment(node) || ts.isShorthandPropertyAssignment(node)) && ts.isObjectLiteralExpression(node.parent)) {
      const key = propertyNameText(node.name)
      const value = ts.isPropertyAssignment(node) ? node.initializer : undefined
      const pos = node.getStart(sf)
      if (key !== undefined) {
        if (PHYSICAL_STYLE_KEYS.has(key)) {
          raw.push({ rule: 'physical-direction', pos, match: key })
        } else if (AMBIGUOUS_PHYSICAL_KEYS.has(key) && isStyleObject(node.parent, sf)) {
          raw.push({ rule: 'physical-direction', pos, match: key })
        } else if (SIDE_VALUED_KEYS.has(key) && value) {
          if (valueLeaves(value).some((leaf) => /^(?:left|right)$/.test(stringValue(leaf) ?? ''))) {
            raw.push({ rule: 'physical-direction', pos, match: node.getText(sf) })
          }
        }
        if (key === 'fontSize' && value) {
          const pixel = valueLeaves(value).some(
            (leaf) => ts.isNumericLiteral(leaf) || /^\s*\d*\.?\d+(?:px)?\s*$/.test(stringValue(leaf) ?? '')
          )
          if (pixel) raw.push({ rule: 'pixel-font-size', pos, match: node.getText(sf) })
        }
        if (COLOUR_KEY.test(key) && value) {
          for (const leaf of valueLeaves(value)) {
            const text = stringValue(leaf)
            const named = text !== undefined ? NAMED_COLOURS.exec(text) : null
            if (named) raw.push({ rule: 'raw-colour', pos: leaf.getStart(sf), match: named[0] })
          }
        }
        if ((key === 'outline' || key === 'outlineStyle' || key === 'outlineWidth') && value) {
          if (isOutlineRemovalValue(key, value) && !outlineHasReplacement(node, sf)) {
            raw.push({ rule: 'outline-without-ring', pos, match: node.getText(sf) })
          }
        }
      }
    }

    if (ts.isJsxAttribute(node) && node.initializer) {
      const name = node.name.getText(sf)
      if (COLOUR_JSX_ATTRIBUTES.has(name)) {
        const init = node.initializer
        const expr = ts.isJsxExpression(init) ? init.expression : init
        for (const leaf of expr ? valueLeaves(expr) : []) {
          const text = stringValue(leaf)
          const named = text !== undefined ? NAMED_COLOURS.exec(text) : null
          if (named) raw.push({ rule: 'raw-colour', pos: leaf.getStart(sf), match: named[0] })
        }
      }
    }

    ts.forEachChild(node, visit)
  }
  visit(sf)

  // Waivers.
  const waivers: LineWaiver[] = []
  const problems: RawFinding[] = []
  for (const range of collectComments(sf)) {
    const body = source.slice(range.pos, range.end)
    const inner = body.replace(/^\/\/|^\/\*|\*\/$/g, '')
    const m = WAIVER.exec(inner)
    if (!m) continue
    const kind = (m[1] ?? '').trim()
    const reason = (m[2] ?? '').replace(/\s+/g, ' ').trim()
    if (!Object.hasOwn(WAIVER_KINDS, kind) || reason.length < 8) {
      problems.push({ rule: 'waiver-malformed', pos: range.pos, match: body.trim() })
      continue
    }
    const lineStart = source.lastIndexOf('\n', range.pos - 1) + 1
    const nextBreak = source.indexOf('\n', range.end)
    const lineEnd = nextBreak === -1 ? source.length : nextBreak
    const alone =
      /^\s*\{?\s*$/.test(source.slice(lineStart, range.pos)) && /^\s*\}?\s*$/.test(source.slice(range.end, lineEnd))
    const line = lineOf(range.pos)
    waivers.push({ kind: kind as WaiverKind, reason, line, target: alone ? lineOf(range.end) + 1 : line })
  }

  const used = new Set<LineWaiver>()
  const findings: Finding[] = []
  const seen = new Set<string>()
  for (const f of raw.sort((a, b) => a.pos - b.pos)) {
    const line = lineOf(f.pos)
    const waiver = waivers.find((w) => w.target === line && WAIVER_KINDS[w.kind] === f.rule)
    if (waiver) {
      used.add(waiver)
      continue
    }
    const key = `${f.rule}|${line}|${f.pos}`
    if (seen.has(key)) continue
    seen.add(key)
    findings.push({ rule: f.rule, line, match: f.match })
  }
  for (const p of problems) findings.push({ rule: p.rule, line: lineOf(p.pos), match: p.match })
  for (const w of waivers) {
    if (!used.has(w)) findings.push({ rule: 'waiver-unused', line: w.line, match: `design-waiver(${w.kind})` })
  }
  findings.sort((a, b) => a.line - b.line)
  return { findings, waivers }
}

/** Every `useDesign()` call in a file, as 1-based lines. */
export function findUseDesignCalls(source: string, fileName = 'source.tsx'): number[] {
  const kind = fileName.endsWith('.tsx') ? ts.ScriptKind.TSX : ts.ScriptKind.TS
  const sf = ts.createSourceFile(fileName, source, ts.ScriptTarget.Latest, true, kind)
  const lines: number[] = []
  const visit = (node: ts.Node): void => {
    if (ts.isCallExpression(node)) {
      const callee = node.expression
      const name = ts.isIdentifier(callee)
        ? callee.text
        : ts.isPropertyAccessExpression(callee)
          ? callee.name.text
          : undefined
      if (name === 'useDesign') lines.push(sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1)
    }
    ts.forEachChild(node, visit)
  }
  visit(sf)
  return lines
}

/** A stylesheet declaration that does not mirror in right-to-left: where it is and what it says. */
export interface PhysicalCssFinding {
  readonly line: number
  readonly match: string
}

/** Shorthands whose four values run top, right, bottom, left, physically. */
const FOUR_SIDED_SHORTHAND =
  /(?<![\w-])(?:padding|margin|inset|border-width|border-style|border-color|scroll-padding|scroll-margin)\s*:\s*([^;{}]+?)\s*(?:!important\s*)?(?=[;}]|$)/g
const RADIUS_SHORTHAND = /(?<![\w-])border-radius\s*:\s*([^;{}]+?)\s*(?:!important\s*)?(?=[;}]|$)/g
/** Physical longhands written in a stylesheet. Offsets (`left: 50%` to centre) are not here. */
const PHYSICAL_CSS_LONGHAND =
  /(?<![\w-])(?:(?:margin|padding|border|scroll-margin|scroll-padding)-(?:left|right)(?:-\w+)?\s*:|(?:text-align|float|clear)\s*:\s*(?:left|right)(?![\w-]))/

/** Splits a CSS value on top-level whitespace, keeping `var(--a, b)` and `calc(a + b)` whole. */
function cssValueParts(value: string): string[] {
  const parts: string[] = []
  let depth = 0
  let current = ''
  for (const ch of value.trim()) {
    if (ch === '(') depth++
    if (ch === ')') depth--
    if (/\s/.test(ch) && depth === 0) {
      if (current !== '') parts.push(current)
      current = ''
    } else current += ch
  }
  if (current !== '') parts.push(current)
  return parts
}

/**
 * the declarations in a stylesheet that do not mirror in right-to-left, which the
 * class and string scan above never sees because it reads only `.ts` and `.tsx`: a physical
 * longhand (`padding-left`, `text-align: right`), a four-value shorthand whose right and left
 * values differ (`padding: 4px 6px 4px 12px` keeps 12px on the left in RTL too), and a corner
 * radius that differs between the left and right corners. Comments are ignored.
 */
export function findPhysicalCss(css: string): PhysicalCssFinding[] {
  const blanked = css.replace(/\/\*[\s\S]*?\*\//g, (comment) => comment.replace(/[^\r\n]/g, ' '))
  const findings: PhysicalCssFinding[] = []
  blanked.split(/\r?\n/).forEach((text, index) => {
    const line = index + 1
    const longhand = PHYSICAL_CSS_LONGHAND.exec(text)
    if (longhand !== null) findings.push({ line, match: text.trim() })
    const lopsided =
      [...text.matchAll(FOUR_SIDED_SHORTHAND)].some((m) => {
        const parts = cssValueParts(m[1] ?? '')
        return parts.length === 4 && parts[1] !== parts[3]
      }) ||
      [...text.matchAll(RADIUS_SHORTHAND)].some((m) => {
        const value = m[1] ?? ''
        if (value.includes('/')) return false
        const [topLeft, topRight = topLeft, bottomRight = topLeft, bottomLeft = topRight] = cssValueParts(value)
        return topLeft !== topRight || bottomLeft !== bottomRight
      })
    if (lopsided && longhand === null) findings.push({ line, match: text.trim() })
  })
  return findings
}
