import ts from 'typescript'

/**
 * The capability guard's extractor and comparison.
 *
 * A test id reaches the DOM either as a `data-testid` attribute or through a prop that a
 * component forwards to one (`testId="…"`, `testId: '…'`, a `testId = '…'` default). For
 * each, the extractor records the literal values the expression can produce, and for a
 * template or a concatenation its static parts with `*` standing for each dynamic part
 * (`nav-tab-${i}` → `nav-tab-*`).
 */

export interface ExtractedTestIds {
  readonly ids: ReadonlySet<string>
  readonly templates: ReadonlySet<string>
}

export interface TestIdRemoval {
  /** The baseline entry (an id or a template) that no longer exists. */
  readonly id: string
  readonly reason: string
  /** The id or template that now carries the capability. */
  readonly replacement: string
}

export interface TestIdBaseline {
  readonly ids: readonly string[]
  readonly templates: readonly string[]
  readonly removed: readonly TestIdRemoval[]
}

export interface TestIdComparison {
  /** Baseline entries no longer produced and not explained by a removal. */
  readonly missing: readonly string[]
  /** Removals that are malformed: no reason, no replacement, a replacement that does not exist, or an id the baseline never had. */
  readonly invalidRemovals: readonly string[]
}

const TESTID_NAME = /^(?:data-testid|testId|testid|dataTestId|[a-z]\w*TestId)$/

/** Literal and template values one test-id expression can produce. */
function collectValues(expr: ts.Expression, ids: Set<string>, templates: Set<string>): void {
  if (ts.isStringLiteral(expr) || ts.isNoSubstitutionTemplateLiteral(expr)) {
    if (expr.text.trim() !== '') ids.add(expr.text)
    return
  }
  if (ts.isTemplateExpression(expr)) {
    addTemplate([expr.head.text, ...expr.templateSpans.map((s) => s.literal.text)], templates)
    return
  }
  if (ts.isParenthesizedExpression(expr) || ts.isAsExpression(expr) || ts.isSatisfiesExpression(expr)) {
    collectValues(expr.expression, ids, templates)
    return
  }
  if (ts.isConditionalExpression(expr)) {
    collectValues(expr.whenTrue, ids, templates)
    collectValues(expr.whenFalse, ids, templates)
    return
  }
  if (ts.isBinaryExpression(expr)) {
    const op = expr.operatorToken.kind
    if (op === ts.SyntaxKind.QuestionQuestionToken || op === ts.SyntaxKind.BarBarToken) {
      collectValues(expr.left, ids, templates)
      collectValues(expr.right, ids, templates)
    } else if (op === ts.SyntaxKind.AmpersandAmpersandToken) {
      collectValues(expr.right, ids, templates)
    } else if (op === ts.SyntaxKind.PlusToken) {
      addTemplate(concatParts(expr), templates)
    }
  }
}

/** `'a-' + x + '-b'` → ['a-', '-b'] with a dynamic gap between each pair. */
function concatParts(expr: ts.Expression): string[] {
  if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.PlusToken) {
    const left = concatParts(expr.left)
    const right = concatParts(expr.right)
    const joined = [...left.slice(0, -1), `${left[left.length - 1] ?? ''}${right[0] ?? ''}`, ...right.slice(1)]
    return joined
  }
  if (ts.isStringLiteral(expr) || ts.isNoSubstitutionTemplateLiteral(expr)) return [expr.text]
  if (ts.isParenthesizedExpression(expr)) return concatParts(expr.expression)
  return ['', '']
}

function addTemplate(parts: readonly string[], templates: Set<string>): void {
  const pattern = parts.join('*').replace(/\*+/g, '*')
  if (pattern.replace(/\*/g, '').trim().length >= 2) {
    if (pattern.includes('*')) templates.add(pattern)
  }
}

function nameText(name: ts.Node, sf: ts.SourceFile): string {
  if (ts.isIdentifier(name) || ts.isStringLiteral(name)) return name.text
  return name.getText(sf)
}

/** Every test id one source file can produce. */
export function extractTestIds(source: string, fileName = 'source.tsx'): ExtractedTestIds {
  const kind = fileName.endsWith('.tsx') ? ts.ScriptKind.TSX : ts.ScriptKind.TS
  const sf = ts.createSourceFile(fileName, source, ts.ScriptTarget.Latest, true, kind)
  const ids = new Set<string>()
  const templates = new Set<string>()
  const visit = (node: ts.Node): void => {
    if (ts.isJsxAttribute(node) && node.initializer && TESTID_NAME.test(nameText(node.name, sf))) {
      const init = node.initializer
      if (ts.isStringLiteral(init)) collectValues(init, ids, templates)
      else if (ts.isJsxExpression(init) && init.expression) collectValues(init.expression, ids, templates)
    } else if (ts.isPropertyAssignment(node) && TESTID_NAME.test(nameText(node.name, sf))) {
      collectValues(node.initializer, ids, templates)
    } else if (
      (ts.isParameter(node) || ts.isBindingElement(node) || ts.isVariableDeclaration(node)) &&
      node.initializer &&
      ts.isIdentifier(node.name) &&
      TESTID_NAME.test(node.name.text)
    ) {
      collectValues(node.initializer, ids, templates)
    }
    ts.forEachChild(node, visit)
  }
  visit(sf)
  return { ids, templates }
}

/** The union of several files' test ids. */
export function mergeTestIds(parts: readonly ExtractedTestIds[]): ExtractedTestIds {
  const ids = new Set<string>()
  const templates = new Set<string>()
  for (const p of parts) {
    for (const id of p.ids) ids.add(id)
    for (const t of p.templates) templates.add(t)
  }
  return { ids, templates }
}

/** Whether `entry` (an id or a template) is still produced by `current`. */
function produced(entry: string, current: ExtractedTestIds): boolean {
  return current.ids.has(entry) || current.templates.has(entry)
}

/** Compares the recorded baseline with what the renderer produces now. */
export function compareTestIds(baseline: TestIdBaseline, current: ExtractedTestIds): TestIdComparison {
  const known = new Set([...baseline.ids, ...baseline.templates])
  const invalidRemovals: string[] = []
  const explained = new Set<string>()
  for (const r of baseline.removed) {
    if (!known.has(r.id)) invalidRemovals.push(`${r.id}: not in the baseline`)
    else if (r.reason.trim() === '') invalidRemovals.push(`${r.id}: no reason`)
    else if (r.replacement.trim() === '') invalidRemovals.push(`${r.id}: no replacement`)
    else if (!produced(r.replacement, current)) invalidRemovals.push(`${r.id}: replacement "${r.replacement}" is not produced`)
    else explained.add(r.id)
  }
  const missing = [...known].filter((entry) => !produced(entry, current) && !explained.has(entry)).sort()
  return { missing, invalidRemovals }
}

/** Parses testid-baseline.json, tolerating nothing but the documented shape. */
export function parseBaseline(value: unknown): TestIdBaseline {
  const record = (typeof value === 'object' && value !== null ? value : {}) as Record<string, unknown>
  const strings = (v: unknown): string[] =>
    Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []
  const removed = Array.isArray(record.removed) ? record.removed : []
  return {
    ids: strings(record.ids),
    templates: strings(record.templates),
    removed: removed.map((r: unknown) => {
      const item = (typeof r === 'object' && r !== null ? r : {}) as Record<string, unknown>
      return {
        id: typeof item.id === 'string' ? item.id : '',
        reason: typeof item.reason === 'string' ? item.reason : '',
        replacement: typeof item.replacement === 'string' ? item.replacement : ''
      }
    })
  }
}
