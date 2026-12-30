import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { RENDERER_ROOT, TESTID_BASELINE_FILE, listSourceFiles } from '../design/areas'
import {
  compareTestIds,
  extractTestIds,
  mergeTestIds,
  parseBaseline,
  type ExtractedTestIds,
  type TestIdBaseline
} from '../design/testids'

/**
 * the capability guard (Fixed decision 9).
 *
 * tests/design/testid-baseline.json records every `data-testid` the renderer produced when
 * the redesign began. Each must still be produced somewhere in src/renderer/src, in both
 * designs (one component tree, so "somewhere" is both). Removing one needs an entry under
 * `removed` with the reason and the id that now carries the capability.
 *
 * New ids are welcome and need no entry. To record them as well, run
 *   APA_UPDATE_TESTID_BASELINE=1 npx vitest run tests/unit/design-testid-baseline.test.ts
 * which adds what is new and never drops what is missing.
 */

function currentTestIds(): ExtractedTestIds {
  return mergeTestIds(
    listSourceFiles(RENDERER_ROOT).map((file) =>
      extractTestIds(readFileSync(join(RENDERER_ROOT, ...file.split('/')), 'utf8'), file)
    )
  )
}

const set = (ids: readonly string[], templates: readonly string[] = []): ExtractedTestIds => ({
  ids: new Set(ids),
  templates: new Set(templates)
})

describe('the test-id extractor', () => {
  it('reads attributes, forwarded props, defaults, conditionals and templates', () => {
    const source = [
      `function Row({ testId = 'row-default' }: { testId?: string }) {`,
      `  return <li data-testid={testId} />`,
      `}`,
      `const items = [{ label: 'A', testId: 'item-a' }]`,
      `const a = (`,
      `  <div data-testid="panel">`,
      `    <Row testId="row-first" />`,
      `    <i data-testid={open ? 'menu-open' : 'menu-closed'} />`,
      '    <i data-testid={`nav-tab-${index}`} />',
      `    <i data-testid={'pf-bank-' + id + '-chip'} />`,
      `    <i data-testid={kind === 'x' ? 'kind-x' : undefined} />`,
      `  </div>`,
      `)`
    ].join('\n')
    const found = extractTestIds(source)
    expect([...found.ids].sort()).toEqual(
      ['item-a', 'kind-x', 'menu-closed', 'menu-open', 'panel', 'row-default', 'row-first'].sort()
    )
    expect([...found.templates].sort()).toEqual(['nav-tab-*', 'pf-bank-*-chip'])
  })
})

describe('the capability comparison', () => {
  const baseline: TestIdBaseline = { ids: ['a', 'b', 'c'], templates: ['nav-tab-*'], removed: [] }

  it('passes when every recorded id is still produced', () => {
    expect(compareTestIds(baseline, set(['a', 'b', 'c', 'new-one'], ['nav-tab-*']))).toEqual({
      missing: [],
      invalidRemovals: []
    })
  })

  it('fails when an id or a template is no longer produced', () => {
    expect(compareTestIds(baseline, set(['a', 'c'], [])).missing).toEqual(['b', 'nav-tab-*'])
  })

  it('accepts a removal only with a reason and a replacement that exists', () => {
    const withRemoval: TestIdBaseline = {
      ...baseline,
      removed: [{ id: 'b', reason: 'merged into the toolbar menu', replacement: 'toolbar-more' }]
    }
    expect(compareTestIds(withRemoval, set(['a', 'c', 'toolbar-more'], ['nav-tab-*']))).toEqual({
      missing: [],
      invalidRemovals: []
    })
    // The replacement must itself be produced.
    const absent = compareTestIds(withRemoval, set(['a', 'c'], ['nav-tab-*']))
    expect(absent.missing).toEqual(['b'])
    expect(absent.invalidRemovals).toEqual(['b: replacement "toolbar-more" is not produced'])
    // No reason, no replacement, or an id the baseline never had.
    const malformed = compareTestIds(
      {
        ...baseline,
        removed: [
          { id: 'b', reason: '', replacement: 'a' },
          { id: 'c', reason: 'gone', replacement: '' },
          { id: 'zz', reason: 'typo', replacement: 'a' }
        ]
      },
      set(['a'], ['nav-tab-*'])
    )
    expect(malformed.missing).toEqual(['b', 'c'])
    expect(malformed.invalidRemovals).toEqual(['b: no reason', 'c: no replacement', 'zz: not in the baseline'])
  })
})

describe('the renderer keeps every recorded test id', () => {
  it('testid-baseline.json is satisfied by src/renderer/src', () => {
    const raw: unknown = JSON.parse(readFileSync(TESTID_BASELINE_FILE, 'utf8'))
    const baseline = parseBaseline(raw)
    const current = currentTestIds()

    if (process.env.APA_UPDATE_TESTID_BASELINE === '1') {
      const record = (typeof raw === 'object' && raw !== null ? raw : {}) as Record<string, unknown>
      const next = {
        ...record,
        ids: [...new Set([...baseline.ids, ...current.ids])].sort(),
        templates: [...new Set([...baseline.templates, ...current.templates])].sort(),
        removed: baseline.removed
      }
      writeFileSync(TESTID_BASELINE_FILE, `${JSON.stringify(next, null, 2)}\n`, 'utf8')
    }

    expect(baseline.ids.length).toBeGreaterThan(0)
    const result = compareTestIds(baseline, current)
    expect(result.invalidRemovals).toEqual([])
    expect(result.missing, 'test ids no longer produced; restore them or record a removal').toEqual([])
  })
})
