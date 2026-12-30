import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { describe, expect, it } from 'vitest'
import {
  COMPONENTS_ROOT,
  REPO_ROOT,
  RENDERER_ROOT,
  areaPathProblems,
  isUnder,
  listSourceFiles,
  readPending,
  readUseDesignAllowlist,
  readWaiverRegister
} from '../design/areas'
import {
  LEGACY_UTILITY_COLOURS,
  findPhysicalCss,
  findUseDesignCalls,
  hasFocusRing,
  scanSource,
  type Finding,
  type RuleId
} from '../design/conformance'

/**
 * the conformance instrument.
 *
 * Part one proves the scanner bites: small sources with each banned habit and each waiver
 * form, and what the scanner says about them. Part two applies it to every file under
 * src/renderer/src/components that tests/design/pending.json does not list and
 * tests/design/waivers.json does not exempt, and guards Fixed decision 1 (`useDesign()`
 * only in the files tests/design/use-design-allowlist.json names).
 */

const rules = (source: string, file = 'probe.tsx'): RuleId[] => scanSource(source, file).findings.map((f) => f.rule)
const only = (source: string, rule: RuleId, file = 'probe.tsx'): Finding[] =>
  scanSource(source, file).findings.filter((f) => f.rule === rule)

describe('the conformance scanner', () => {
  describe('legacy colour names', () => {
    it('reports a legacy custom property in a style, a class or a CSS string', () => {
      expect(rules(`const a = <div style={{ color: 'var(--c-primary)' }} />`)).toEqual(['legacy-colour'])
      expect(rules('const css = `border: 1px solid var(--c-outline-variant);`', 'probe.ts')).toEqual(['legacy-colour'])
    })

    it('reports the bridged Tailwind utilities but not the contract ones', () => {
      expect(only(`const a = <p className="bg-primary text-on-surface border-outline-variant hover:bg-surface-container" />`, 'legacy-colour')).toHaveLength(4)
      expect(rules(`const a = <p className="bg-surface text-fg text-success-text border-line bg-accent-soft" />`)).toEqual([])
    })

    it('reports the bridge module and the legacy colour record', () => {
      expect(rules(`import { resolveLegacyColors } from '../../theme/legacy-bridge'`, 'probe.ts')).toEqual(['legacy-colour'])
      expect(rules(`const c = resolved.legacy.primary`, 'probe.ts')).toEqual(['legacy-colour'])
      expect(rules(`const { legacy } = useResolvedColors()`, 'probe.ts')).toEqual(['legacy-colour'])
    })
  })

  describe('raw colour literals', () => {
    it('reports hex, colour functions, palette utilities and named colours', () => {
      expect(rules(`const a = '#ff0000'`, 'probe.ts')).toEqual(['raw-colour'])
      expect(rules(`const a = 'rgba(0, 0, 0, 0.5)'`, 'probe.ts')).toEqual(['raw-colour'])
      expect(rules(`const a = 'oklch(0.7 0.1 200)'`, 'probe.ts')).toEqual(['raw-colour'])
      expect(rules(`const a = <i className="bg-[#123456]" />`)).toEqual(['raw-colour'])
      expect(rules(`const a = <i className="text-red-500 bg-white/80 border-gray-200" />`)).toEqual([
        'raw-colour',
        'raw-colour',
        'raw-colour'
      ])
      expect(rules(`const a = <i style={{ color: 'white', border: '1px solid black' }} />`)).toEqual([
        'raw-colour',
        'raw-colour'
      ])
      expect(rules(`const a = <svg><path fill="black" stroke={on ? 'red' : 'currentColor'} /></svg>`)).toEqual([
        'raw-colour',
        'raw-colour'
      ])
    })

    it('leaves tokens, keywords, anchors and comments alone', () => {
      expect(
        rules(
          [
            `// #ff0000 in a comment is not a colour`,
            `/* rgba(0, 0, 0, 1) */`,
            `const a = <a href="#top" style={{ color: 'currentColor', background: 'transparent' }} />`,
            `const b = 'color-mix(in srgb, var(--accent) 20%, transparent)'`,
            `const c = <i className="bg-accent text-fg-on-accent fill-current" />`,
            `const d = <p>Red, white and #1 in JSX text</p>`
          ].join('\n')
        )
      ).toEqual([])
    })
  })

  describe('physical left / right', () => {
    it('reports physical utilities', () => {
      const found = only(
        `const a = <i className="ml-2 pr-4 -mr-1 left-0 right-2 rounded-l-md rounded-tr border-r text-left float-right" />`,
        'physical-direction'
      ).map((f) => f.match)
      expect(found).toEqual(['ml-2', 'pr-4', '-mr-1', 'left-0', 'right-2', 'rounded-l', 'rounded-tr', 'border-r', 'text-left', 'float-right'])
    })

    it('reports physical positioning on the named spacing scale', () => {
      const found = only(
        `const a = <i className="absolute right-xs top-xs -left-sm left-md right-lg left-xl" />`,
        'physical-direction'
      ).map((f) => f.match)
      expect(found).toEqual(['right-xs', '-left-sm', 'left-md', 'right-lg', 'left-xl'])
    })

    it('reports physical inline properties in style objects', () => {
      expect(rules(`const a = <i style={{ marginLeft: 4 }} />`)).toEqual(['physical-direction'])
      expect(rules(`const a = <i style={{ left: 3 }} />`)).toEqual(['physical-direction'])
      expect(rules(`const s: CSSProperties = { right: 0 }`, 'probe.ts')).toEqual(['physical-direction'])
      expect(rules(`const s = { position: 'absolute', left: x }`, 'probe.ts')).toEqual(['physical-direction'])
      expect(rules(`el.style.left = x`, 'probe.ts')).toEqual(['physical-direction'])
      expect(rules(`const a = <i style={{ textAlign: 'right' }} />`)).toEqual(['physical-direction'])
      expect(rules('const css = `.x { margin-left: 4px; left: 0 }`', 'probe.ts')).toEqual([
        'physical-direction',
        'physical-direction'
      ])
    })

    it('leaves logical forms, geometry reads and non-style objects alone', () => {
      expect(
        rules(
          [
            `interface Edge { left: number; right: number }`,
            `const keys = { left: 'ArrowLeft', right: 'ArrowRight' }`,
            `const w = rect.right - rect.left - 2`,
            `const a = <i className="ms-2 pe-4 -me-1 start-0 end-2 rounded-s-md rounded-lg border-e text-start" style={{ insetInlineStart: 0, marginInlineEnd: 4 }} />`
          ].join('\n')
        )
      ).toEqual([])
    })
  })

  describe('pixel font sizes', () => {
    it('reports arbitrary pixel sizes in classes, styles and CSS text', () => {
      expect(rules(`const a = <i className="text-[13px]" />`)).toEqual(['pixel-font-size'])
      expect(rules(`const a = <i style={{ fontSize: 12 }} />`)).toEqual(['pixel-font-size'])
      expect(rules(`const a = <i style={{ fontSize: '12px' }} />`)).toEqual(['pixel-font-size'])
      expect(rules(`const a = <i style={{ fontSize: dense ? 11 : 13 }} />`)).toEqual(['pixel-font-size'])
      expect(rules('const css = `p { font-size: 12px }`', 'probe.ts')).toEqual(['pixel-font-size'])
    })

    it('leaves the type scale alone', () => {
      expect(
        rules(`const a = <i className="text-fs-sm text-[length:var(--fs-sm)]" style={{ fontSize: 'var(--fs-md)' }} />`)
      ).toEqual([])
    })
  })

  describe('outline without a focus-visible ring', () => {
    it('reports an outline removed with nothing in its place', () => {
      expect(rules(`const a = <button className="outline-none" />`)).toEqual(['outline-without-ring'])
      expect(rules(`const a = <button className="focus:outline-none focus:ring-2" />`)).toEqual(['outline-without-ring'])
      expect(rules(`const a = <button className="focus-visible:outline-none" />`)).toEqual(['outline-without-ring'])
      expect(rules(`const a = <input style={{ outline: 'none' }} />`)).toEqual(['outline-without-ring'])
      expect(rules(`const cls = 'outline-none px-2'`, 'probe.ts')).toEqual(['outline-without-ring'])
    })

    it('does not take a ring offset or a ring colour alone for a ring', () => {
      expect(rules(`const a = <button className="outline-none focus-visible:ring-offset-2" />`)).toEqual([
        'outline-without-ring'
      ])
      expect(rules(`const a = <button className="outline-none focus-visible:ring-accent" />`)).toEqual([
        'outline-without-ring'
      ])
      expect(hasFocusRing('focus-visible:ring-focus-ring focus-visible:ring-offset-2', 'visible')).toBe(false)
      expect(hasFocusRing('focus-visible:ring', 'visible')).toBe(true)
      expect(hasFocusRing('focus-visible:ring-2', 'visible')).toBe(true)
      expect(hasFocusRing('focus-visible:ring-[3px]', 'visible')).toBe(true)
      expect(hasFocusRing('focus-visible:ring-[#fff]', 'visible')).toBe(false)
    })

    it('accepts a ring on the element, on an ancestor through focus-within, or in the same declaration', () => {
      expect(
        rules(
          [
            `const a = <button className="outline-none focus-visible:ring-2 focus-visible:ring-focus-ring" />`,
            `const b = <input style={{ outline: 'none' }} className="focus-visible:shadow-focus-halo" />`,
            `const c = <div className="focus-within:ring-2"><span><input className="outline-none" /></span></div>`,
            `const d = 'outline-none focus-visible:outline focus-visible:outline-focus-ring'`,
            `const e = <Menu.Item className="outline-none data-[highlighted]:bg-state-hover" />`
          ].join('\n')
        )
      ).toEqual([])
      expect(hasFocusRing('focus-visible:outline-none', 'visible')).toBe(false)
      expect(hasFocusRing('focus-visible:ring-0', 'visible')).toBe(false)
    })
  })

  describe('waivers', () => {
    it('honours a colour waiver on the same line', () => {
      const result = scanSource(`const BRAND = '#10a37f' // design-waiver(colour): the provider's brand colour is data`, 'probe.ts')
      expect(result.findings).toEqual([])
      expect(result.waivers).toEqual([
        { kind: 'colour', reason: "the provider's brand colour is data", line: 1, target: 1 }
      ])
    })

    it('honours a geometry waiver alone on the line above, in a JSX comment too', () => {
      const source = [
        `const a = (`,
        `  <div>`,
        `    {/* design-waiver(geometry): the playhead follows media time, not reading order */}`,
        `    <i style={{ left: x }} />`,
        `    {/* design-waiver(geometry): the marker sits at its own timestamp */}`,
        `    <i className="left-0" />`,
        `  </div>`,
        `)`,
        `// design-waiver(geometry): a menu placed at the pointer`,
        `const m = { position: 'fixed', left: e.clientX }`
      ].join('\n')
      const result = scanSource(source)
      expect(result.findings).toEqual([])
      expect(result.waivers.map((w) => [w.kind, w.line, w.target])).toEqual([
        ['geometry', 3, 4],
        ['geometry', 5, 6],
        ['geometry', 9, 10]
      ])
    })

    it('rejects a waiver with no reason or an unknown kind, and keeps the violation', () => {
      expect(rules(`const a = '#fff' // design-waiver(colour)`, 'probe.ts')).toEqual(['raw-colour', 'waiver-malformed'])
      expect(rules(`const a = <i className="text-[11px]" /> // design-waiver(font): the dense table needs it`)).toEqual([
        'pixel-font-size',
        'waiver-malformed'
      ])
    })

    it('waives only its own rule, and reports a waiver that silences nothing', () => {
      expect(rules(`const a = '#fff' // design-waiver(geometry): wrong kind for a colour`, 'probe.ts')).toEqual([
        'raw-colour',
        'waiver-unused'
      ])
      expect(rules(`const a = 'var(--c-primary)' // design-waiver(colour): legacy names cannot be waived`, 'probe.ts')).toEqual([
        'legacy-colour',
        'waiver-unused'
      ])
      expect(rules(`// design-waiver(colour): nothing on the next line\nconst a = 1`, 'probe.ts')).toEqual(['waiver-unused'])
    })
  })

  it('finds stylesheet declarations that do not mirror in right-to-left', () => {
    const lines = (css: string): number[] => findPhysicalCss(css).map((f) => f.line)
    // The composer notice's padding kept its wide side on the left in RTL.
    expect(lines('.a {\n  padding: 4px 6px 4px 12px;\n}')).toEqual([2])
    expect(lines('.a { margin: 0 var(--sp-2) 0 6px; }')).toEqual([1])
    expect(lines('.a { color: red; inset: 0 auto 0 0 }')).toEqual([1])
    expect(lines('.a { padding-left: 4px; }\n.b { margin-right: 0 }\n.c { text-align: right; }')).toEqual([1, 2, 3])
    expect(lines('.a { border-left-width: 2px; }')).toEqual([1])
    expect(lines('.a { border-radius: 8px 8px 0 4px; }\n.b { border-radius: 4px 0 !important; }')).toEqual([1, 2])
    // Symmetric shorthands, logical properties, centring offsets, custom properties and comments
    // mirror or say nothing.
    expect(
      lines(
        [
          '.a { padding: 4px; margin: 0 6px; padding: var(--sp-1) var(--sp-3) var(--sp-3); }',
          '.b { padding: calc(1px + 2px) 6px var(--x, 1px 2px) 6px; }',
          '.c { padding-inline: 12px 6px; margin-inline-start: 4px; text-align: start; }',
          '.d { left: 50%; translate: -50% 0; }',
          '.e { border-radius: 8px 8px 0 0; }',
          '.f { border-radius: var(--r-md) / 4px; --x-padding: 1px 2px 3px 4px; }',
          '/* padding: 4px 6px 4px 12px; */'
        ].join('\n')
      )
    ).toEqual([])
  })

  it('finds useDesign() calls, not its import or definition', () => {
    expect(findUseDesignCalls(`import { useDesign } from './design'\nexport function useDesign() { return 'signal' }`, 'probe.ts')).toEqual([])
    expect(findUseDesignCalls(`function A() {\n  const d = useDesign()\n  return d\n}`, 'probe.ts')).toEqual([2])
  })
})

describe('the renderer conforms where it is no longer pending', () => {
  const pending = readPending()
  const register = readWaiverRegister()
  const files = listSourceFiles(COMPONENTS_ROOT)
  const exempt = (file: string): boolean => register.exempt.some((e) => isUnder(file, e.path))
  const isPending = (file: string): boolean => pending.some((entry) => isUnder(file, entry))

  it('pending.json lists existing, well-formed, non-overlapping paths', () => {
    const problems = pending.flatMap((entry) => areaPathProblems(entry))
    expect(problems).toEqual([])
    expect(new Set(pending).size).toBe(pending.length)
    const nested = pending.filter((a) => pending.some((b) => a !== b && isUnder(a, b)))
    expect(nested).toEqual([])
  })

  it('waivers.json exempts existing paths, each with a reason', () => {
    expect(register.total).toBeGreaterThanOrEqual(register.exempt.length)
    for (const entry of register.exempt) {
      expect(areaPathProblems(entry.path)).toEqual([])
      expect(entry.reason.trim().length, `${entry.path} needs a reason`).toBeGreaterThanOrEqual(20)
    }
  })

  it('every scanned file is free of the old habits', () => {
    const report: string[] = []
    for (const file of files) {
      if (isPending(file) || exempt(file)) continue
      const source = readFileSync(join(COMPONENTS_ROOT, ...file.split('/')), 'utf8')
      for (const f of scanSource(source, file).findings) {
        report.push(`components/${file}:${f.line} ${f.rule} ${f.match.slice(0, 80)}`)
      }
    }
    expect(report).toEqual([])
  })

  it('the number of waivers is the recorded total', () => {
    let lineWaivers = 0
    const where: string[] = []
    for (const file of files) {
      if (exempt(file)) continue
      const source = readFileSync(join(COMPONENTS_ROOT, ...file.split('/')), 'utf8')
      for (const w of scanSource(source, file).waivers) {
        lineWaivers++
        where.push(`components/${file}:${w.line} ${w.kind}: ${w.reason}`)
      }
    }
    const actual = register.exempt.length + lineWaivers
    expect(
      actual,
      `tests/design/waivers.json records total ${register.total}; there are ${register.exempt.length} exempt paths and ${lineWaivers} line waivers:\n${where.join('\n')}`
    ).toBe(register.total)
  })

  it('useDesign() is called only in the allow-listed files', () => {
    const allowlist = readUseDesignAllowlist()
    const callers: string[] = []
    for (const file of listSourceFiles(RENDERER_ROOT)) {
      const source = readFileSync(join(RENDERER_ROOT, ...file.split('/')), 'utf8')
      if (findUseDesignCalls(source, file).length > 0) callers.push(`src/renderer/src/${file}`)
    }
    expect(callers.filter((c) => !allowlist.includes(c))).toEqual([])
    // Every entry is a real file that still calls it, so the list never outgrows its use.
    for (const entry of allowlist) {
      expect(existsSync(join(REPO_ROOT, ...entry.split('/'))), `${entry} does not exist`).toBe(true)
      expect(callers, `${entry} no longer calls useDesign(); remove it from the allow-list`).toContain(entry)
    }
  })
})

describe('no legacy colour anywhere', () => {
  it('pending.json is empty: the scan above covers every component file', () => {
    expect(readPending()).toEqual([])
  })

  it('names no legacy colour in any renderer source, inside components or out', () => {
    const report: string[] = []
    for (const file of listSourceFiles(RENDERER_ROOT)) {
      const source = readFileSync(join(RENDERER_ROOT, ...file.split('/')), 'utf8')
      for (const f of scanSource(source, file).findings) {
        if (f.rule === 'legacy-colour') report.push(`src/renderer/src/${file}:${f.line} ${f.match.slice(0, 80)}`)
      }
    }
    expect(report).toEqual([])
  })

  it('tailwind.config.js defines no legacy colour name and references no legacy custom property', async () => {
    const path = join(REPO_ROOT, 'tailwind.config.js')
    const source = readFileSync(path, 'utf8')
    expect(source).not.toMatch(/--c-[a-z]/)
    expect(scanSource(source, 'tailwind.config.js').findings.filter((f) => f.rule === 'legacy-colour')).toEqual([])
    const loaded = (await import(pathToFileURL(path).href)) as {
      default: { theme?: { extend?: { colors?: Record<string, unknown> } } }
    }
    const colours = Object.keys(loaded.default.theme?.extend?.colors ?? {})
    expect(colours.filter((name) => LEGACY_UTILITY_COLOURS.includes(name))).toEqual([])
  })
})

/**
 * the design unification. Only the window arrangement (the title bar, navigation,
 * history and settings panels), colours and themes, and type, radii, shadows, backdrop and
 * density still differ by design. The tokens carry the last three; this guards the first: no
 * component outside the shell, history and settings-panel folders keys a rule on a design, and
 * `useDesign()` stays in the shell, the icon density and the layout table.
 */
describe('per-design code only in the window arrangement', () => {
  const ARRANGEMENT = ['shell', 'history', 'sidebar']

  function cssFiles(dir: string, prefix = ''): string[] {
    return readdirSync(dir).flatMap((name) => {
      const full = join(dir, name)
      const rel = prefix ? `${prefix}/${name}` : name
      if (statSync(full).isDirectory()) return cssFiles(full, rel)
      return name.endsWith('.css') ? [rel] : []
    })
  }

  it('no component stylesheet outside the window arrangement keys a rule on a design', () => {
    const report: string[] = []
    for (const file of cssFiles(COMPONENTS_ROOT)) {
      if (ARRANGEMENT.some((area) => isUnder(file, area))) continue
      const lines = readFileSync(join(COMPONENTS_ROOT, ...file.split('/')), 'utf8').split(/\r?\n/)
      lines.forEach((line, index) => {
        if (/data-design=['"]?(signal|workbench)/.test(line)) report.push(`components/${file}:${index + 1}`)
      })
    }
    expect(report).toEqual([])
  })

  it('every renderer stylesheet mirrors in right-to-left: no physical side, no lopsided four-value shorthand', () => {
    // the shared composer notice, the composer's model and provider chips, the
    // SVG studio's model chip and the Get Apps rows padded one physical side, so their right-to-left
    // layout was not the mirror of the left-to-right one. The class scan above reads no .css.
    const report: string[] = []
    for (const file of cssFiles(RENDERER_ROOT)) {
      const css = readFileSync(join(RENDERER_ROOT, ...file.split('/')), 'utf8')
      for (const f of findPhysicalCss(css)) report.push(`${file}:${f.line} ${f.match}`)
    }
    expect(report).toEqual([])
  })

  it('the useDesign() allow-list names only the arrangement, the icon density and the layout table', () => {
    const allowed = (entry: string): boolean =>
      ARRANGEMENT.some((area) => entry.startsWith(`src/renderer/src/components/${area}/`)) ||
      entry === 'src/renderer/src/components/icon-glyphs/design-icon.tsx' ||
      entry === 'src/renderer/src/theme/layout.ts'
    expect(readUseDesignAllowlist().filter((entry) => !allowed(entry))).toEqual([])
  })
})
