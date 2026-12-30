import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { act, fireEvent, render } from '@testing-library/react'
import { icons as LUCIDE } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { afterEach, describe, expect, it } from 'vitest'
import { defaultConfig, redactConfig, type DesignStyle } from '@shared/config'
import { useConfigStore } from '@/stores/config'
import * as Icons from '@/components/icons'
import { APP_GLYPH, type IconComponent } from '@/components/icon-glyphs/design-icon'

/**
 * every exported icon draws one lucide glyph, the same in every design
 * (the measurements). Only its density (default size, stroke rule) and the
 * magic gradient still follow the design.
 */

const ROOT = join(__dirname, '..', '..')
const read = (rel: string): string => readFileSync(join(ROOT, rel), 'utf8')
const DESIGNS: readonly DesignStyle[] = ['signal', 'workbench']

function setDesign(design: DesignStyle): void {
  useConfigStore.setState({ config: { ...redactConfig(defaultConfig()), design_style: design } })
}

afterEach(() => {
  useConfigStore.setState({ config: null })
})

function iconsOf(mod: Record<string, unknown>): [string, IconComponent][] {
  return Object.entries(mod)
    .filter(([name, value]) => name.endsWith('Icon') && typeof value === 'function')
    .map(([name, value]) => [name, value as IconComponent])
}

const MAIN = iconsOf(Icons)

function iconOf(mod: Record<string, unknown>, name: string): IconComponent {
  const found = iconsOf(mod).find(([n]) => n === name)
  if (!found) throw new Error(`no icon ${name}`)
  return found[1]
}

/** The rendered `<svg>`. */
function markup(Icon: IconComponent, design: DesignStyle, props: Parameters<IconComponent>[0] = {}) {
  setDesign(design)
  const { container, unmount } = render(<Icon {...props} />)
  const svg = container.firstElementChild
  const html = container.innerHTML
  unmount()
  return { svg, html }
}

/** The picture alone: a fixed box and stroke, and the per-render mask id taken out. */
function glyphMarkup(Icon: IconComponent, design: DesignStyle): string {
  return markup(Icon, design, { size: 24, strokeWidth: 2 }).html.replace(
    /apa-knockout-[A-Za-z0-9_-]+/g,
    'apa-knockout'
  )
}

/** The pairs and triples a control swaps between by state. */
const STATE_SETS: readonly (readonly string[])[] = [
  ['PushPinIcon', 'PushPinOutlineIcon'],
  ['StarFilledIcon', 'StarBorderIcon'],
  ['CheckBoxIcon', 'CheckBoxBlankIcon'],
  ['RestoreIcon', 'MaximizeIcon'],
  ['ViewSidebarIcon', 'MenuIcon'],
  ['FolderIcon', 'FolderOpenIcon'],
  ['LightModeIcon', 'DarkModeIcon', 'AutoModeIcon'],
  ['SendIcon', 'StopIcon'],
  // Swapped by state at a call site today, so they must stay distinct too.
  ['PlayArrowIcon', 'PlayCircleIcon'],
  // The filled Stop square must not read as the outline square of Maximize or an empty box.
  ['StopIcon', 'MaximizeIcon'],
  ['StopIcon', 'CheckBoxBlankIcon'],
  ['CheckIcon', 'CheckCircleIcon'],
  ['CheckIcon', 'CopyIcon'],
  ['SearchIcon', 'SearchOffIcon'],
  ['DeleteIcon', 'DeleteForeverIcon', 'DeleteSweepIcon'],
  ['AddIcon', 'AddCircleOutlineIcon'],
  ['PsychologyIcon', 'PsychologyAltIcon'],
  ['PushPinIcon', 'DragHandleIcon'],
  ['UploadFileIcon', 'BlockIcon'],
  ['PersonIcon', 'SmartToyIcon'],
  ['RefreshIcon', 'AutoAwesomeIcon']
]

const MIRRORED = [
  'ChevronRightIcon',
  'ChevronLeftIcon',
  'MenuIcon',
  'ViewSidebarIcon',
  'MoveToFolderIcon'
]

describe('every exported icon, in both designs', () => {
  it('exports CopyIcon under its older name too', () => {
    expect(Icons.ContentCopyIcon).toBe(Icons.CopyIcon)
  })

  it(`renders one decorative stroke <svg> per icon`, () => {
    for (const design of DESIGNS) {
      for (const [name, Icon] of MAIN) {
        const { svg } = markup(Icon, design)
        expect(svg?.tagName.toLowerCase(), name).toBe('svg')
        expect(svg?.getAttribute('aria-hidden'), name).toBe('true')
        expect(svg?.getAttribute('focusable'), name).toBe('false')
        expect(svg?.getAttribute('viewBox'), name).toBe('0 0 24 24')
        expect(svg?.getAttribute('stroke'), name).toBe('currentColor')
        expect(svg?.getAttribute('data-glyph'), name).toBeTruthy()
        expect(svg?.children.length, name).toBeGreaterThan(0)
      }
    }
  })

  it(`draws the same picture in both designs at the same box and stroke`, () => {
    for (const [name, Icon] of MAIN) {
      expect(glyphMarkup(Icon, 'workbench'), name).toBe(glyphMarkup(Icon, 'signal'))
    }
  })

  it('keeps every state pair and triple visibly different within a design', () => {
    for (const design of DESIGNS) {
      for (const members of STATE_SETS) {
        const pictures = members.map((n) => glyphMarkup(iconOf(Icons, n), design))
        expect(new Set(pictures).size, `${members.join(' / ')} in ${design}`).toBe(
          members.length
        )
      }
    }
  })

  it('draws the pinned pin, the favourite star and Stop solid, their counterparts as outlines', () => {
    for (const design of DESIGNS) {
      for (const [solid, outline] of [
        [Icons.PushPinIcon, Icons.PushPinOutlineIcon],
        [Icons.StarFilledIcon, Icons.StarBorderIcon],
        [Icons.StopIcon, Icons.MaximizeIcon]
      ] as const) {
        expect(markup(solid, design).svg?.getAttribute('fill'), design).toBe('currentColor')
        expect(markup(outline, design).svg?.getAttribute('fill'), design).toBe('none')
      }
    }
  })

  it('draws the website-link LanguageIcon as a globe, as Signal did, not a translation glyph', () => {
    for (const design of DESIGNS) {
      expect(markup(Icons.LanguageIcon, design).svg?.getAttribute('data-glyph'), design).toBe(
        'lucide:Globe'
      )
    }
  })
})

describe('size and stroke', () => {
  it("defaults to each design's optical size and keeps an explicit box", () => {
    for (const Icon of [Icons.HomeIcon, Icons.SmartToyIcon, Icons.CheckBoxIcon]) {
      expect(markup(Icon, 'signal').svg?.getAttribute('width')).toBe('16')
      expect(markup(Icon, 'signal').svg?.getAttribute('height')).toBe('16')
      expect(markup(Icon, 'workbench').svg?.getAttribute('width')).toBe('18')
      expect(markup(Icon, 'workbench').svg?.getAttribute('height')).toBe('18')
      for (const design of DESIGNS) {
        const svg = markup(Icon, design, { size: 25 }).svg
        expect(svg?.getAttribute('width')).toBe('25')
        expect(svg?.getAttribute('height')).toBe('25')
      }
    }
  })

  it('follows each design stroke rule for the rendered size, for lucide and app glyphs alike', () => {
    const cases: [DesignStyle, number, string][] = [
      ['signal', 12, '2'],
      ['signal', 16, '1.75'],
      ['signal', 20, '1.6'],
      ['signal', 28, '1.4'],
      ['workbench', 12, '2.5'],
      ['workbench', 18, '1.75'],
      ['workbench', 22, '1.75'],
      ['workbench', 28, '1.5']
    ]
    for (const [design, size, stroke] of cases) {
      for (const Icon of [Icons.HomeIcon, Icons.SmartToyIcon, Icons.CheckBoxIcon]) {
        expect(markup(Icon, design, { size }).svg?.getAttribute('stroke-width')).toBe(stroke)
      }
    }
  })

  it('gives the Send arrow and the caption glyphs their own stroke, and lets a caller override', () => {
    expect(markup(Icons.SendIcon, 'signal').svg?.getAttribute('stroke-width')).toBe('2.3')
    expect(markup(Icons.SendIcon, 'workbench').svg?.getAttribute('stroke-width')).toBe('2.2')
    expect(markup(Icons.MinimizeIcon, 'signal').svg?.getAttribute('stroke-width')).toBe('1.3')
    expect(markup(Icons.RestoreIcon, 'workbench').svg?.getAttribute('stroke-width')).toBe('1.4')
    expect(
      markup(Icons.SendIcon, 'signal', { strokeWidth: 3 }).svg?.getAttribute('stroke-width')
    ).toBe('3')
  })

  it('passes className, style and other SVG attributes through', () => {
    for (const design of DESIGNS) {
      for (const Icon of [Icons.HomeIcon, Icons.CheckBoxIcon]) {
        const svg = markup(Icon, design, {
          className: 'text-accent-text',
          style: { color: 'red' },
          'aria-label': 'x'
        }).svg
        expect(svg?.getAttribute('class')).toContain('text-accent-text')
        expect(svg?.getAttribute('style')).toContain('color: red')
        expect(svg?.getAttribute('aria-label')).toBe('x')
      }
    }
  })
})

describe('right-to-left', () => {
  it('marks exactly the horizontal glyphs spec §2 lists as mirrored', () => {
    for (const design of DESIGNS) {
      const flipped = MAIN.filter(([, Icon]) =>
        markup(Icon, design).svg?.hasAttribute('data-icon-flip')
      ).map(([n]) => n)
      expect(flipped.sort()).toEqual([...MIRRORED].sort())
    }
  })

  it('mirrors a marked glyph under a right-to-left direction in CSS', () => {
    expect(read('src/renderer/src/index.css')).toMatch(
      /svg\[data-icon-flip\]:dir\(rtl\)\s*\{\s*scale:\s*-1 1;/
    )
  })

  it('never wraps a self-mirroring glyph in a second right-to-left mirror, which would cancel it', () => {
    const files = readdirSync(join(ROOT, 'src/renderer/src'), { recursive: true })
      .map(String)
      .filter((f) => f.endsWith('.tsx'))
    const doubled: string[] = []
    for (const file of files) {
      const source = read(join('src/renderer/src', file))
      for (const match of source.matchAll(/className="[^"]*rtl:-scale-x-100[^"]*"/g)) {
        const start = (match.index ?? 0) + match[0].length
        const end = source.indexOf('</', start)
        const inner = source.slice(start, end === -1 ? undefined : end)
        for (const [, name] of inner.matchAll(/<([A-Za-z]+Icon)\b/g)) {
          if (name && MIRRORED.includes(name)) doubled.push(`${file}: ${name}`)
        }
      }
    }
    expect(doubled).toEqual([])
  })

  it('lets a call site keep a horizontal glyph unmirrored', () => {
    for (const design of DESIGNS) {
      const svg = markup(Icons.ChevronLeftIcon, design, { mirror: false }).svg
      expect(svg?.hasAttribute('data-icon-flip')).toBe(false)
      expect(svg?.hasAttribute('mirror')).toBe(false)
    }
  })
})

describe('the checked box', () => {
  it('cuts the tick out of the box, so it shows whatever colour the caller paints the box', () => {
    for (const design of DESIGNS) {
      setDesign(design)
      const { container, unmount } = render(
        <>
          <Icons.CheckBoxIcon size={18} />
          <Icons.CheckBoxIcon size={18} />
        </>
      )
      const svgs = [...container.querySelectorAll('svg')]
      const maskIds = svgs.map((svg) => {
        // No part of the glyph is painted with a fixed colour token over the caller's colour.
        expect(svg.innerHTML).not.toContain('--fg-on-accent')
        expect(svg.getAttribute('data-glyph')).toBe(APP_GLYPH)
        const mask = svg.querySelector('mask')
        expect(mask).not.toBeNull()
        const tick = mask?.querySelector('path')
        expect(tick?.getAttribute('d')).toBe('m9 12 2 2 4-4')
        expect(tick?.getAttribute('stroke')).toBe('black')
        const box = svg.querySelector('rect[fill="currentColor"]')
        const masked = box?.closest('[mask]')
        expect(masked?.getAttribute('mask')).toBe(`url(#${mask?.id ?? ''})`)
        return mask?.id
      })
      unmount()
      expect(new Set(maskIds).size).toBe(2)
    }
  })
})

describe('the magic hook', () => {
  it('strokes with the magic gradient in Workbench, for lucide and app glyphs', () => {
    for (const Icon of [Icons.AutoFixIcon, Icons.ArticleIcon, Icons.CheckBoxIcon]) {
      const svg = markup(Icon, 'workbench', { magic: true }).svg
      const stroke = svg?.getAttribute('stroke') ?? ''
      const id = /^url\(#([A-Za-z0-9_-]+)\)$/.exec(stroke)?.[1]
      expect(id).toBeTruthy()
      const gradient = svg?.querySelector(`linearGradient#${id ?? ''}`)
      expect(gradient?.getAttribute('gradientUnits')).toBe('userSpaceOnUse')
      const stops = [...(gradient?.querySelectorAll('stop') ?? [])].map((s) =>
        s.getAttribute('style')
      )
      expect(stops).toEqual(['stop-color: var(--magic-start);', 'stop-color: var(--magic-end);'])
    }
  })

  it('is a no-op in Signal', () => {
    for (const Icon of [Icons.AutoFixIcon, Icons.CasinoIcon, Icons.SmartToyIcon]) {
      expect(markup(Icon, 'signal', { magic: true }).html).toBe(markup(Icon, 'signal').html)
    }
  })

  it('can be switched on for a subtree, and an icon can opt back out', () => {
    setDesign('workbench')
    const { container } = render(
      <Icons.MagicIconScope>
        <Icons.AutoFixIcon data-testid="a" />
        <Icons.AutoFixIcon data-testid="b" magic={false} />
      </Icons.MagicIconScope>
    )
    expect(container.querySelector('[data-testid="a"]')?.getAttribute('stroke')).toMatch(/^url/)
    expect(container.querySelector('[data-testid="b"]')?.getAttribute('stroke')).toBe(
      'currentColor'
    )
  })
})

describe('switching design', () => {
  it('keeps the glyph and changes only its density, without remounting its parent', () => {
    let mounts = 0
    function Parent(): React.JSX.Element {
      const mounted = useRef(false)
      useEffect(() => {
        if (!mounted.current) {
          mounted.current = true
          mounts += 1
        }
      }, [])
      return (
        <div>
          <input data-testid="draft" defaultValue="" />
          <Icons.MosaicIcon data-testid="icon" />
        </div>
      )
    }
    setDesign('signal')
    const { getByTestId } = render(<Parent />)
    fireEvent.change(getByTestId('draft'), { target: { value: 'unsent text' } })
    expect(getByTestId('icon').getAttribute('data-glyph')).toBe('lucide:LibraryBig')
    expect(getByTestId('icon').getAttribute('width')).toBe('16')

    act(() => setDesign('workbench'))
    expect(getByTestId('icon').getAttribute('data-glyph')).toBe('lucide:LibraryBig')
    expect(getByTestId('icon').getAttribute('width')).toBe('18')
    expect((getByTestId('draft') as HTMLInputElement).value).toBe('unsent text')
    expect(mounts).toBe(1)

    act(() => setDesign('signal'))
    expect(getByTestId('icon').getAttribute('width')).toBe('16')
    expect(mounts).toBe(1)
  })
})

describe('glyph sources', () => {
  const pascal = (kebab: string): string =>
    kebab.replace(/(^|-)([a-z0-9])/g, (_, __: string, c: string) => c.toUpperCase())

  it('draws every glyph from lucide, except the one named app glyph', () => {
    const appUsers: string[] = []
    for (const [name, Icon] of MAIN) {
      const glyph = markup(Icon, 'signal').svg?.getAttribute('data-glyph') ?? ''
      if (glyph === APP_GLYPH) {
        appUsers.push(name)
        continue
      }
      const lucide = /^lucide:([A-Za-z0-9]+)$/.exec(glyph)?.[1]
      const solid = /^([a-z0-9-]+)-solid$/.exec(glyph)?.[1]
      const lucideName = lucide ?? (solid === undefined ? undefined : pascal(solid))
      expect(lucideName, `${name}: ${glyph}`).toBeDefined()
      expect(Object.hasOwn(LUCIDE, lucideName ?? ''), `${name}: ${glyph}`).toBe(true)
    }
    expect(appUsers).toEqual(['CheckBoxIcon'])
  })

  it('keeps no per-design glyph table anywhere in the source or the tests', () => {
    expect(existsSync(join(ROOT, 'src/renderer/src/components/icon-glyphs/prototype-glyphs.ts'))).toBe(
      false
    )
    const banned = ['SIGNAL', 'WORKBENCH'].map((design) => `${design}_GLYPHS`)
    const offenders: string[] = []
    for (const dir of ['src', 'tests']) {
      for (const file of readdirSync(join(ROOT, dir), { recursive: true }).map(String)) {
        if (!/\.(ts|tsx|css|json)$/.test(file)) continue
        const text = read(join(dir, file))
        for (const name of banned) if (text.includes(name)) offenders.push(`${dir}/${file}`)
      }
    }
    expect(offenders).toEqual([])
  })

  it('imports lucide icons one by one, never the whole library', () => {
    for (const file of ['src/renderer/src/components/icons.tsx']) {
      const text = read(file)
      expect(text, file).toMatch(/import \{[^}]+\} from 'lucide-react'/)
      expect(text, file).not.toMatch(/import \* as \w+ from 'lucide-react'/)
      expect(text, file).not.toMatch(/\bicons\b[^\n]*from 'lucide-react'/)
    }
  })
})
