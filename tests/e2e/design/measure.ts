/**
 * In-page measuring functions for the design audit.
 *
 * `measure` is one function: WCAG contrast of every visible text node (a gradient behind text contributes each
 * stop as a candidate backdrop and the worst decides), horizontal overflow, elements outside
 * the viewport, a font-size histogram, and unnamed and pointer-only controls. It takes a `scope` (count only what is inside, or outside, a selector), the
 * base backdrop reads the page's `color-scheme` when `data-theme` is not literally `light` or
 * `dark`, because in the app `data-theme` holds a theme id, and an element inside a
 * horizontal scroller is judged by the part its scroller shows. A 2D canvas
 * painted beneath text (Home's animated background) is a backdrop layer too: the pixels it
 * shows behind the text are read back, and the darkest and the lightest of them decide,
 * so text over a painted canvas is never judged against the page alone.
 *
 * `probeFocus` inspects the element keyboard focus is on: whether it is in scope, its
 * accessible name, and whether focus is visible — the element's, its pseudo-elements' or
 * its nearest ancestors' outline, shadow, border or fill differs between focused and
 * blurred, with transitions suspended so the comparison is not caught mid-animation.
 * `listStops` lists a long list's keyboard stops by kind, so a walk can judge one of each
 * (WalkOptions.sampleList in audit.ts).
 *
 * All three are self-contained (no closure over this module) so Playwright can serialise them
 * into the page with `page.evaluate(fn, arg)`.
 */

export interface AuditScope {
  /** Count only elements inside this selector. */
  readonly within?: string
  /** Count only elements outside this selector. */
  readonly outside?: string
}

export interface ContrastFailure {
  readonly ratio: number
  readonly need: number
  readonly text: string
  readonly fg: string
  readonly bg: string
  readonly px: number
  readonly el: string
}

export interface Measurement {
  readonly theme: string
  readonly design: string
  readonly dir: string
  readonly viewport: readonly [number, number]
  readonly contrast: { readonly textEls: number; readonly fail: number; readonly worst: readonly ContrastFailure[] }
  readonly fontSizes: Readonly<Record<string, number>>
  readonly overflowX: number
  readonly offscreen: readonly string[]
  readonly a11y: {
    readonly interactive: number
    readonly unnamed: number
    readonly unnamedSample: readonly string[]
    readonly pointerOnly: number
    readonly pointerOnlySample: readonly string[]
  }
}

/** Runs in the page. Returns plain JSON. */
export function measure(scope: AuditScope): Measurement {
  type Rgba = [number, number, number, number]
  const cv = document.createElement('canvas')
  cv.width = cv.height = 1
  const cx = cv.getContext('2d', { willReadFrequently: true })
  if (!cx) throw new Error('2d canvas unavailable')
  const parse = (c: string): Rgba => {
    cx.clearRect(0, 0, 1, 1)
    cx.fillStyle = '#000'
    cx.fillStyle = c
    cx.fillRect(0, 0, 1, 1)
    const d = cx.getImageData(0, 0, 1, 1).data
    return [d[0] ?? 0, d[1] ?? 0, d[2] ?? 0, (d[3] ?? 0) / 255]
  }
  const lum = (c: Rgba): number => {
    const f = (v: number): number => {
      v /= 255
      return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4)
    }
    return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2])
  }
  const over = (t: Rgba, b: Rgba): Rgba => {
    const a = t[3]
    return [t[0] * a + b[0] * (1 - a), t[1] * a + b[1] * (1 - a), t[2] * a + b[2] * (1 - a), 1]
  }
  const hex = (c: Rgba): string =>
    '#' + c.slice(0, 3).map((v) => Math.round(v).toString(16).padStart(2, '0')).join('')
  const ratio = (a: Rgba, b: Rgba): number => {
    const l1 = lum(a)
    const l2 = lum(b)
    return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05)
  }
  const inScope = (el: Element): boolean =>
    (!scope.within || el.closest(scope.within) !== null) && (!scope.outside || el.closest(scope.outside) === null)
  const vis = (el: Element): boolean => {
    if (!el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) return false
    const r = el.getBoundingClientRect()
    return r.width > 1 && r.height > 1 && r.bottom > 0 && r.top < innerHeight && r.right > 0 && r.left < innerWidth
  }
  const hasOwnText = (el: Element): boolean =>
    Array.from(el.childNodes).some((x) => x.nodeType === 3 && (x.textContent ?? '').trim().length > 1)
  const classText = (el: Element): string => {
    const cn: unknown = (el as unknown as { className: unknown }).className
    if (typeof cn === 'string') return cn
    const base = (cn as { baseVal?: unknown } | null)?.baseVal
    return typeof base === 'string' ? base : ''
  }
  const label = (el: Element): string => {
    const testid = el.getAttribute('data-testid')
    return (
      el.tagName.toLowerCase() +
      (testid ? '[' + testid + ']' : '') +
      '.' +
      classText(el).split(' ').slice(0, 2).join('.')
    ).slice(0, 64)
  }

  const de = document.documentElement
  const theme = de.dataset.theme ?? ''
  // measure.cjs read `data-theme !== 'light'`; in the app data-theme is a theme id, so the
  // page's color-scheme decides when data-theme is neither 'light' nor 'dark'.
  const scheme = getComputedStyle(de).colorScheme.trim()
  const dark = theme === 'light' ? false : theme === 'dark' ? true : scheme !== 'light'
  const COLOR = /(?:rgba?|hsla?|oklch|oklab|lab|lch|color)\((?:[^()]|\([^()]*\))*\)|#[0-9a-fA-F]{3,8}\b/g

  // Visible 2D canvases. A canvas is painted beneath the siblings that follow it, so its pixels
  // are a layer between its parent's background and any text in those siblings.
  const canvases = Array.from(document.querySelectorAll('canvas'))
    .filter((c) => c !== cv && c.width > 0 && c.height > 0)
    .map((c) => ({ canvas: c, context: c.getContext('2d', { willReadFrequently: true }) }))
    .filter((c): c is { canvas: HTMLCanvasElement; context: CanvasRenderingContext2D } => c.context !== null)
  // The darkest and the lightest pixel a canvas shows behind `el`, judged over `base`.
  const canvasSamples = (
    entry: { canvas: HTMLCanvasElement; context: CanvasRenderingContext2D },
    el: Element,
    base: Rgba
  ): Rgba[] => {
    const cr = entry.canvas.getBoundingClientRect()
    const r = el.getBoundingClientRect()
    const left = Math.max(r.left, cr.left)
    const right = Math.min(r.right, cr.right)
    const top = Math.max(r.top, cr.top)
    const bottom = Math.min(r.bottom, cr.bottom)
    if (right - left < 1 || bottom - top < 1 || cr.width < 1 || cr.height < 1) return []
    const sx = entry.canvas.width / cr.width
    const sy = entry.canvas.height / cr.height
    const x = Math.max(0, Math.floor((left - cr.left) * sx))
    const y = Math.max(0, Math.floor((top - cr.top) * sy))
    const w = Math.max(1, Math.min(entry.canvas.width - x, Math.ceil((right - left) * sx)))
    const h = Math.max(1, Math.min(entry.canvas.height - y, Math.ceil((bottom - top) * sy)))
    let data: Uint8ClampedArray
    try {
      data = entry.context.getImageData(x, y, w, h).data
    } catch {
      return []
    }
    let darkest: Rgba | null = null
    let lightest: Rgba | null = null
    let low = Infinity
    let high = -Infinity
    for (let i = 0; i + 3 < data.length; i += 4) {
      const px: Rgba = [data[i] ?? 0, data[i + 1] ?? 0, data[i + 2] ?? 0, (data[i + 3] ?? 0) / 255]
      if (px[3] < 0.003) continue
      const l = lum(over(px, base))
      if (l < low) {
        low = l
        darkest = px
      }
      if (l > high) {
        high = l
        lightest = px
      }
    }
    return [darkest, lightest].filter((c): c is Rgba => c !== null)
  }

  // Every colour that could sit behind an element. A gradient contributes each of its stops as a
  // candidate, and the worst candidate decides the ratio, so text on a gradient is never excused.
  const backdrops = (el: Element): Rgba[] => {
    const chain: Element[] = []
    for (let n: Element | null = el; n; n = n.parentElement) chain.push(n)
    let cands: Rgba[] = [dark ? [18, 18, 18, 1] : [255, 255, 255, 1]]
    for (let i = chain.length - 1; i >= 0; i--) {
      const node = chain[i]
      if (!node) continue
      const cs = getComputedStyle(node)
      const c = parse(cs.backgroundColor)
      if (c[3] > 0.003) cands = cands.map((b) => over(c, b))
      if (cs.backgroundImage && cs.backgroundImage !== 'none') {
        if (/url\(/.test(cs.backgroundImage) && !/gradient/.test(cs.backgroundImage)) continue
        const stops = (cs.backgroundImage.match(COLOR) ?? []).map(parse)
        if (stops.length) {
          const next: Rgba[] = []
          for (const b of cands) for (const s of stops) next.push(over(s, b))
          cands = next.slice(0, 24)
        }
      }
      // A canvas child of this node that comes before the branch holding `el` is painted under it.
      const branch = chain[i - 1]
      if (!branch) continue
      for (const entry of canvases) {
        if (entry.canvas.parentElement !== node || entry.canvas === branch) continue
        if (!(entry.canvas.compareDocumentPosition(branch) & Node.DOCUMENT_POSITION_FOLLOWING)) continue
        const first = cands[0]
        if (!first) continue
        const samples = canvasSamples(entry, el, first)
        if (!samples.length) continue
        const next: Rgba[] = []
        for (const b of cands) for (const s of samples) next.push(over(s, b))
        cands = next.slice(0, 24)
      }
    }
    return cands
  }
  const opacityOf = (el: Element): number => {
    let o = 1
    for (let n: Element | null = el; n; n = n.parentElement) o *= parseFloat(getComputedStyle(n).opacity || '1')
    return o
  }

  const all = Array.from(document.querySelectorAll('body *')).filter((el) => vis(el) && inScope(el))

  let textEls = 0
  const bad: ContrastFailure[] = []
  const sizes: Record<string, number> = {}
  for (const el of all) {
    if (!hasOwnText(el)) continue
    const cs = getComputedStyle(el)
    const size = parseFloat(cs.fontSize)
    const bucket = String(Math.round(size * 2) / 2)
    sizes[bucket] = (sizes[bucket] ?? 0) + 1
    // WCAG 1.4.3 exempts an inactive control's text. The kit's checkbox and radio put their text beside
    // the disabled input, not inside it, and mark the label instead ( first disabled choice).
    if (el.closest(':disabled,[aria-disabled="true"],[disabled],.kit-check-label[data-disabled="true"]')) continue
    const r = el.getBoundingClientRect()
    const hit = document.elementFromPoint(
      Math.min(innerWidth - 1, Math.max(0, r.left + r.width / 2)),
      Math.min(innerHeight - 1, Math.max(0, r.top + r.height / 2))
    )
    if (hit && hit !== el && !el.contains(hit) && !hit.contains(el)) continue // covered by something else
    const op = opacityOf(el)
    if (op < 0.2) continue
    // Gradient-clipped text has a transparent fill; its colour is the gradient, not `color`.
    if (cs.webkitTextFillColor && parse(cs.webkitTextFillColor)[3] < 0.05) continue
    const fgRaw = parse(cs.color)
    fgRaw[3] *= op
    let worst = 99
    let wbg: Rgba = [0, 0, 0, 1]
    let wfg: Rgba = [0, 0, 0, 1]
    for (const bg of backdrops(el)) {
      const fg = over(fgRaw, bg)
      const q = ratio(fg, bg)
      if (q < worst) {
        worst = q
        wbg = bg
        wfg = fg
      }
    }
    const weight = parseInt(cs.fontWeight, 10) || 400
    const need = size >= 24 || (size >= 18.66 && weight >= 700) ? 3 : 4.5
    textEls++
    if (worst < need) {
      bad.push({
        ratio: +worst.toFixed(2),
        need,
        text: (el.textContent ?? '').trim().slice(0, 32),
        fg: hex(wfg),
        bg: hex(wbg),
        px: size,
        el: label(el)
      })
    }
  }
  bad.sort((a, b) => a.ratio - b.ratio)

  const interactive = Array.from(
    document.querySelectorAll(
      'button,[role="button"],a[href],input:not([type=hidden]),select,textarea,[role="tab"],[role="menuitem"],[role="switch"],[role="checkbox"],[role="radio"]'
    )
  ).filter((el) => vis(el) && inScope(el))
  const nameOf = (el: Element): string => {
    const labelledBy = el.getAttribute('aria-labelledby')
    const labels = (el as HTMLInputElement).labels
    return (
      (el.getAttribute('aria-label') ?? '').trim() ||
      (labelledBy ? (document.getElementById(labelledBy.split(' ')[0] ?? '')?.textContent ?? '') : '') ||
      ((el as HTMLElement).innerText ?? '').trim() ||
      (labels && labels.length ? (labels[0]?.textContent ?? '').trim() : '') ||
      (el.getAttribute('placeholder') ?? '')
    )
  }
  const unnamed = interactive.filter((el) => !nameOf(el) && !((el as HTMLElement).title ?? '').trim())
  const semantic = 'button,a[href],input,select,textarea,summary,label,[role],[tabindex],[contenteditable],details'
  const pointerOnly = all.filter((el) => getComputedStyle(el).cursor === 'pointer' && !el.closest(semantic))
  const pointerSet = new Set(pointerOnly)
  const pointerTop = pointerOnly.filter((el) => !el.parentElement || !pointerSet.has(el.parentElement))

  // An element inside a horizontal scroller (a row of chips) shows only the part its scroller
  // does; the rest is scrolled content, not content outside the window. The scroller itself
  // is still measured, so a row that leaves the window is still reported.
  const visibleSpan = (el: Element): [number, number] => {
    const r = el.getBoundingClientRect()
    let left = r.left
    let right = r.right
    for (let p = el.parentElement; p && p !== document.body && p !== de; p = p.parentElement) {
      const ox = getComputedStyle(p).overflowX
      if (ox === 'auto' || ox === 'scroll') {
        const pr = p.getBoundingClientRect()
        left = Math.max(left, pr.left)
        right = Math.min(right, pr.right)
      }
    }
    return [left, right]
  }
  const offscreen = all.filter((el) => {
    const r = el.getBoundingClientRect()
    if (!(r.width > 20 && r.height > 20)) return false
    const [left, right] = visibleSpan(el)
    return right > innerWidth + 2 || left < -2
  })
  const offSet = new Set(offscreen)

  return {
    theme,
    design: de.dataset.design ?? '',
    dir: de.dir || 'ltr',
    viewport: [innerWidth, innerHeight],
    contrast: { textEls, fail: bad.length, worst: bad.slice(0, 12) },
    fontSizes: sizes,
    overflowX: de.scrollWidth - innerWidth,
    offscreen: offscreen
      .filter((el) => !el.parentElement || !offSet.has(el.parentElement))
      .slice(0, 6)
      .map((el) => {
        const r = el.getBoundingClientRect()
        return label(el) + ' [' + Math.round(r.left) + '..' + Math.round(r.right) + ']'
      }),
    a11y: {
      interactive: interactive.length,
      unnamed: unnamed.length,
      unnamedSample: unnamed.slice(0, 5).map(label),
      pointerOnly: pointerTop.length,
      pointerOnlySample: pointerTop.slice(0, 5).map(label)
    }
  }
}
