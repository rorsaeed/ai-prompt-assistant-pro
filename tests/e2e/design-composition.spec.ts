import { mkdirSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { expect, test, type Page } from '@playwright/test'
import { APP_TAB_ROUTES } from '../../src/shared/app-tabs'
import { SETTINGS_SECTION_IDS } from '../../src/shared/settings-sections'
import { REPO_ROOT } from '../design/areas'
import { launchApp, setViewport } from './design/audit'

/**
 * The designs, side by side, in the built app:
 *
 * - every unified part is one structure in every look: the nine screens, the command palette,
 *   API Settings, the model picker, a menu and the kit Select's open list render the same elements, in the same order, with
 *   the same test ids, roles, accessible names, classes, text and lucide glyphs in Signal,
 *   Workbench and Stitch, in dark and light — only the tokens (colour, type, radii, density)
 *   differ;
 * - the window arrangement still differs: Signal stacks navigation and history in one sidebar,
 *   Workbench has its own navigation column with a floating history card, and Stitch is
 *   Signal's arrangement;
 * - no Stitch rule reaches inside a prompt box;
 * - switching design while text is typed keeps the text and does not remount the page body;
 * - reduced motion stills Home: no animation, no canvas frame, no hover movement.
 *
 * The Settings page, a route rather than a tab, is held to the same: each of its
 * sections, opened by its deep link, is one structure in every look.
 *
 * Screenshots of every screen and overlay go to test-results/design/composition/ (or the folder
 * APA_COMPOSITION_SHOTS names), `<look>-<mode>-<nn>-<tab>.png` and
 * `<look>-<mode>-settings-<section>.png`, for a person to compare.
 * Run `npm run build` first.
 */

const LOOKS = ['signal', 'workbench', 'stitch'] as const
const MODES = ['dark', 'light'] as const
type Look = (typeof LOOKS)[number]
const SHOTS = process.env['APA_COMPOSITION_SHOTS'] ?? join(REPO_ROOT, 'test-results', 'design', 'composition')
const PAGE_BODY = '[data-testid="page-body"]'
/** Everything a portal adds to <body> beside the app: overlays, menus, toasts. */
const PORTALS = 'body > *:not(:has([data-testid="app-shell"])):not(script)'

const tabSlug = (index: number): string =>
  `${String(index).padStart(2, '0')}-${(APP_TAB_ROUTES[index] ?? '/').replace(/^\//, '') || 'home'}`

interface FingerprintRules {
  /** Subtrees whose content is random per launch (Home's featured prompt): their text is masked. */
  readonly maskText: readonly string[]
  /** Subtrees that are an image or its loading / fallback state, which arrive in any order. */
  readonly media: readonly string[]
}

const RULES: FingerprintRules = {
  maskText: [
    '[data-testid="home-featured"]',
    '.home-example',
    // The Settings page's Storage section: the launch's own temp data root, and folder sizes
    // that follow the seeded config.json's length, which names the look.
    '[data-testid="settings-page-data-root"]',
    '[data-testid="settings-page-storage-table"]',
    // Built-in AI's folder is inside that temp data root under a test.
    '[data-testid="le-storage-current"]'
  ],
  media: [
    '[data-testid="preview-fallback"]',
    '[data-testid="card-preview"] > *',
    '.home-preview-image',
    // The design and theme thumbnails picture the look that is chosen, and mark it with a check:
    // a preview of each look, not a part the looks share.
    '.shell-theme-grid'
  ]
}

/**
 * A structural fingerprint of every element under `selector`: tag, test id, role, glyph,
 * accessible name, sorted classes and own text, one line per element, indented by depth. Sizes,
 * inline styles and colours are left out: they are what the tokens are allowed to change.
 */
async function fingerprint(page: Page, selector: string): Promise<string[]> {
  return page.evaluate(
    ({ sel, rules }) => {
      const lines: string[] = []
      const describe = (el: Element, masked: boolean): string => {
        const parts = [el.tagName.toLowerCase()]
        const id = el.getAttribute('data-testid')
        if (id !== null) parts.push(`#${id}`)
        for (const attr of ['role', 'data-glyph', 'aria-label']) {
          const value = el.getAttribute(attr)
          if (value !== null) parts.push(`[${attr}=${masked && attr === 'aria-label' ? '…' : value}]`)
        }
        const classes = (el.getAttribute('class') ?? '').trim().split(/\s+/).filter((c) => c !== '')
        if (classes.length > 0) parts.push(`.${classes.sort().join('.')}`)
        const text = Array.from(el.childNodes)
          .filter((node) => node.nodeType === Node.TEXT_NODE)
          .map((node) => (node.textContent ?? '').trim())
          .filter((t) => t !== '')
          .join(' ')
        if (text !== '') parts.push(masked ? `'…'` : `'${text}'`)
        return parts.join('')
      }
      /** An image and its loading or fallback layer are one media slot, whichever is showing. */
      const media = (depth: number, out: string[]): void => {
        const line = `${' '.repeat(depth)}<media>`
        if (out[out.length - 1] !== line) out.push(line)
      }
      const walk = (el: Element, depth: number, out: string[], masked: boolean): void => {
        if (rules.media.some((m) => el.matches(m))) {
          media(depth, out)
          return
        }
        const isMasked = masked || rules.maskText.some((m) => el.matches(m))
        out.push(' '.repeat(depth) + describe(el, isMasked))
        if (el.tagName.toLowerCase() === 'svg') return
        for (const child of Array.from(el.children)) walk(child, depth + 1, out, isMasked)
      }
      for (const root of Array.from(document.querySelectorAll(sel))) walk(root, 0, lines, false)
      return lines
    },
    { sel: selector, rules: RULES }
  )
}

/** Waits for the images a screen loads to arrive or fail, so its media states stop changing. */
async function settle(page: Page): Promise<void> {
  await page
    .waitForFunction(
      () =>
        Array.from(document.images).every((img) => img.complete),
      undefined,
      { timeout: 8_000 }
    )
    .catch(() => undefined)
  await page.waitForTimeout(450)
}

async function openTab(page: Page, index: number): Promise<void> {
  await page.getByTestId(`nav-tab-${index}`).click()
  await expect(page.locator(PAGE_BODY)).toBeVisible()
  await settle(page)
}

/** Opens one Settings section by its deep link, as a control elsewhere would. */
async function openSettingsSection(page: Page, section: string): Promise<void> {
  await page.evaluate((id) => {
    window.location.hash = `#/settings/${id}`
  }, section)
  await expect(page.locator(`[data-testid="settings-page-panel"][data-section="${section}"]`)).toBeVisible()
  if (section === 'storage') await expect(page.getByTestId('settings-page-storage-table')).toBeVisible({ timeout: 30_000 })
  await settle(page)
}

async function closeOverlay(page: Page): Promise<void> {
  await page.keyboard.press('Escape')
  await expect(page.locator('[role="dialog"], [role="menu"]')).toHaveCount(0)
}

/** Where each window-arrangement landmark sits, and which of its controls exist. */
async function arrangement(page: Page): Promise<{ ids: string[]; box: Record<string, { x: number; y: number; r: number; b: number }> }> {
  return page.evaluate(() => {
    const ids: string[] = []
    const box: Record<string, { x: number; y: number; r: number; b: number }> = {}
    const walk = (el: Element): void => {
      if (el.getAttribute('data-testid') === 'page-body') return
      const id = el.getAttribute('data-testid')
      if (id !== null) {
        ids.push(id)
        const r = el.getBoundingClientRect()
        box[id] = { x: Math.round(r.left), y: Math.round(r.top), r: Math.round(r.right), b: Math.round(r.bottom) }
      }
      for (const child of Array.from(el.children)) walk(child)
    }
    const shell = document.querySelector('[data-testid="app-shell"]')
    if (shell !== null) walk(shell)
    return { ids, box }
  })
}

/** Elements inside a prompt box that a rule keyed on `data-skin` matches. */
async function skinRulesInPromptBoxes(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const selectors: string[] = []
    const collect = (rules: CSSRuleList): void => {
      for (const rule of Array.from(rules)) {
        if (rule instanceof CSSStyleRule && rule.selectorText.includes('data-skin')) selectors.push(rule.selectorText)
        if ('cssRules' in rule && rule.cssRules instanceof CSSRuleList) collect(rule.cssRules)
      }
    }
    for (const sheet of Array.from(document.styleSheets)) collect(sheet.cssRules)
    const boxes = Array.from(document.querySelectorAll('.composer-dock, textarea'))
    const inside = boxes.flatMap((box) => [box, ...Array.from(box.querySelectorAll('*'))])
    const hits: string[] = []
    for (const el of inside) {
      for (const selector of selectors) {
        if (el.matches(selector)) hits.push(`${el.tagName.toLowerCase()}.${String(el.getAttribute('class'))} ← ${selector}`)
      }
    }
    return hits
  })
}

for (const mode of MODES) {
  test(`one structure for every unified part, in every look (${mode})`, async () => {
    test.setTimeout(600_000)
    mkdirSync(SHOTS, { recursive: true })
    const prints = new Map<Look, Map<string, string[]>>()
    const shells = new Map<Look, Awaited<ReturnType<typeof arrangement>>>()

    for (const look of LOOKS) {
      const { app, page, dataRoot } = await launchApp(look, mode)
      try {
        await setViewport(app, page, 1440, 900)
        await expect(page.locator('html')).toHaveAttribute('data-design', look === 'workbench' ? 'workbench' : 'signal')
        const print = new Map<string, string[]>()
        for (let tab = 0; tab < APP_TAB_ROUTES.length; tab++) {
          await openTab(page, tab)
          await page.mouse.move(5, 5)
          await page.screenshot({ path: join(SHOTS, `${look}-${mode}-${tabSlug(tab)}.png`) })
          print.set(tabSlug(tab), await fingerprint(page, PAGE_BODY))
          if (look === 'stitch') expect(await skinRulesInPromptBoxes(page), `Stitch inside a prompt box on ${tabSlug(tab)}`).toEqual([])
        }
        // The Settings page, each section by its deep link: one page in every look.
        for (const section of SETTINGS_SECTION_IDS) {
          await openSettingsSection(page, section)
          await page.mouse.move(5, 5)
          await page.screenshot({ path: join(SHOTS, `${look}-${mode}-settings-${section}.png`) })
          print.set(`settings-${section}`, await fingerprint(page, PAGE_BODY))
          if (look === 'stitch') expect(await skinRulesInPromptBoxes(page), `Stitch inside a prompt box on settings-${section}`).toEqual([])
        }
        // On Chat, where every arrangement shows its history panel.
        await openTab(page, 1)
        shells.set(look, await arrangement(page))
        await page.getByTestId('open-search').click()
        await expect(page.getByRole('dialog')).toBeVisible()
        await page.waitForTimeout(450)
        await page.screenshot({ path: join(SHOTS, `${look}-${mode}-command-palette.png`) })
        print.set('command-palette', await fingerprint(page, PORTALS))
        await closeOverlay(page)

        await page.getByTestId('open-api-settings').click()
        await expect(page.getByRole('dialog')).toBeVisible()
        await page.waitForTimeout(450)
        await page.screenshot({ path: join(SHOTS, `${look}-${mode}-api-settings.png`) })
        print.set('api-settings', await fingerprint(page, PORTALS))
        await closeOverlay(page)

        await page.getByTestId('quick-model').click()
        await expect(page.getByRole('dialog')).toBeVisible()
        await page.waitForTimeout(450)
        await page.screenshot({ path: join(SHOTS, `${look}-${mode}-model-picker.png`) })
        print.set('model-picker', await fingerprint(page, PORTALS))
        await closeOverlay(page)

        await page.getByTestId('chat-attach').click()
        await expect(page.getByRole('menu')).toBeVisible()
        await page.waitForTimeout(450)
        await page.screenshot({ path: join(SHOTS, `${look}-${mode}-menu.png`) })
        print.set('menu', await fingerprint(page, PORTALS))
        await closeOverlay(page)

        // The kit Select's open list.
        await page.getByTestId('provider-select').click()
        await expect(page.getByRole('listbox')).toBeVisible()
        await page.waitForTimeout(450)
        await page.screenshot({ path: join(SHOTS, `${look}-${mode}-select.png`) })
        print.set('select', await fingerprint(page, PORTALS))
        await page.keyboard.press('Escape')
        await expect(page.getByRole('listbox')).toHaveCount(0)

        prints.set(look, print)
      } finally {
        await app.close().catch(() => undefined)
        rmSync(dataRoot, { recursive: true, force: true })
      }
    }

    const signal = prints.get('signal')
    expect(signal?.size).toBe(APP_TAB_ROUTES.length + SETTINGS_SECTION_IDS.length + 5)
    for (const look of ['workbench', 'stitch'] as const) {
      for (const [part, lines] of signal ?? new Map<string, string[]>()) {
        expect(lines.length, `${part} is empty`).toBeGreaterThan(3)
        expect(prints.get(look)?.get(part), `${part} in ${look} is not Signal's structure`).toEqual(lines)
      }
    }
    // Every icon on every screen is one lucide glyph, named the same in every look.
    for (const [part, lines] of signal ?? new Map<string, string[]>()) {
      const svgs = lines.filter((line) => /^\s*svg/.test(line))
      expect(svgs.filter((line) => !line.includes('[data-glyph=')), `${part}: an icon without its glyph name`).toEqual([])
    }

    // The window arrangement is what still differs.
    const s = shells.get('signal')
    const w = shells.get('workbench')
    const t = shells.get('stitch')
    expect(t?.ids).toEqual(s?.ids)
    expect(w?.ids).not.toEqual(s?.ids)
    const nav = (x: typeof s): { x: number; y: number; r: number; b: number } | undefined => x?.box['nav-pane']
    const history = (x: typeof s): { x: number; y: number; r: number; b: number } | undefined => x?.box['history-panel']
    // Signal (and Stitch): one sidebar, history stacked under the navigation.
    for (const one of [s, t]) {
      expect(history(one)?.y ?? 0).toBeGreaterThanOrEqual(nav(one)?.b ?? Infinity)
      expect(history(one)?.r ?? Infinity).toBeLessThanOrEqual((nav(one)?.r ?? 0) + 1)
    }
    // Workbench: its own navigation column, the history a card beside it.
    expect(history(w)?.x ?? 0).toBeGreaterThanOrEqual(nav(w)?.r ?? Infinity)
    expect(w?.ids).toContain('nav-help')
    expect(s?.ids).toContain('nav-shortcuts')
  })
}

test('switching design keeps the typed text and the page body', async () => {
  test.setTimeout(120_000)
  const { app, page, dataRoot } = await launchApp('signal', 'dark')
  try {
    await setViewport(app, page, 1440, 900)
    await openTab(page, 1)
    const draft = 'A lighthouse at dusk, the beam sweeping the fog — keep me through every design.'
    await page.getByTestId('chat-composer').fill(draft)
    await page.evaluate(() => {
      const marks = window as unknown as Record<string, unknown>
      marks['__body'] = document.querySelector('[data-testid="page-body"]')
      marks['__editor'] = document.querySelector('[data-testid="chat-composer"]')
    })
    for (const choice of ['workbench', 'stitch', 'signal'] as const) {
      await page.getByTestId('theme-palette').click()
      await page.getByTestId(`design-option-${choice}`).click()
      if (await page.getByTestId('theme-menu').isVisible()) await page.keyboard.press('Escape')
      await expect(page.locator('html')).toHaveAttribute('data-design', choice === 'workbench' ? 'workbench' : 'signal')
      if (choice === 'stitch') await expect(page.locator('html')).toHaveAttribute('data-skin', 'stitch')
      else await expect(page.locator('html')).not.toHaveAttribute('data-skin', 'stitch')
      const same = await page.evaluate(() => {
        const marks = window as unknown as Record<string, unknown>
        return {
          body: marks['__body'] === document.querySelector('[data-testid="page-body"]'),
          editor: marks['__editor'] === document.querySelector('[data-testid="chat-composer"]')
        }
      })
      expect(same, choice).toEqual({ body: true, editor: true })
      await expect(page.getByTestId('chat-composer')).toHaveValue(draft)
    }
  } finally {
    await app.close().catch(() => undefined)
    rmSync(dataRoot, { recursive: true, force: true })
  }
})

for (const look of LOOKS) {
  test(`reduced motion stills Home: no animation, no canvas frame, no hover movement (${look})`, async () => {
    test.setTimeout(120_000)
    const { app, page, dataRoot } = await launchApp(look, 'dark')
    try {
      await setViewport(app, page, 1440, 900)
      await page.emulateMedia({ reducedMotion: 'reduce' })
      await openTab(page, 0)
      const canvas = page.getByTestId('home-background')
      await expect(canvas).toBeVisible()
      // Every animation runs one near-instant cycle under reduced motion; let them end.
      await page.waitForTimeout(1_000)
      const running = (): Promise<string[]> =>
        page.evaluate(() =>
          document
            .getAnimations()
            .filter((a) => a.playState === 'running')
            .map((a) => (a instanceof CSSAnimation ? a.animationName : a instanceof CSSTransition ? a.transitionProperty : 'script'))
        )
      expect(await running()).toEqual([])
      const frame = (): Promise<string> => canvas.evaluate((el) => (el as HTMLCanvasElement).toDataURL())
      const first = await frame()
      await page.waitForTimeout(700)
      expect(await frame()).toBe(first)

      const tile = page.getByTestId('home-launch-tile').first()
      await tile.hover()
      await page.waitForTimeout(500)
      expect(await running()).toEqual([])
      const moved = await tile.evaluate((el) => {
        const style = getComputedStyle(el)
        return { transform: style.transform, scale: style.scale, rotate: style.rotate, translate: style.translate }
      })
      expect(['none', 'matrix(1, 0, 0, 1, 0, 0)']).toContain(moved.transform)
      expect(['none', '1']).toContain(moved.scale)
      expect(['none', '0deg']).toContain(moved.rotate)
      expect(['none', '0px', '0px 0px']).toContain(moved.translate)
    } finally {
      await app.close().catch(() => undefined)
      rmSync(dataRoot, { recursive: true, force: true })
    }
  })
}
