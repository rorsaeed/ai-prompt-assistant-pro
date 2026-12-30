import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { _electron as electron, expect, test } from '@playwright/test'

/**
 * the media viewer fits media to the window, whatever its shape.
 *
 * jsdom has no layout, so this runs in Chromium: the bare fixture main
 * (tests/e2e/design/fixture-main.mjs) shows a page carrying the real design-tokens.css and
 * kit.css and the DOM `MediaViewer` renders (viewer > stage > content > media). The media
 * is sized the way the hand-rolled lightboxes size theirs (Tailwind's `max-w-full max-h-full`,
 * emitted here after kit.css), and its box must stay inside the viewport: a portrait image
 * taller than the window must be scaled down, not centred and clipped by the stage.
 */

const REPO_ROOT = fileURLToPath(new URL('../..', import.meta.url))
const css = (path: readonly string[]): string => readFileSync(join(REPO_ROOT, 'src', 'renderer', 'src', ...path), 'utf8')

function svgDataUri(width: number, height: number): string {
  const svg = `<svg xmlns='http://www.w3.org/2000/svg' width='${width}' height='${height}'><rect width='${width}' height='${height}' fill='red'/></svg>`
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`
}

const SHAPES = [
  { id: 'portrait', width: 600, height: 3000 },
  { id: 'landscape', width: 4000, height: 1000 }
] as const

test('the media viewer keeps portrait and landscape media inside the window, in both designs', async () => {
  const main = fileURLToPath(new URL('./design/fixture-main.mjs', import.meta.url))
  const env = Object.fromEntries(
    Object.entries(process.env).filter(
      (entry): entry is [string, string] => entry[1] !== undefined && entry[0] !== 'ELECTRON_RUN_AS_NODE'
    )
  )
  const userData = mkdtempSync(join(tmpdir(), 'apa-media-viewer-fixture-'))
  env.APA_DESIGN_FIXTURE_USER_DATA = userData
  const app = await electron.launch({ args: [main], env })
  try {
    // The collection's pictures are on the web: no test fetches them.
    await app.context().route(/^https:/, (route) => route.abort())
    const page = await app.firstWindow()
    await page.waitForSelector('[data-testid="readable-text"]')
    const styles = `${css(['theme', 'design-tokens.css'])}\n${css(['components', 'ui', 'kit.css'])}`

    for (const design of ['signal', 'workbench'] as const) {
      for (const shape of SHAPES) {
        await page.setContent(
          `<!doctype html><html data-design="${design}"><head><style>html,body{margin:0;height:100%}\n${styles}\n.max-w-full{max-width:100%}.max-h-full{max-height:100%}</style></head>` +
            `<body><div class="kit-viewer"><div class="kit-viewer-stage"><div class="kit-viewer-content">` +
            `<img id="media" alt="" class="max-w-full max-h-full" src="${svgDataUri(shape.width, shape.height)}">` +
            `</div></div></div></body></html>`
        )
        await page.waitForFunction(() => {
          const img = document.getElementById('media')
          return img instanceof HTMLImageElement && img.complete && img.naturalWidth > 0
        })
        const box = await page.evaluate(() => {
          const rect = document.getElementById('media')?.getBoundingClientRect()
          return {
            vw: window.innerWidth,
            vh: window.innerHeight,
            left: rect?.left ?? Number.NaN,
            top: rect?.top ?? Number.NaN,
            right: rect?.right ?? Number.NaN,
            bottom: rect?.bottom ?? Number.NaN
          }
        })
        const where = `${design} ${shape.id}: ${JSON.stringify(box)}`
        expect(box.left, where).toBeGreaterThanOrEqual(0)
        expect(box.top, where).toBeGreaterThanOrEqual(0)
        expect(box.right, where).toBeLessThanOrEqual(box.vw)
        expect(box.bottom, where).toBeLessThanOrEqual(box.vh)
        // Scaled down, aspect ratio kept.
        const ratio = (box.right - box.left) / (box.bottom - box.top)
        expect(ratio, where).toBeCloseTo(shape.width / shape.height, 1)
      }
    }
  } finally {
    await app.close().catch(() => undefined)
    rmSync(userData, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
  }
})
