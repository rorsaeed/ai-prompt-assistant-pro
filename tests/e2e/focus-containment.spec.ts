import { rmSync } from 'node:fs'
import { expect, test, type ElectronApplication, type Page } from '@playwright/test'
import { launchApp } from './design/audit'

/** Whether the focused element is inside `root`. */
async function focusInside(page: Page, root: string): Promise<boolean> {
  return page.evaluate(
    (rootId) => document.querySelector(`[data-testid="${rootId}"]`)?.contains(document.activeElement) === true,
    root
  )
}

let app: ElectronApplication | null = null
let dataRoot: string | null = null
let binDir: string | null = null

test.afterEach(async () => {
  await app?.close()
  app = null
  for (const dir of [dataRoot, binDir]) {
    if (dir !== null) rmSync(dir, { recursive: true, force: true })
  }
  dataRoot = null
  binDir = null
})

for (const design of ['signal', 'workbench'] as const) {
  test(`${design}: Tab past the theme menu's last control closes it and moves on; Escape returns to its button`, async () => {
    const launched = await launchApp(design, 'light')
    app = launched.app
    dataRoot = launched.dataRoot
    const { page } = launched
    const trigger = page.getByTestId('theme-palette')
    const menu = page.getByTestId('theme-menu')

    await trigger.focus()
    await page.keyboard.press('Enter')
    await expect(menu).toBeVisible()
    await expect.poll(() => focusInside(page, 'theme-menu')).toBe(true)

    // Tab through the menu's stops; the press after its last one leaves it.
    let stops = 1
    for (;;) {
      await page.keyboard.press('Tab')
      if (!(await focusInside(page, 'theme-menu'))) break
      stops++
      expect(stops, 'Tab never left the theme menu').toBeLessThan(20)
    }
    expect(stops).toBeGreaterThanOrEqual(4)
    // It closed, and the focus went on to a control after its button, not back to the page start.
    await expect(menu).toBeHidden()
    const after = await trigger.evaluate((button) => {
      const active = document.activeElement
      if (active === null || active === document.body) return 'body'
      return (button.compareDocumentPosition(active) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0 ? 'after' : 'before'
    })
    expect(after).toBe('after')

    // Opened again: Escape closes it with the focus on its button, and Shift+Tab before its first
    // control goes back to that button.
    await trigger.focus()
    await page.keyboard.press('Enter')
    await expect(menu).toBeVisible()
    await expect.poll(() => focusInside(page, 'theme-menu')).toBe(true)
    await page.keyboard.press('Escape')
    await expect(menu).toBeHidden()
    await expect(trigger).toBeFocused()

    await page.keyboard.press('Enter')
    await expect(menu).toBeVisible()
    await expect.poll(() => focusInside(page, 'theme-menu')).toBe(true)
    await page.keyboard.press('Shift+Tab')
    await expect(trigger).toBeFocused()
    await page.keyboard.press('Escape')
    await expect(menu).toBeHidden()
    await expect(trigger).toBeFocused()
  })
}
