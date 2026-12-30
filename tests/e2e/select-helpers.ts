import { expect, type Locator } from '@playwright/test'

/**
 * Driving the kit `Select` in the real app. The trigger is a `<button role="combobox">`
 * carrying the chosen value in `data-value`; its list is a portaled `listbox` that exists only while
 * open, each row an `option` with its value in `data-value` and its label in `.kit-select-row-text`.
 * Playwright's `selectOption` worked on the native `<select>` only.
 */

/** Opens the trigger's list (if it is not open already) and returns it. */
export async function openSelect(trigger: Locator): Promise<Locator> {
  if ((await trigger.getAttribute('aria-expanded')) !== 'true') await trigger.click()
  const list = trigger.page().locator('[role="listbox"]').last()
  await expect(list).toBeVisible()
  return list
}

/** Closes an open list with Escape. */
export async function closeSelect(trigger: Locator): Promise<void> {
  await trigger.page().keyboard.press('Escape')
  await expect(trigger).toHaveAttribute('aria-expanded', 'false')
}

/**
 * Picks the row whose value is `valueOrLabel`, or else whose label is: what Playwright's
 * `selectOption` did on a native select.
 */
export async function selectOption(trigger: Locator, valueOrLabel: string): Promise<void> {
  const list = await openSelect(trigger)
  const byValue = list.locator(`[role="option"][data-value=${JSON.stringify(valueOrLabel)}]`)
  const row =
    (await byValue.count()) > 0
      ? byValue.first()
      : list
          .locator('[role="option"]')
          .filter({ has: trigger.page().locator('.kit-select-row-text', { hasText: new RegExp(`^${escapeRegExp(valueOrLabel)}$`, 'u') }) })
          .first()
  await row.click()
  await expect(trigger).toHaveAttribute('aria-expanded', 'false')
}

/** The trigger's rows as `{ value, label, disabled }`, read by opening the list and closing it. */
export async function optionRows(trigger: Locator): Promise<{ value: string; label: string; disabled: boolean }[]> {
  const list = await openSelect(trigger)
  const rows = await list.locator('[role="option"]').evaluateAll((nodes) =>
    nodes.map((node) => ({
      value: node.getAttribute('data-value') ?? '',
      label: node.querySelector('.kit-select-row-text')?.textContent ?? node.textContent ?? '',
      disabled: node.hasAttribute('data-disabled') || node.getAttribute('aria-disabled') === 'true'
    }))
  )
  await closeSelect(trigger)
  return rows
}

/** The headings the trigger's list groups its rows under, read by opening and closing it. */
export async function optionGroups(trigger: Locator): Promise<string[]> {
  const list = await openSelect(trigger)
  const heads = await list.locator('.kit-menu-head').allTextContents()
  await closeSelect(trigger)
  return heads
}

/** Asserts the value a trigger shows as chosen. */
export async function expectSelectValue(
  trigger: Locator,
  value: string | RegExp,
  options?: { timeout?: number }
): Promise<void> {
  await expect(trigger).toHaveAttribute('data-value', value, options)
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/gu, '\\$&')
}
