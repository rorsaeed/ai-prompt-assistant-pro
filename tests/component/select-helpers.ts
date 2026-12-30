import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect } from 'vitest'

/**
 * Driving the kit `Select` in a component test. Its list is a portaled popup that exists
 * only while open, so a test opens it, reads or picks a row, and the row's own text is its label
 * (`.kit-select-row-text`), apart from its hint and badge. The trigger carries the chosen value in
 * `data-value`.
 */

type User = ReturnType<typeof userEvent.setup>

/** The listbox a trigger opened. */
function listboxOf(trigger: HTMLElement): HTMLElement {
  const listId = trigger.getAttribute('aria-controls')
  const byId = listId === null ? null : document.getElementById(listId)
  if (byId !== null && byId.getAttribute('role') === 'listbox') return byId
  const inside = byId?.querySelector<HTMLElement>('[role="listbox"]') ?? null
  if (inside !== null) return inside
  const open = screen.getAllByRole('listbox')
  const last = open.at(-1)
  if (last === undefined) throw new Error('no listbox is open')
  return last
}

/** A row's label, without its hint line or badge. */
export function optionLabel(option: HTMLElement): string {
  return option.querySelector('.kit-select-row-text')?.textContent ?? option.textContent ?? ''
}

/** Opens the trigger's list and returns its rows; the list stays open. */
export async function openSelect(trigger: HTMLElement, user: User = userEvent.setup()): Promise<HTMLElement[]> {
  if (trigger.getAttribute('aria-expanded') !== 'true') await user.click(trigger)
  await screen.findAllByRole('listbox')
  const listbox = listboxOf(trigger)
  return within(listbox).queryAllByRole('option')
}

/** Closes an open list with Escape. */
export async function closeSelect(user: User = userEvent.setup()): Promise<void> {
  await user.keyboard('{Escape}')
}

/** The labels of the trigger's rows, read by opening the list and closing it again. */
export async function optionLabels(trigger: HTMLElement, user: User = userEvent.setup()): Promise<string[]> {
  const options = await openSelect(trigger, user)
  const labels = options.map(optionLabel)
  await closeSelect(user)
  return labels
}

/** The trigger's rows as `{ value, label, disabled }`, read by opening and closing the list. */
export async function optionRows(
  trigger: HTMLElement,
  user: User = userEvent.setup()
): Promise<{ value: string; label: string; disabled: boolean }[]> {
  const options = await openSelect(trigger, user)
  const rows = options.map((option) => ({
    value: option.getAttribute('data-value') ?? '',
    label: optionLabel(option),
    disabled: option.hasAttribute('data-disabled') || option.getAttribute('aria-disabled') === 'true'
  }))
  await closeSelect(user)
  return rows
}

/** Opens the list and picks the row whose label is `label` (or matches it). */
export async function chooseOption(
  trigger: HTMLElement,
  label: string | RegExp,
  user: User = userEvent.setup()
): Promise<void> {
  const options = await openSelect(trigger, user)
  const row = options.find((option) => {
    const text = optionLabel(option)
    return typeof label === 'string' ? text === label : label.test(text)
  })
  if (row === undefined) {
    throw new Error(`no option ${String(label)} among: ${options.map(optionLabel).join(' | ')}`)
  }
  await user.click(row)
}

/** Opens the list and picks the row whose value is `value`. */
export async function chooseValue(trigger: HTMLElement, value: string, user: User = userEvent.setup()): Promise<void> {
  const options = await openSelect(trigger, user)
  const row = options.find((option) => option.getAttribute('data-value') === value)
  if (row === undefined) {
    throw new Error(
      `no option with value ${JSON.stringify(value)} among: ${options.map((o) => o.getAttribute('data-value')).join(' | ')}`
    )
  }
  await user.click(row)
}

/** The value a trigger shows as chosen. */
export function selectedValue(trigger: HTMLElement): string | null {
  return trigger.getAttribute('data-value')
}

/** Asserts the value a trigger shows as chosen. */
export function expectSelectValue(trigger: HTMLElement, value: string): void {
  expect(trigger).toHaveAttribute('data-value', value)
}

/**
 * Opens the list and picks the row whose value is `valueOrLabel`, or else whose label is: what
 * user-event's `selectOptions` did on a native select.
 */
export async function selectOption(
  trigger: HTMLElement,
  valueOrLabel: string,
  user: User = userEvent.setup()
): Promise<void> {
  const options = await openSelect(trigger, user)
  const row =
    options.find((option) => option.getAttribute('data-value') === valueOrLabel) ??
    options.find((option) => optionLabel(option) === valueOrLabel)
  if (row === undefined) {
    throw new Error(`no option ${JSON.stringify(valueOrLabel)} among: ${options.map(optionLabel).join(' | ')}`)
  }
  await user.click(row)
}
