import { act, cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { defaultConfig, DESIGN_STYLES, redactConfig, type DesignStyle } from '@shared/config'
import { useConfigStore } from '@/stores/config'
import { Dialog } from '@/components/ui/Dialog'
import { Select, type SelectOption } from '@/components/ui/Select'
import { SELECT_SEARCH_THRESHOLD } from '@/components/ui/select-model'
import { chooseOption, chooseValue, openSelect, optionLabel, optionLabels, optionRows } from './select-helpers'

/**
 * The kit `Select` in both designs: the same roles, names, keyboard, groups, disabled
 * reasons, search, empty and loading states, and the open list owning its keys, whatever the design.
 */

function setDesign(design: DesignStyle): void {
  document.documentElement.dataset['design'] = design
  useConfigStore.setState({ config: { ...redactConfig(defaultConfig()), design_style: design } })
}

afterEach(() => {
  cleanup()
  useConfigStore.setState({ config: null })
  document.documentElement.dataset['design'] = 'signal'
})

const FRUIT: SelectOption[] = [
  { value: 'a', label: 'Apple', hint: 'Crisp' },
  { value: 'b', label: 'Banana', disabled: true, disabledReason: 'Out of season' },
  { value: 'c', label: 'Cherry', badge: 'New' }
]

function Harness({
  options = FRUIT,
  initial = 'a',
  onChange,
  ...rest
}: {
  options?: SelectOption[]
  initial?: string
  onChange?: (value: string) => void
} & Partial<React.ComponentProps<typeof Select>>): React.JSX.Element {
  const [value, setValue] = useState(initial)
  return (
    <Select
      aria-label="Fruit"
      data-testid="fruit"
      value={value}
      options={options}
      onValueChange={(next) => {
        setValue(next)
        onChange?.(next)
      }}
      {...rest}
    />
  )
}

/** More options than the search threshold, in two groups, with Arabic labels. */
const MANY: SelectOption[] = [
  ...Array.from({ length: SELECT_SEARCH_THRESHOLD }, (_, index) => ({
    value: `m${index}`,
    label: `Model ${index}`,
    group: 'Image'
  })),
  { value: 'v1', label: 'Veo 3', group: 'Video', hint: 'Google' },
  { value: 'ar', label: 'نموذج الإشعارات', group: 'Video' }
]

describe.each(DESIGN_STYLES)('the kit Select in %s', (design) => {
  beforeEach(() => setDesign(design))

  it('is a button combobox named by its label, showing the chosen option', () => {
    render(<Harness />)
    const trigger = screen.getByRole('combobox', { name: 'Fruit' })
    expect(trigger.tagName).toBe('BUTTON')
    expect(trigger).toHaveAttribute('data-value', 'a')
    expect(trigger).toHaveTextContent('Apple')
  })

  it('a wrapping <label> and a <label htmlFor> both name the trigger', () => {
    render(
      <>
        <label>
          Wrapped
          <Select value="a" options={FRUIT} onValueChange={() => undefined} data-testid="wrapped" />
        </label>
        <label htmlFor="pointed">Pointed</label>
        <Select id="pointed" value="a" options={FRUIT} onValueChange={() => undefined} data-testid="pointed" />
      </>
    )
    expect(screen.getByRole('combobox', { name: /Wrapped/ })).toBe(screen.getByTestId('wrapped'))
    expect(screen.getByRole('combobox', { name: /Pointed/ })).toBe(screen.getByTestId('pointed'))
  })

  it('opens a listbox of options with hints, badges, a disabled reason and the chosen row marked', async () => {
    const user = userEvent.setup()
    render(<Harness />)
    const options = await openSelect(screen.getByTestId('fruit'), user)
    expect(options.map(optionLabel)).toEqual(['Apple', 'Banana', 'Cherry'])
    expect(options[0]).toHaveAttribute('aria-selected', 'true')
    expect(options[0]).toHaveTextContent('Crisp')
    expect(options[1]).toHaveAttribute('data-disabled')
    expect(options[1]).toHaveTextContent('Out of season')
    expect(options[1]).toHaveAttribute('title', 'Out of season')
    expect(options[2]).toHaveTextContent('New')
  })

  it('picks with the pointer, and a disabled option cannot be picked', async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<Harness onChange={onChange} />)
    const trigger = screen.getByTestId('fruit')
    await chooseOption(trigger, 'Cherry', user)
    expect(onChange).toHaveBeenCalledWith('c')
    expect(trigger).toHaveAttribute('data-value', 'c')
    expect(trigger).toHaveTextContent('Cherry')
    const options = await openSelect(trigger, user)
    const banana = options.find((option) => optionLabel(option) === 'Banana')
    if (banana === undefined) throw new Error('no Banana row')
    await user.click(banana)
    expect(onChange).not.toHaveBeenCalledWith('b')
  })

  it('works from the keyboard: arrows open it, typing jumps, Enter picks, focus comes back', async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<Harness onChange={onChange} />)
    const trigger = screen.getByTestId('fruit')
    trigger.focus()
    await user.keyboard('{ArrowDown}')
    await screen.findByRole('listbox')
    await user.keyboard('ch')
    await user.keyboard('{Enter}')
    expect(onChange).toHaveBeenCalledWith('c')
    expect(document.activeElement).toBe(trigger)
  })

  it('does not report the value it already has', async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(<Harness onChange={onChange} />)
    await chooseValue(screen.getByTestId('fruit'), 'a', user)
    expect(onChange).not.toHaveBeenCalled()
  })

  it('takes the empty string as an ordinary value', async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    render(
      <Harness
        initial="x"
        onChange={onChange}
        options={[
          { value: '', label: 'Default' },
          { value: 'x', label: 'Extra' }
        ]}
      />
    )
    const trigger = screen.getByTestId('fruit')
    await chooseOption(trigger, 'Default', user)
    expect(onChange).toHaveBeenCalledWith('')
    expect(trigger).toHaveAttribute('data-value', '')
    expect(trigger).toHaveTextContent('Default')
  })

  it('groups options under headings', async () => {
    const user = userEvent.setup()
    render(
      <Harness
        initial="p1"
        options={[
          { value: 'p1', label: 'OpenAI', group: 'Providers' },
          { value: 'cli:codex', label: 'Codex CLI', group: 'CLI engines' }
        ]}
      />
    )
    await openSelect(screen.getByTestId('fruit'), user)
    const groups = screen.getAllByRole('group')
    expect(groups.map((group) => within(group).getAllByRole('option').map(optionLabel))).toEqual([
      ['OpenAI'],
      ['Codex CLI']
    ])
    expect(screen.getByText('Providers')).toBeInTheDocument()
    expect(screen.getByText('CLI engines')).toBeInTheDocument()
  })

  it('shows a placeholder while the value is none of the options', () => {
    render(<Harness initial="" placeholder="Choose one" />)
    const trigger = screen.getByTestId('fruit')
    expect(trigger).toHaveTextContent('Choose one')
    expect(trigger).toHaveAttribute('data-placeholder', 'true')
  })

  it('says so when there are no options, and while they load', async () => {
    const user = userEvent.setup()
    const { rerender } = render(
      <Select aria-label="Model" data-testid="model" value="" options={[]} onValueChange={() => undefined} emptyText="No models available" />
    )
    const trigger = screen.getByTestId('model')
    expect(trigger).toHaveTextContent('No models available')
    await user.click(trigger)
    expect(await screen.findByRole('status')).toHaveTextContent('No models available')
    await user.keyboard('{Escape}')
    rerender(<Select aria-label="Model" data-testid="model" value="" options={[]} onValueChange={() => undefined} loading />)
    expect(trigger).toHaveTextContent('Loading…')
  })

  it('a disabled Select does not open', async () => {
    const user = userEvent.setup()
    render(<Harness disabled />)
    const trigger = screen.getByTestId('fruit')
    expect(trigger).toBeDisabled()
    await user.click(trigger)
    expect(screen.queryByRole('listbox')).toBeNull()
  })

  it('a short list has no search field; a long one does, matching words in English and Arabic', async () => {
    const user = userEvent.setup()
    const { unmount } = render(<Harness />)
    await openSelect(screen.getByTestId('fruit'), user)
    expect(screen.queryByTestId('fruit-search')).toBeNull()
    await user.keyboard('{Escape}')
    unmount()

    const onChange = vi.fn()
    render(<Harness options={MANY} initial="m0" onChange={onChange} />)
    const trigger = screen.getByTestId('fruit')
    await openSelect(trigger, user)
    const search = await screen.findByTestId('fruit-search')
    expect(document.activeElement).toBe(search)
    await user.keyboard('google')
    expect(screen.getAllByRole('option').map(optionLabel)).toEqual(['Veo 3'])
    await user.clear(search)
    // the hamza and the article folded away, as the Settings page's search does
    await user.keyboard('اشعارات')
    expect(screen.getAllByRole('option').map(optionLabel)).toEqual(['نموذج الإشعارات'])
    await user.clear(search)
    await user.keyboard('model 3')
    const highlighted = screen.getAllByRole('option')[0]?.querySelector('mark')
    expect(highlighted?.textContent).toBe('Model')
    await user.keyboard('{Enter}')
    expect(onChange).toHaveBeenCalledWith('m3')
  })

  it('while searching, Enter takes the first match that can be chosen, ahead of a disabled one', async () => {
    const user = userEvent.setup()
    const onChange = vi.fn()
    const options: SelectOption[] = [
      { value: 'g', label: 'Google (set key)', disabled: true },
      ...MANY.filter((option) => option.group !== 'Image').map((option) => ({ ...option, group: undefined })),
      ...MANY.filter((option) => option.group === 'Image').map((option) => ({ ...option, group: undefined }))
    ]
    render(<Harness options={options} initial="m0" onChange={onChange} />)
    await openSelect(screen.getByTestId('fruit'), user)
    await user.keyboard('o')
    expect(screen.getAllByRole('option').map(optionLabel).at(-1)).toBe('Google (set key)')
    await user.keyboard('{Enter}')
    expect(onChange).toHaveBeenCalledWith('v1')
  })

  it('says when the search matches nothing, and forgets the search when it closes', async () => {
    const user = userEvent.setup()
    render(<Harness options={MANY} initial="m0" />)
    const trigger = screen.getByTestId('fruit')
    await openSelect(trigger, user)
    await user.keyboard('zzz')
    expect(screen.getByRole('status')).toHaveTextContent('No match')
    await user.keyboard('{Escape}')
    expect(await optionLabels(trigger, user)).toHaveLength(MANY.length)
  })

  it('reads its rows through the helpers', async () => {
    const user = userEvent.setup()
    render(<Harness />)
    expect(await optionRows(screen.getByTestId('fruit'), user)).toEqual([
      { value: 'a', label: 'Apple', disabled: false },
      { value: 'b', label: 'Banana', disabled: true },
      { value: 'c', label: 'Cherry', disabled: false }
    ])
  })

  it.each([false, true])('the open list keeps its keys from window listeners (searchable: %s)', async (long) => {
    const user = userEvent.setup()
    const seen: string[] = []
    const listener = (event: KeyboardEvent): void => {
      seen.push(event.key)
    }
    window.addEventListener('keydown', listener)
    try {
      render(<Harness options={long ? MANY : FRUIT} initial={long ? 'm0' : 'a'} />)
      await openSelect(screen.getByTestId('fruit'), user)
      await user.keyboard('{ArrowDown}k{Escape}')
      expect(screen.queryByRole('listbox')).toBeNull()
      expect(seen).toEqual([])
    } finally {
      window.removeEventListener('keydown', listener)
    }
  })

  it('Escape inside a dialog closes the list, not the dialog', async () => {
    const user = userEvent.setup()
    const onClose = vi.fn()
    render(
      <Dialog open onClose={onClose} label="Options">
        <Harness />
      </Dialog>
    )
    await openSelect(screen.getByTestId('fruit'), user)
    await user.keyboard('{Escape}')
    expect(screen.queryByRole('listbox')).toBeNull()
    expect(onClose).not.toHaveBeenCalled()
    expect(screen.getByRole('dialog')).toBeInTheDocument()
  })

  it('passes focus and pointer handlers and the title to the trigger', async () => {
    const onFocus = vi.fn()
    const onPointerEnter = vi.fn()
    const user = userEvent.setup()
    render(<Harness onFocus={onFocus} onPointerEnter={onPointerEnter} title="Pick a fruit" />)
    const trigger = screen.getByTestId('fruit')
    expect(trigger).toHaveAttribute('title', 'Pick a fruit')
    await user.hover(trigger)
    act(() => trigger.focus())
    expect(onPointerEnter).toHaveBeenCalled()
    expect(onFocus).toHaveBeenCalled()
  })
})
