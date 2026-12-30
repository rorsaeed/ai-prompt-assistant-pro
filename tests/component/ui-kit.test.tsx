import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { useRef, useState, type ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { defaultConfig, redactConfig, type DesignStyle } from '@shared/config'
import { useConfigStore } from '@/stores/config'
import {
  Badge,
  Button,
  Checkbox,
  DangerButton,
  Divider,
  EmptyState,
  FilledButton,
  FilterChip,
  IconButton,
  Kbd,
  MagicButton,
  MiniBadge,
  OutlinedButton,
  ProgressBar,
  Radio,
  SegmentedControl,
  Spinner,
  SuggestionChip,
  Switch,
  TextArea,
  TextButton,
  TextField,
  TonalButton,
  Tooltip,
  TOOLTIP_DELAY_MS,
  TypeChip,
  autoGrowLimits,
  useAutoGrow,
  type ButtonVariant
} from '@/components/ui/controls'
import * as Legacy from '@/components/prompts/SystemPromptBrowser'
import * as Feedback from '@/components/ui/feedback'
import { Select } from '@/components/ui/Select'
import { chooseValue, optionRows } from './select-helpers'
import { placeTooltip } from '@/components/ui/Tooltip'
import { COMPOSER_METRICS, DESIGN_LAYOUT, FIELD_METRICS, lineHeightPx } from '@/theme/layout'
import { STATIC_TOKENS } from '@/theme/design-static-tokens'

/**
 * The shared kit in both designs: role, accessible name, keyboard operation,
 * disabled behaviour, style merging, the kit Select, and the auto-grow, whose expected
 * heights are derived from the layout table rather than written as literals.
 */

const DESIGNS: readonly DesignStyle[] = ['signal', 'workbench']

function setDesign(design: DesignStyle): void {
  document.documentElement.dataset['design'] = design
  useConfigStore.setState({ config: { ...redactConfig(defaultConfig()), design_style: design } })
}

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  useConfigStore.setState({ config: null })
  document.documentElement.dataset['design'] = 'signal'
})

describe('the layout table agrees with the static tokens', () => {
  it.each(DESIGNS)('%s control heights match --control-h-*', (design) => {
    const row = DESIGN_LAYOUT[design]
    const tokens = STATIC_TOKENS[design] as Readonly<Record<string, string>>
    expect(tokens['--control-h-sm']).toBe(`${row.controlHeightSm}px`)
    expect(tokens['--control-h']).toBe(`${row.controlHeight}px`)
    expect(tokens['--control-h-lg']).toBe(`${row.controlHeightLg}px`)
  })
})

describe('a disabled kit control can still be hovered', () => {
  const css = readFileSync(join(process.cwd(), 'src', 'renderer', 'src', 'components', 'ui', 'kit.css'), 'utf8')
  const rules = [...css.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((m) => ({
    selector: (m[1] ?? '').trim(),
    body: m[2] ?? ''
  }))

  it('so its native hint shows: no disabled rule turns pointer events off', () => {
    const offenders = rules.filter((r) => r.selector.includes(':disabled') && /pointer-events:\s*none/.test(r.body))
    expect(offenders.map((r) => r.selector)).toEqual([])
  })

  it('without taking a hover tint', () => {
    const hovers = rules.filter((r) => /:hover/.test(r.selector) && /\.kit-(btn|icon-btn|field|chip|segment)\b/.test(r.selector))
    expect(hovers.length).toBeGreaterThan(0)
    expect(hovers.filter((r) => !r.selector.includes(':not(:disabled)')).map((r) => r.selector)).toEqual([])
  })
})

describe.each(DESIGNS)('the kit in %s', (design) => {
  beforeEach(() => setDesign(design))

  describe('buttons', () => {
    const named: ReadonlyArray<[string, (p: { onClick: () => void; children: ReactNode }) => React.JSX.Element, ButtonVariant]> = [
      ['FilledButton', (p) => <FilledButton {...p} />, 'primary'],
      ['TonalButton', (p) => <TonalButton {...p} />, 'tonal'],
      ['OutlinedButton', (p) => <OutlinedButton {...p} />, 'outlined'],
      ['TextButton', (p) => <TextButton {...p} />, 'text'],
      ['DangerButton', (p) => <DangerButton {...p} />, 'danger'],
      ['MagicButton', (p) => <MagicButton {...p} />, 'magic']
    ]

    it.each(named)('%s is a named button that Enter and Space activate', async (_name, Comp, variant) => {
      const user = userEvent.setup()
      const onClick = vi.fn()
      render(<Comp onClick={onClick}>Save</Comp>)
      const button = screen.getByRole('button', { name: 'Save' })
      expect(button).toHaveAttribute('data-variant', variant)
      expect(button).toHaveClass('kit-btn', 'kit-focus')
      act(() => button.focus())
      await user.keyboard('{Enter}')
      await user.keyboard(' ')
      expect(onClick).toHaveBeenCalledTimes(2)
    })

    it.each(['danger-solid', 'inverse'] as const)('the %s variant renders through Button', (variant) => {
      render(<Button variant={variant}>Stop</Button>)
      expect(screen.getByRole('button', { name: 'Stop' })).toHaveAttribute('data-variant', variant)
    })

    it('takes the three sizes', () => {
      render(
        <>
          <Button size="sm">S</Button>
          <Button>M</Button>
          <Button size="lg">L</Button>
        </>
      )
      expect(screen.getByRole('button', { name: 'S' })).toHaveAttribute('data-size', 'sm')
      expect(screen.getByRole('button', { name: 'M' })).toHaveAttribute('data-size', 'md')
      expect(screen.getByRole('button', { name: 'L' })).toHaveAttribute('data-size', 'lg')
    })

    it('does nothing while disabled', async () => {
      const user = userEvent.setup()
      const onClick = vi.fn()
      render(
        <FilledButton disabled onClick={onClick}>
          Save
        </FilledButton>
      )
      const button = screen.getByRole('button', { name: 'Save' })
      expect(button).toBeDisabled()
      await user.click(button)
      expect(onClick).not.toHaveBeenCalled()
    })

    it("adds a caller's style to the kit's look instead of replacing it", () => {
      render(
        <FilledButton style={{ marginInlineStart: 4, color: 'var(--danger-text)' }} className="w-full">
          Save
        </FilledButton>
      )
      const button = screen.getByRole('button', { name: 'Save' })
      expect(button).toHaveClass('kit-btn', 'w-full', 'motion-hover', 'motion-press')
      expect(button).toHaveAttribute('data-variant', 'primary')
      expect(button.style.marginInlineStart).toBe('4px')
      expect(button.style.color).toBe('var(--danger-text)')
    })

    it('turns a title into the kit tooltip, never the native attribute', () => {
      render(<TextButton title="Generate several">Generate</TextButton>)
      const button = screen.getByRole('button', { name: 'Generate' })
      expect(button).not.toHaveAttribute('title')
      act(() => button.focus())
      expect(screen.getByRole('tooltip')).toHaveTextContent('Generate several')
      expect(button).toHaveAccessibleDescription('Generate several')
    })

    it('wraps a magic button’s glyphs in the magic scope', () => {
      render(
        <MagicButton>
          <svg data-testid="glyph" />
          Enhance
        </MagicButton>
      )
      expect(screen.getByRole('button', { name: 'Enhance' })).toHaveAttribute('data-variant', 'magic')
    })
  })

  describe('icon button', () => {
    it('is named by its label, which is also its tooltip', async () => {
      const user = userEvent.setup()
      const onClick = vi.fn()
      render(
        <IconButton label="Copy" onClick={onClick}>
          <svg />
        </IconButton>
      )
      const button = screen.getByRole('button', { name: 'Copy' })
      expect(button).not.toHaveAttribute('title')
      act(() => button.focus())
      expect(screen.getByRole('tooltip')).toHaveTextContent('Copy')
      // The label is already the name, so the tooltip does not describe it a second time.
      expect(button).not.toHaveAttribute('aria-describedby')
      await user.keyboard('{Enter}')
      await user.keyboard(' ')
      expect(onClick).toHaveBeenCalledTimes(2)
    })

    it('keeps aria-pressed and takes the accent tone and small size', () => {
      render(
        <IconButton label="Pin" aria-pressed tone="accent" size="sm">
          <svg />
        </IconButton>
      )
      const button = screen.getByRole('button', { name: 'Pin', pressed: true })
      expect(button).toHaveAttribute('data-tone', 'accent')
      expect(button).toHaveAttribute('data-size', 'sm')
      expect(button).toHaveClass('motion-press-icon')
    })

    it("merges a caller's style", () => {
      render(
        <IconButton label="Delete" style={{ color: 'var(--danger-text)' }} className="!h-6">
          <svg />
        </IconButton>
      )
      const button = screen.getByRole('button', { name: 'Delete' })
      expect(button).toHaveClass('kit-icon-btn', '!h-6')
      expect(button.style.color).toBe('var(--danger-text)')
    })

    it('is inert while disabled', async () => {
      const user = userEvent.setup()
      const onClick = vi.fn()
      render(
        <IconButton label="Copy" disabled onClick={onClick}>
          <svg />
        </IconButton>
      )
      await user.click(screen.getByRole('button', { name: 'Copy' }))
      expect(onClick).not.toHaveBeenCalled()
    })
  })

  describe('fields', () => {
    it('TextField is a textbox with its accessible name, and takes a leading glyph', () => {
      render(
        <>
          <TextField aria-label="Name" />
          <TextField aria-label="Search" leading={<svg data-testid="lead" />} placeholder="Search" />
        </>
      )
      expect(screen.getByRole('textbox', { name: 'Name' })).toHaveClass('kit-field')
      const search = screen.getByRole('textbox', { name: 'Search' })
      expect(search).toHaveAttribute('data-leading', 'true')
      expect(screen.getByTestId('lead').parentElement).toHaveAttribute('aria-hidden', 'true')
    })

    it('TextField is disabled when asked', () => {
      render(<TextField aria-label="Name" disabled />)
      expect(screen.getByRole('textbox', { name: 'Name' })).toBeDisabled()
    })

    it('TextArea merges the kit line height with a caller style and keeps dir="auto"', () => {
      render(<TextArea aria-label="Notes" value="" onChange={() => undefined} style={{ marginBlockEnd: 8 }} />)
      const area = screen.getByRole('textbox', { name: 'Notes' })
      expect(area).toHaveAttribute('dir', 'auto')
      expect(area.style.lineHeight).toBe(String(FIELD_METRICS.lineHeight))
      expect(area.style.marginBlockEnd).toBe('8px')
    })
  })

  describe('selects', () => {
    // The native <select> was replaced by the kit's own dropdown; its full behaviour is
    // tests/component/ui-select.test.tsx. Here: the kit still offers it, with real, disableable options.
    const options = [
      { value: 'a', label: 'Alpha' },
      { value: 'b', label: 'Beta', disabled: true },
      { value: 'c', label: 'Gamma' }
    ]

    it('Select is a button combobox with real, disableable options', async () => {
      const user = userEvent.setup()
      const onChange = vi.fn()
      render(<Select aria-label="Model" value="a" options={options} onValueChange={onChange} />)
      const select = screen.getByRole('combobox', { name: 'Model' })
      expect(select.tagName).toBe('BUTTON')
      expect(await optionRows(select, user)).toEqual([
        { value: 'a', label: 'Alpha', disabled: false },
        { value: 'b', label: 'Beta', disabled: true },
        { value: 'c', label: 'Gamma', disabled: false }
      ])
      await chooseValue(select, 'c', user)
      expect(onChange).toHaveBeenCalledWith('c')
    })

    it('a disabled select is disabled', () => {
      render(<Select aria-label="Ratio" disabled value="a" options={options} onValueChange={() => undefined} />)
      expect(screen.getByRole('combobox', { name: 'Ratio' })).toBeDisabled()
    })
  })

  describe('chips', () => {
    function FilterHarness({ disabled = false }: { disabled?: boolean }): React.JSX.Element {
      const [on, setOn] = useState(false)
      return <FilterChip label="T2I" selected={on} onToggle={setOn} testId="chip" accent="var(--accent)" disabled={disabled} />
    }

    it('FilterChip is a checkbox that Enter and Space toggle', async () => {
      const user = userEvent.setup()
      render(<FilterHarness />)
      const chip = screen.getByRole('checkbox', { name: 'T2I' })
      expect(chip).toHaveAttribute('aria-checked', 'false')
      act(() => chip.focus())
      await user.keyboard('{Enter}')
      expect(chip).toHaveAttribute('aria-checked', 'true')
      expect(chip).toHaveAttribute('data-accent', 'true')
      await user.keyboard(' ')
      expect(chip).toHaveAttribute('aria-checked', 'false')
    })

    it('FilterChip does not toggle while disabled', async () => {
      const user = userEvent.setup()
      render(<FilterHarness disabled />)
      const chip = screen.getByRole('checkbox', { name: 'T2I' })
      await user.click(chip)
      expect(chip).toHaveAttribute('aria-checked', 'false')
    })

    it('SuggestionChip is a button that runs its suggestion', async () => {
      const user = userEvent.setup()
      const onClick = vi.fn()
      render(<SuggestionChip label="A cat on a skateboard" onClick={onClick} testId="example-chip" />)
      const chip = screen.getByTestId('example-chip')
      expect(chip).toHaveAccessibleName('A cat on a skateboard')
      act(() => chip.focus())
      await user.keyboard('{Enter}')
      await user.keyboard(' ')
      expect(onClick).toHaveBeenCalledTimes(2)
    })
  })

  describe('segmented control', () => {
    function Harness({ dir }: { dir?: 'rtl' | 'ltr' }): React.JSX.Element {
      const [value, setValue] = useState<'day' | 'week' | 'month' | 'year'>('week')
      return (
        <div dir={dir}>
          <SegmentedControl
            label="Range"
            value={value}
            onChange={setValue}
            options={[
              { value: 'day', label: 'Day' },
              { value: 'week', label: 'Week' },
              { value: 'month', label: 'Month', disabled: true },
              { value: 'year', label: 'Year' }
            ]}
          />
        </div>
      )
    }

    it('is a radio group with one tab stop, moved by the arrow keys', async () => {
      const user = userEvent.setup()
      render(<Harness />)
      const group = screen.getByRole('radiogroup', { name: 'Range' })
      const radio = (name: string): HTMLElement => within(group).getByRole('radio', { name })
      expect(radio('Week')).toHaveAttribute('aria-checked', 'true')
      expect(radio('Week')).toHaveAttribute('tabindex', '0')
      expect(radio('Day')).toHaveAttribute('tabindex', '-1')
      act(() => radio('Week').focus())
      // The disabled option is skipped.
      await user.keyboard('{ArrowRight}')
      expect(radio('Year')).toHaveAttribute('aria-checked', 'true')
      expect(radio('Year')).toHaveFocus()
      await user.keyboard('{ArrowRight}')
      expect(radio('Day')).toHaveAttribute('aria-checked', 'true')
      await user.keyboard('{ArrowLeft}')
      expect(radio('Year')).toHaveAttribute('aria-checked', 'true')
      await user.keyboard('{Home}')
      expect(radio('Day')).toHaveAttribute('aria-checked', 'true')
      await user.keyboard('{End}')
      expect(radio('Year')).toHaveAttribute('aria-checked', 'true')
      expect(radio('Month')).toBeDisabled()
    })

    it('mirrors the arrow keys in RTL', async () => {
      const user = userEvent.setup()
      render(<Harness dir="rtl" />)
      const radio = (name: string): HTMLElement => screen.getByRole('radio', { name })
      act(() => radio('Week').focus())
      await user.keyboard('{ArrowLeft}')
      expect(radio('Year')).toHaveAttribute('aria-checked', 'true')
      await user.keyboard('{ArrowRight}')
      expect(radio('Week')).toHaveAttribute('aria-checked', 'true')
    })
  })

  describe('switch, checkbox, radio', () => {
    it('Switch is a named switch that Enter and Space toggle, inert when disabled', async () => {
      const user = userEvent.setup()
      function Harness({ disabled = false }: { disabled?: boolean }): React.JSX.Element {
        const [on, setOn] = useState(false)
        return <Switch label={disabled ? 'Locked' : 'Wi-Fi'} checked={on} onChange={setOn} disabled={disabled} />
      }
      render(
        <>
          <Harness />
          <Harness disabled />
        </>
      )
      const sw = screen.getByRole('switch', { name: 'Wi-Fi' })
      expect(sw).toHaveAttribute('aria-checked', 'false')
      act(() => sw.focus())
      await user.keyboard('{Enter}')
      expect(sw).toHaveAttribute('aria-checked', 'true')
      await user.keyboard(' ')
      expect(sw).toHaveAttribute('aria-checked', 'false')
      const locked = screen.getByRole('switch', { name: 'Locked' })
      await user.click(locked)
      expect(locked).toHaveAttribute('aria-checked', 'false')
      // The thumb moves through the stylesheet (translate × --dir), not a physical offset.
      expect((sw.firstElementChild as HTMLElement).getAttribute('style')).toBeNull()
    })

    it('Checkbox is a labelled native checkbox that Space toggles', async () => {
      const user = userEvent.setup()
      function Harness(): React.JSX.Element {
        const [on, setOn] = useState(false)
        return <Checkbox label="Keep uploads" checked={on} onChange={setOn} />
      }
      render(
        <>
          <Harness />
          <Checkbox label="Locked" checked={false} onChange={() => undefined} disabled />
        </>
      )
      const box = screen.getByRole('checkbox', { name: 'Keep uploads' })
      act(() => box.focus())
      await user.keyboard(' ')
      expect(box).toBeChecked()
      expect(screen.getByRole('checkbox', { name: 'Locked' })).toBeDisabled()
    })

    it('Radio is a native radio; a group shares a name', async () => {
      const user = userEvent.setup()
      function Harness(): React.JSX.Element {
        const [value, setValue] = useState('a')
        return (
          <>
            <Radio name="g" value="a" label="First" checked={value === 'a'} onChange={setValue} />
            <Radio name="g" value="b" label="Second" checked={value === 'b'} onChange={setValue} />
            <Radio name="g" value="c" label="Third" checked={value === 'c'} onChange={setValue} disabled />
          </>
        )
      }
      render(<Harness />)
      await user.click(screen.getByRole('radio', { name: 'Second' }))
      expect(screen.getByRole('radio', { name: 'Second' })).toBeChecked()
      expect(screen.getByRole('radio', { name: 'First' })).not.toBeChecked()
      expect(screen.getByRole('radio', { name: 'Third' })).toBeDisabled()
    })
  })

  describe('tooltip', () => {
    // one tooltip in every design, Signal's delay, gap and placement.
    it('waits 380ms, sits 7px off its anchor, above when there is room and below otherwise', () => {
      expect(TOOLTIP_DELAY_MS).toBe(380)
      const tip = { width: 80, height: 24 }
      const viewport = { width: 1000, height: 800 }
      const roomy = { x: 400, y: 300, width: 40, height: 30 }
      expect(placeTooltip(roomy, tip, viewport)).toEqual({ x: 380, y: 300 - 24 - 7, side: 'top' })
      // Too close to the top for the tip and two gaps: it goes below, 7px under the anchor.
      const cramped = { x: 400, y: 30, width: 40, height: 30 }
      expect(placeTooltip(cramped, tip, viewport)).toEqual({ x: 380, y: 30 + 30 + 7, side: 'bottom' })
      expect(placeTooltip(roomy, tip, viewport, 'bottom').side).toBe('bottom')
    })

    it('shows no tooltip while its anchor is expanded', () => {
      vi.useFakeTimers()
      render(
        <Tooltip content="More actions">
          <button type="button" aria-haspopup="menu" aria-expanded="true">
            More
          </button>
        </Tooltip>
      )
      const button = screen.getByRole('button', { name: 'More' })
      fireEvent.pointerEnter(button, { pointerType: 'mouse' })
      act(() => {
        vi.advanceTimersByTime(TOOLTIP_DELAY_MS)
      })
      expect(screen.queryByRole('tooltip')).toBeNull()
    })

    it('shows after its delay on hover and hides on leave, Esc and press', () => {
      vi.useFakeTimers()
      render(<Button tooltip="Send the message" tooltipKbd="Ctrl+Enter">Send</Button>)
      const button = screen.getByRole('button', { name: 'Send' })
      fireEvent.pointerEnter(button, { pointerType: 'mouse' })
      act(() => {
        vi.advanceTimersByTime(TOOLTIP_DELAY_MS - 1)
      })
      expect(screen.queryByRole('tooltip')).toBeNull()
      act(() => {
        vi.advanceTimersByTime(1)
      })
      const tip = screen.getByRole('tooltip')
      expect(tip).toHaveTextContent('Send the message')
      expect(tip.querySelectorAll('kbd')).toHaveLength(2)
      fireEvent.pointerLeave(button)
      expect(screen.queryByRole('tooltip')).toBeNull()

      fireEvent.pointerEnter(button, { pointerType: 'mouse' })
      act(() => {
        vi.advanceTimersByTime(TOOLTIP_DELAY_MS)
      })
      expect(screen.getByRole('tooltip')).toBeInTheDocument()
      fireEvent.keyDown(document, { key: 'Escape' })
      expect(screen.queryByRole('tooltip')).toBeNull()

      fireEvent.pointerEnter(button, { pointerType: 'mouse' })
      act(() => {
        vi.advanceTimersByTime(TOOLTIP_DELAY_MS)
      })
      fireEvent.pointerDown(button)
      expect(screen.queryByRole('tooltip')).toBeNull()
    })

    it('shows at once on keyboard focus but not on a pointer focus', () => {
      render(<Tooltip content="Open the folder"><button type="button">Open</button></Tooltip>)
      const button = screen.getByRole('button', { name: 'Open' })
      act(() => button.focus())
      expect(screen.getByRole('tooltip')).toHaveTextContent('Open the folder')
      expect(button).toHaveAccessibleDescription('Open the folder')
      act(() => button.blur())
      expect(screen.queryByRole('tooltip')).toBeNull()
      fireEvent.pointerDown(button)
      act(() => button.focus())
      expect(screen.queryByRole('tooltip')).toBeNull()
    })

    it('stays hidden when code moves focus back after a press, until the keyboard is used', () => {
      render(
        <>
          <IconButton label="Prompt Director">
            <svg />
          </IconButton>
          <button type="button">Cancel</button>
        </>
      )
      const anchor = screen.getByRole('button', { name: 'Prompt Director' })
      const cancel = screen.getByRole('button', { name: 'Cancel' })
      // A click opens a dialog: focus leaves the anchor for the dialog's Cancel...
      fireEvent.pointerDown(anchor, { pointerType: 'mouse' })
      act(() => anchor.focus())
      act(() => cancel.focus())
      // ...and when the dialog closes, it hands focus back by code.
      act(() => anchor.focus())
      expect(screen.queryByRole('tooltip')).toBeNull()
      // A keyboard user tabbing back to it still gets the hint.
      act(() => cancel.focus())
      fireEvent.keyDown(document, { key: 'Tab' })
      act(() => anchor.focus())
      expect(screen.getByRole('tooltip')).toHaveTextContent('Prompt Director')
    })

    it('keeps a disabled button’s hint visible on hover and readable by a screen reader', () => {
      vi.useFakeTimers()
      render(
        <>
          <OutlinedButton disabled title="No image model can edit a frame">
            Edit all images
          </OutlinedButton>
          <IconButton label="Merge" title="Select a contiguous run of shots" disabled>
            <svg />
          </IconButton>
          <SuggestionChip label="Cat" onClick={() => undefined} disabled tooltip="Fill in the example" />
        </>
      )
      const edit = screen.getByRole('button', { name: 'Edit all images' })
      const merge = screen.getByRole('button', { name: 'Merge' })
      const chip = screen.getByRole('button', { name: 'Cat' })
      expect(edit).toHaveAccessibleDescription('No image model can edit a frame')
      expect(edit).toHaveAttribute('title', 'No image model can edit a frame')
      expect(merge).toHaveAccessibleDescription('Select a contiguous run of shots')
      expect(chip).toHaveAttribute('title', 'Fill in the example')
      // The native hint is the one that shows, so the kit's own never doubles it.
      fireEvent.pointerEnter(edit, { pointerType: 'mouse' })
      act(() => {
        vi.advanceTimersByTime(TOOLTIP_DELAY_MS)
      })
      expect(screen.queryByRole('tooltip')).toBeNull()
    })

    it('clears its timer when the anchor unmounts', () => {
      vi.useFakeTimers()
      const { unmount } = render(<Button tooltip="Later">Go</Button>)
      fireEvent.pointerEnter(screen.getByRole('button', { name: 'Go' }), { pointerType: 'mouse' })
      unmount()
      expect(vi.getTimerCount()).toBe(0)
    })

    it('is suppressed on keyboard focus too while its anchor is expanded', () => {
      render(
        <IconButton label="Menu" aria-haspopup="menu" aria-expanded>
          <svg />
        </IconButton>
      )
      act(() => screen.getByRole('button', { name: 'Menu' }).focus())
      expect(screen.queryByRole('tooltip')).toBeNull()
    })

    it('still shows on an expanded disclosure toggle that opens no popup', () => {
      // The title bar's nav toggle is aria-expanded while the pane beside it is open; the pane
      // is not under the button, so its hint must stay.
      vi.useFakeTimers()
      render(
        <IconButton label="Collapse navigation" aria-expanded>
          <svg />
        </IconButton>
      )
      const button = screen.getByRole('button', { name: 'Collapse navigation' })
      act(() => button.focus())
      expect(screen.getByRole('tooltip')).toHaveTextContent('Collapse navigation')
      act(() => button.blur())
      fireEvent.pointerEnter(button, { pointerType: 'mouse' })
      act(() => {
        vi.advanceTimersByTime(TOOLTIP_DELAY_MS)
      })
      expect(screen.getByRole('tooltip')).toHaveTextContent('Collapse navigation')
    })
  })

  describe('read-only pieces', () => {
    it('Badge, Kbd, Spinner, ProgressBar and Divider expose the right semantics', () => {
      render(
        <>
          <Badge tone="success">Ready</Badge>
          <Kbd>Ctrl+K</Kbd>
          <Spinner label="Loading models" />
          <Spinner testId="decor" />
          <ProgressBar value={0.42} label="Upload" />
          <ProgressBar value={7} label="Overflow" />
          <Divider />
          <Divider orientation="vertical" />
        </>
      )
      expect(screen.getByText('Ready')).toHaveAttribute('data-tone', 'success')
      expect(document.querySelectorAll('kbd')).toHaveLength(2)
      expect(screen.getByRole('progressbar', { name: 'Loading models' })).not.toHaveAttribute('aria-valuenow')
      expect(screen.getByTestId('decor')).toHaveAttribute('aria-hidden', 'true')
      expect(screen.getByRole('progressbar', { name: 'Upload' })).toHaveAttribute('aria-valuenow', '42')
      expect(screen.getByRole('progressbar', { name: 'Overflow' })).toHaveAttribute('aria-valuenow', '100')
      const separators = screen.getAllByRole('separator')
      expect(separators.map((s) => s.getAttribute('aria-orientation'))).toEqual(['horizontal', 'vertical'])
    })

    it('MiniBadge, TypeChip and EmptyState render their text', () => {
      render(
        <>
          <MiniBadge label="Custom" color="var(--accent-text)" />
          <MiniBadge label="Plain" />
          <TypeChip type="T2I" />
          <EmptyState icon={<svg />} title="No chats yet" subtitle="Start one below" hint="Ctrl+N" />
        </>
      )
      expect(screen.getByText('Custom')).toHaveAttribute('data-tone', 'tint')
      expect(screen.getByText('Plain')).toHaveAttribute('data-tone', 'neutral')
      expect(screen.getByText('T2I')).toHaveAttribute('data-tone', 'type')
      expect(screen.getByRole('heading', { name: 'No chats yet' })).toBeInTheDocument()
      expect(screen.getByText('Start one below')).toBeInTheDocument()
      expect(screen.getByText('Ctrl+N')).toBeInTheDocument()
    })
  })

  describe('auto-grow (heights from the layout table)', () => {
    let scrollHeight = 0
    beforeEach(() => {
      Object.defineProperty(HTMLTextAreaElement.prototype, 'scrollHeight', {
        configurable: true,
        get: () => scrollHeight
      })
    })
    afterEach(() => {
      Reflect.deleteProperty(HTMLTextAreaElement.prototype, 'scrollHeight')
    })

    const field = FIELD_METRICS
    const line = lineHeightPx(field)
    const chrome = field.paddingBlockPx + field.borderBlockPx

    function Controlled({ initial, maxRows }: { initial: string; maxRows?: number }): React.JSX.Element {
      const [value, setValue] = useState(initial)
      return <TextArea aria-label="Notes" value={value} maxRows={maxRows} onChange={(e) => setValue(e.target.value)} />
    }

    it('starts at its minimum, grows with the content and scrolls past the maximum', () => {
      scrollHeight = 0
      render(<Controlled initial="" />)
      const area = screen.getByRole('textbox', { name: 'Notes' }) as HTMLTextAreaElement
      const limits = autoGrowLimits(field, window.innerHeight)
      expect(limits.minPx).toBe(field.minContentPx + chrome)
      expect(area.style.height).toBe(`${limits.minPx}px`)
      expect(area.style.overflowY).toBe('hidden')

      // Content a little taller than the minimum: the field follows it exactly.
      scrollHeight = limits.minPx + 2 * line
      fireEvent.change(area, { target: { value: 'a\nb\nc\nd\ne' } })
      expect(area.style.height).toBe(`${scrollHeight + field.borderBlockPx}px`)
      expect(area.style.overflowY).toBe('hidden')

      // Far taller content stops at the maximum and scrolls.
      scrollHeight = 40 * line
      fireEvent.change(area, { target: { value: 'x'.repeat(4000) } })
      expect(area.style.height).toBe(`${field.maxContentPx(window.innerHeight) + chrome}px`)
      expect(area.style.overflowY).toBe('auto')
    })

    it('honours a caller maxRows', () => {
      scrollHeight = 40 * line
      render(<Controlled initial={'x'.repeat(4000)} maxRows={3} />)
      const area = screen.getByRole('textbox', { name: 'Notes' }) as HTMLTextAreaElement
      // Three rows, but never below the field's minimum (64px, the same in every design).
      const expected = Math.max(field.minContentPx, 3 * line) + chrome
      expect(autoGrowLimits(field, window.innerHeight, { maxRows: 3 }).maxPx).toBe(expected)
      expect(area.style.height).toBe(`${expected}px`)
      expect(area.style.overflowY).toBe('auto')
    })

    it('gives the composers their limits, following the viewport', () => {
      const composer = COMPOSER_METRICS
      const composerChrome = composer.paddingBlockPx + composer.borderBlockPx
      function Composer({ value }: { value: string }): React.JSX.Element {
        const ref = useRef<HTMLTextAreaElement | null>(null)
        useAutoGrow(ref, value, 'composer')
        return <textarea aria-label="Message" ref={ref} value={value} readOnly />
      }
      scrollHeight = 100 * lineHeightPx(composer)
      const { rerender } = render(<Composer value="long" />)
      const area = screen.getByRole('textbox', { name: 'Message' }) as HTMLTextAreaElement
      expect(area.style.height).toBe(`${composer.maxContentPx(window.innerHeight) + composerChrome}px`)

      const tall = 400
      const original = Object.getOwnPropertyDescriptor(window, 'innerHeight')
      act(() => {
        Object.defineProperty(window, 'innerHeight', { configurable: true, value: tall })
        window.dispatchEvent(new Event('resize'))
      })
      rerender(<Composer value="long" />)
      expect(area.style.height).toBe(`${composer.maxContentPx(tall) + composerChrome}px`)

      scrollHeight = 0
      rerender(<Composer value="" />)
      expect(area.style.height).toBe(`${composer.minContentPx + composerChrome}px`)
      if (original) Object.defineProperty(window, 'innerHeight', original)
    })
  })
})

describe('the moved components keep their old import path', () => {
  it('SystemPromptBrowser re-exports the kit EmptyState, MiniBadge and TypeChip', () => {
    expect(Legacy.EmptyState).toBe(Feedback.EmptyState)
    expect(Legacy.MiniBadge).toBe(Feedback.MiniBadge)
    expect(Legacy.TypeChip).toBe(Feedback.TypeChip)
  })
})
