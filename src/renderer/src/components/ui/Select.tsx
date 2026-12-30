import { Combobox as BaseCombobox } from '@base-ui/react/combobox'
import { Select as BaseSelect } from '@base-ui/react/select'
import {
  useState,
  type FocusEventHandler,
  type KeyboardEvent,
  type KeyboardEventHandler,
  type PointerEventHandler,
  type ReactNode
} from 'react'
import { CheckIcon, ExpandMoreIcon, SearchIcon } from '../icons'
import { Spinner } from './feedback'
import { OVERLAY_COLLISION_PADDING, OVERLAY_SIDE_OFFSET } from './Menu'
import {
  filterSelectOptions,
  highlightParts,
  isSelectSearchable,
  selectOptionRuns,
  selectedSelectOption,
  type SelectOption,
  type SelectOptionRun
} from './select-model'

export type { SelectOption } from './select-model'

/**
 * The kit dropdown: one choice out of a list, drawn by the app instead of Chromium's own
 * popup, so the open list wears the theme, the design's type and the dark surface, and can carry
 * what a native `<select>` cannot — a search field, an icon, a hint line, a badge, a disabled
 * option's reason, group headings, and the empty and loading states.
 *
 * Base UI owns the behaviour: the trigger is a `<button role="combobox">` (so a wrapping `<label>`,
 * a `<label htmlFor>` naming its `id`, or `aria-label` names it), the list is a `listbox` of
 * `option`s, and arrow keys, Home / End, typing to jump, Enter, Escape, Tab, an outside click and
 * collision flipping are Base UI's. A short list is Base UI's Select; a searchable one is its
 * Combobox with the search field inside the popup, the trigger still the form control. Both draw
 * the same rows (`kit-menu*`, the menus' glass surface and 30px rows) and the same states.
 *
 * The open list owns the keyboard: its key presses never reach a window listener behind it (the
 * app's Esc, which stops a running generation, and the storyboard's J / K / L), just as Chromium's
 * popup swallowed them.
 *
 * The trigger carries `data-value` (the chosen value) for tests and styles, and `data-testid`.
 *
 *   <Select aria-label="Quality" value={crf} onValueChange={setCrf}
 *           options={[{ value: '18', label: 'High' }, { value: '23', label: 'Normal' }]} />
 */
export interface SelectProps {
  value: string
  onValueChange: (value: string) => void
  options: readonly SelectOption[]
  /** `field` is the kit field with a chevron; `none` leaves the trigger to `className` and `renderValue`. */
  appearance?: 'field' | 'none'
  /** What the closed control shows while the value is none of the options. */
  placeholder?: string
  /** What the control and the list say when there are no options. */
  emptyText?: string
  /** The options are still being read: a spinner in the control, a line in the list. */
  loading?: boolean
  loadingText?: string
  /** A search field at the top of the list: always, never, or above eight options (`auto`). */
  searchable?: boolean | 'auto'
  searchPlaceholder?: string
  /** The closed control's content, in place of the chosen option's icon, label and badge. */
  renderValue?: (selected: SelectOption | undefined, shown: string) => ReactNode
  /** The list's accessible name; the control's `aria-label` by default. */
  popupLabel?: string
  /** Adds to the popup's own classes. */
  popupClassName?: string
  id?: string
  className?: string
  disabled?: boolean
  title?: string
  'aria-label'?: string
  'aria-labelledby'?: string
  'aria-describedby'?: string
  'data-testid'?: string
  onFocus?: FocusEventHandler<HTMLButtonElement>
  onBlur?: FocusEventHandler<HTMLButtonElement>
  onPointerEnter?: PointerEventHandler<HTMLButtonElement>
  onKeyDown?: KeyboardEventHandler<HTMLButtonElement>
}

/** The open list keeps its keys: nothing behind it (a window listener, an ancestor) acts on them. */
function keepKeys(event: KeyboardEvent<HTMLElement>): void {
  event.stopPropagation()
}

function popupClass(side: string, extra: string): string {
  return `kit-menu kit-select-popup ${side === 'top' ? 'motion-popover-in-above' : 'motion-popover-in'} ${extra}`
}

/** A label with the query's matches marked, or the plain label when there is no query. */
function Highlighted({ text, query }: { text: string; query: string }): React.JSX.Element {
  if (query.trim() === '') return <>{text}</>
  return (
    <>
      {highlightParts(text, query).map((part, index) =>
        part.match ? (
          <mark key={index} className="kit-select-mark">
            {part.text}
          </mark>
        ) : (
          <span key={index}>{part.text}</span>
        )
      )}
    </>
  )
}

/** A row's content: the icon, the label and its hint (or the disabled reason), the badge, the tick. */
function RowContent({
  option,
  query,
  indicator
}: {
  option: SelectOption
  query: string
  indicator: ReactNode
}): React.JSX.Element {
  const hint = option.disabled === true && option.disabledReason !== undefined ? option.disabledReason : option.hint
  return (
    <>
      <span className="kit-menu-check" aria-hidden="true">
        {indicator}
      </span>
      {option.icon !== undefined ? (
        <span className="kit-menu-icon" aria-hidden="true">
          {option.icon}
        </span>
      ) : null}
      <span className="kit-menu-label">
        <span className="kit-select-row-text">
          <Highlighted text={option.label} query={query} />
        </span>
        {hint !== undefined ? <span className="kit-menu-hint">{hint}</span> : null}
      </span>
      {option.badge !== undefined ? <span className="kit-select-badge">{option.badge}</span> : null}
    </>
  )
}

/** The line the list shows instead of rows: no options, still loading, or no match. */
function StatusRow({ children }: { children: ReactNode }): React.JSX.Element {
  return (
    <div className="kit-select-status" role="status">
      {children}
    </div>
  )
}

function rowTitle(option: SelectOption): string | undefined {
  return option.disabled === true ? option.disabledReason : undefined
}

/** What the closed control says, and whether that is a stand-in rather than a chosen option. */
function triggerText(
  props: SelectProps,
  selected: SelectOption | undefined
): { text: string; standIn: boolean } {
  if (selected !== undefined) return { text: selected.label, standIn: false }
  if (props.loading === true) return { text: props.loadingText ?? 'Loading…', standIn: true }
  if (props.options.length === 0) return { text: props.emptyText ?? 'No options', standIn: true }
  return { text: props.placeholder ?? props.value, standIn: true }
}

function TriggerContent({
  props,
  selected
}: {
  props: SelectProps
  selected: SelectOption | undefined
}): React.JSX.Element {
  const { text } = triggerText(props, selected)
  if (props.renderValue !== undefined) return <>{props.renderValue(selected, text)}</>
  return (
    <>
      {selected?.icon !== undefined ? (
        <span className="kit-select-icon" aria-hidden="true">
          {selected.icon}
        </span>
      ) : null}
      <span className="kit-select-value">{text}</span>
      {selected?.badge !== undefined ? <span className="kit-select-badge">{selected.badge}</span> : null}
      {props.loading === true ? <Spinner size={12} className="kit-select-spinner" /> : null}
      <ExpandMoreIcon size={14} className="kit-select-chevron" aria-hidden="true" />
    </>
  )
}

/** The trigger's props, the same on both engines. */
interface TriggerProps {
  id: string | undefined
  title: string | undefined
  'aria-label': string | undefined
  'aria-labelledby': string | undefined
  'aria-describedby': string | undefined
  'data-testid': string | undefined
  'data-value': string
  'data-placeholder': 'true' | undefined
  onFocus: FocusEventHandler<HTMLButtonElement> | undefined
  onBlur: FocusEventHandler<HTMLButtonElement> | undefined
  onPointerEnter: PointerEventHandler<HTMLButtonElement> | undefined
  onKeyDown: KeyboardEventHandler<HTMLButtonElement> | undefined
  className: string
}

function triggerProps(props: SelectProps, selected: SelectOption | undefined): TriggerProps {
  const { standIn } = triggerText(props, selected)
  const appearance = props.appearance ?? 'field'
  const base = appearance === 'field' ? 'kit-field kit-select-trigger kit-focus-field' : 'kit-select-bare'
  return {
    id: props.id,
    title: props.title,
    'aria-label': props['aria-label'],
    'aria-labelledby': props['aria-labelledby'],
    'aria-describedby': props['aria-describedby'],
    'data-testid': props['data-testid'],
    'data-value': props.value,
    'data-placeholder': standIn ? 'true' : undefined,
    onFocus: props.onFocus,
    onBlur: props.onBlur,
    onPointerEnter: props.onPointerEnter,
    onKeyDown: props.onKeyDown,
    className: `${base} ${props.className ?? ''}`
  }
}

function changeHandler(props: SelectProps): (next: unknown) => void {
  return (next) => {
    if (typeof next === 'string' && next !== props.value) props.onValueChange(next)
  }
}

/** The short list: Base UI's Select, with typing to jump. */
function PlainSelect(props: SelectProps): React.JSX.Element {
  const selected = selectedSelectOption(props.options, props.value)
  const runs = selectOptionRuns(props.options)
  const label = props.popupLabel ?? props['aria-label']
  return (
    <BaseSelect.Root
      value={props.value}
      onValueChange={changeHandler(props)}
      disabled={props.disabled ?? false}
      modal={false}
    >
      <BaseSelect.Trigger {...triggerProps(props, selected)}>
        <TriggerContent props={props} selected={selected} />
      </BaseSelect.Trigger>
      <BaseSelect.Portal>
        <BaseSelect.Positioner
          className="kit-overlay-positioner"
          side="bottom"
          align="start"
          sideOffset={OVERLAY_SIDE_OFFSET}
          collisionPadding={OVERLAY_COLLISION_PADDING}
          alignItemWithTrigger={false}
        >
          <BaseSelect.Popup
            aria-label={label}
            onKeyDown={keepKeys}
            className={(state) => popupClass(state.side, props.popupClassName ?? '')}
          >
            {props.loading === true && props.options.length === 0 ? (
              <StatusRow>{props.loadingText ?? 'Loading…'}</StatusRow>
            ) : props.options.length === 0 ? (
              <StatusRow>{props.emptyText ?? 'No options'}</StatusRow>
            ) : (
              <BaseSelect.List className="kit-select-list">
                {runs.map((run, index) => (
                  <PlainRun key={`${run.group ?? ''}-${index}`} run={run} first={index === 0} />
                ))}
              </BaseSelect.List>
            )}
          </BaseSelect.Popup>
        </BaseSelect.Positioner>
      </BaseSelect.Portal>
    </BaseSelect.Root>
  )
}

function PlainItem({ option }: { option: SelectOption }): React.JSX.Element {
  return (
    <BaseSelect.Item
      value={option.value}
      label={option.label}
      disabled={option.disabled ?? false}
      className="kit-menu-item kit-select-item"
      data-testid={option.testId}
      data-value={option.value}
      title={rowTitle(option)}
    >
      <RowContent
        option={option}
        query=""
        indicator={
          <BaseSelect.ItemIndicator className="kit-menu-indicator">
            <CheckIcon size={16} />
          </BaseSelect.ItemIndicator>
        }
      />
    </BaseSelect.Item>
  )
}

function PlainRun({ run, first }: { run: SelectOptionRun; first: boolean }): React.JSX.Element {
  const items = run.options.map((option) => <PlainItem key={option.value} option={option} />)
  const separator = first ? null : <BaseSelect.Separator className="kit-menu-sep" />
  if (run.group === undefined) {
    return (
      <>
        {separator}
        {items}
      </>
    )
  }
  return (
    <>
      {separator}
      <BaseSelect.Group className="kit-menu-group">
        <BaseSelect.GroupLabel className="kit-menu-head">{run.group}</BaseSelect.GroupLabel>
        {items}
      </BaseSelect.Group>
    </>
  )
}

/** The searchable list: Base UI's Combobox, the search field inside the popup. */
function SearchSelect(props: SelectProps): React.JSX.Element {
  const [query, setQuery] = useState('')
  const selected = selectedSelectOption(props.options, props.value)
  const shown = filterSelectOptions(props.options, query)
  const runs = selectOptionRuns(shown)
  const label = props.popupLabel ?? props['aria-label']
  return (
    <BaseCombobox.Root
      items={shown.map((option) => option.value)}
      filter={null}
      autoHighlight
      inputValue={query}
      onInputValueChange={(next) => setQuery(next)}
      onOpenChange={(open) => {
        if (!open) setQuery('')
      }}
      value={props.value}
      onValueChange={changeHandler(props)}
      disabled={props.disabled ?? false}
      modal={false}
    >
      <BaseCombobox.Trigger {...triggerProps(props, selected)}>
        <TriggerContent props={props} selected={selected} />
      </BaseCombobox.Trigger>
      <BaseCombobox.Portal>
        <BaseCombobox.Positioner
          className="kit-overlay-positioner"
          side="bottom"
          align="start"
          sideOffset={OVERLAY_SIDE_OFFSET}
          collisionPadding={OVERLAY_COLLISION_PADDING}
        >
          <BaseCombobox.Popup
            aria-label={label}
            onKeyDown={keepKeys}
            className={(state) => popupClass(state.side, `kit-select-popup-search ${props.popupClassName ?? ''}`)}
          >
            <div className="kit-select-search">
              <SearchIcon size={14} className="kit-select-search-icon" aria-hidden="true" />
              <BaseCombobox.Input
                className="kit-select-search-input"
                placeholder={props.searchPlaceholder ?? 'Search…'}
                aria-label={props.searchPlaceholder ?? 'Search'}
                data-testid={props['data-testid'] === undefined ? undefined : `${props['data-testid']}-search`}
                dir="auto"
              />
            </div>
            {props.loading === true && props.options.length === 0 ? (
              <StatusRow>{props.loadingText ?? 'Loading…'}</StatusRow>
            ) : props.options.length === 0 ? (
              <StatusRow>{props.emptyText ?? 'No options'}</StatusRow>
            ) : shown.length === 0 ? (
              <StatusRow>No match</StatusRow>
            ) : null}
            <BaseCombobox.List className="kit-select-list">
              {runs.map((run, index) => (
                <SearchRun key={`${run.group ?? ''}-${index}`} run={run} first={index === 0} query={query} />
              ))}
            </BaseCombobox.List>
          </BaseCombobox.Popup>
        </BaseCombobox.Positioner>
      </BaseCombobox.Portal>
    </BaseCombobox.Root>
  )
}

function SearchItem({ option, query }: { option: SelectOption; query: string }): React.JSX.Element {
  return (
    <BaseCombobox.Item
      value={option.value}
      disabled={option.disabled ?? false}
      className="kit-menu-item kit-select-item"
      data-testid={option.testId}
      data-value={option.value}
      title={rowTitle(option)}
    >
      <RowContent
        option={option}
        query={query}
        indicator={
          <BaseCombobox.ItemIndicator className="kit-menu-indicator">
            <CheckIcon size={16} />
          </BaseCombobox.ItemIndicator>
        }
      />
    </BaseCombobox.Item>
  )
}

function SearchRun({
  run,
  first,
  query
}: {
  run: SelectOptionRun
  first: boolean
  query: string
}): React.JSX.Element {
  const items = run.options.map((option) => <SearchItem key={option.value} option={option} query={query} />)
  const separator = first ? null : <BaseCombobox.Separator className="kit-menu-sep" />
  if (run.group === undefined) {
    return (
      <>
        {separator}
        {items}
      </>
    )
  }
  return (
    <>
      {separator}
      <BaseCombobox.Group className="kit-menu-group">
        <BaseCombobox.GroupLabel className="kit-menu-head">{run.group}</BaseCombobox.GroupLabel>
        {items}
      </BaseCombobox.Group>
    </>
  )
}

export function Select(props: SelectProps): React.JSX.Element {
  return isSelectSearchable(props.searchable ?? 'auto', props.options.length) ? (
    <SearchSelect {...props} />
  ) : (
    <PlainSelect {...props} />
  )
}
