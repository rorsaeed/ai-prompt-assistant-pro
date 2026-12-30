import { useEffect, useId, useState } from 'react'
import {
  DEFAULT_REQUEST_TIMEOUT_SECONDS,
  defaultRequestTimeouts,
  REQUEST_TIMEOUT_RANGES,

  type RequestTimeoutKind
} from '@shared/request-limits'
import { useConfigStore } from '../../../stores/config'
import { Button, TextField } from '../../ui/controls'
import { showSnackbar } from '../../ui/Snackbar'
import { SettingRow } from '../SettingRow'
import type { SettingRowProps } from '../settings-registry'

/**
 * The Advanced section's rows: the request timeouts. MAIN reads them as each request starts, so
 * a change applies to the next one. A field the user empties is the default (`null`); a value outside its range
 * shows the range under the label and is never saved.
 */

/** What a field holds once its text is read: the default, a value, or nothing usable. */
type FieldReading = { readonly kind: 'default' } | { readonly kind: 'value'; readonly value: number } | { readonly kind: 'invalid' }

/** Reads a field's text: empty is the default; anything else must be a whole number in range. */
export function readWholeNumberField(text: string, min: number, max: number): FieldReading {
  const trimmed = text.trim()
  if (trimmed === '') return { kind: 'default' }
  if (!/^\d+$/u.test(trimmed)) return { kind: 'invalid' }
  const value = Number.parseInt(trimmed, 10)
  return value >= min && value <= max ? { kind: 'value', value } : { kind: 'invalid' }
}

/**
 * A whole-number field at the row's end: the default as its placeholder, a unit after it, and the
 * range message in the row's hint while the text is out of range. It commits on blur and on Enter.
 */
function WholeNumberSetting({
  setting,
  stored,
  defaultValue,
  min,
  max,
  unit,
  unitLabel,
  testId,
  onCommit
}: SettingRowProps & {
  stored: number | null
  defaultValue: number
  min: number
  max: number
  unit: string
  unitLabel: string
  testId: string
  onCommit: (value: number | null) => void
}): React.JSX.Element {
  const shown = stored === null ? '' : String(stored)
  const [draft, setDraft] = useState(shown)
  const [invalid, setInvalid] = useState(false)
  const errorId = useId()

  // A change made elsewhere (Restore defaults, an import, a reset) replaces the field's text.
  useEffect(() => {
    setDraft(shown)
    setInvalid(false)
  }, [shown])

  const commit = (): void => {
    const reading = readWholeNumberField(draft, min, max)
    if (reading.kind === 'invalid') {
      setInvalid(true)
      return
    }
    setInvalid(false)
    const next = reading.kind === 'default' ? null : reading.value
    // Typing the default spells it out; it is still saved as the default.
    const normalised = next === defaultValue && stored === null ? null : next
    if (normalised === stored) {
      setDraft(shown)
      return
    }
    onCommit(normalised)
  }

  const message = `Enter a whole number from ${min} to ${max}, or leave it empty for ${defaultValue}`
  return (
    <SettingRow
      setting={setting}
      hintLive
      hint={
        invalid ? (
          <span className="settings-page-field-error" id={errorId} data-testid={`${testId}-error`}>
            {message}
          </span>
        ) : (
          setting.hint
        )
      }
    >
      <TextField
        className="settings-page-number"
        inputMode="numeric"
        dir="ltr"
        value={draft}
        placeholder={String(defaultValue)}
        spellCheck={false}
        autoComplete="off"
        aria-label={`${setting.label} (${unitLabel})`}
        aria-invalid={invalid ? true : undefined}
        aria-errormessage={invalid ? errorId : undefined}
        data-testid={testId}
        onChange={(event) => {
          setDraft(event.target.value)
          if (invalid) setInvalid(false)
        }}
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === 'Enter') commit()
        }}
      />
      <span className="settings-page-unit" aria-hidden="true">
        {unit}
      </span>
    </SettingRow>
  )
}

function TimeoutSetting({ setting, kind }: SettingRowProps & { kind: RequestTimeoutKind }): React.JSX.Element {
  const stored = useConfigStore((s) => s.config?.request_timeout_seconds[kind] ?? null)
  const patch = useConfigStore((s) => s.patch)
  const range = REQUEST_TIMEOUT_RANGES[kind]
  return (
    <WholeNumberSetting
      setting={setting}
      stored={stored}
      defaultValue={DEFAULT_REQUEST_TIMEOUT_SECONDS[kind]}
      min={range.min}
      max={range.max}
      unit="s"
      unitLabel="seconds"
      testId={`settings-page-timeout-${kind}`}
      onCommit={(value) => void patch({ request_timeout_seconds: { [kind]: value } })}
    />
  )
}

export function ChatTimeoutSetting({ setting }: SettingRowProps): React.JSX.Element {
  return <TimeoutSetting setting={setting} kind="chat" />
}
export function SvgTimeoutSetting({ setting }: SettingRowProps): React.JSX.Element {
  return <TimeoutSetting setting={setting} kind="svg" />
}

/** Sets every timeout back to its default. */
export function AdvancedRestoreSetting({ setting }: SettingRowProps): React.JSX.Element {
  const timeouts = useConfigStore((s) => s.config?.request_timeout_seconds ?? null)
  const patch = useConfigStore((s) => s.patch)
  const atDefaults =
    timeouts === null || Object.values(timeouts).every((value) => value === null)

  const restore = (): void => {
    patch({
      request_timeout_seconds: defaultRequestTimeouts()
    }).then(
      () => showSnackbar('Advanced settings restored to their defaults.'),
      () => showSnackbar('Could not restore the advanced settings.')
    )
  }

  return (
    <SettingRow setting={setting} hintLive hint={atDefaults ? 'Already the defaults' : setting.hint}>
      <Button
        variant="outlined"
        size="sm"
        disabled={atDefaults}
        data-testid="settings-page-advanced-restore"
        onClick={restore}
      >
        Restore defaults
      </Button>
    </SettingRow>
  )
}
