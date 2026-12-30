import { densityFromConfig, viewModeFromConfig } from '../../history-grouping'
import { useConfigStore } from '../../stores/config'
import { SegmentedControl } from '../ui/controls'

/**
 * The history list's two choices, view mode and density (moved out of
 * `HistoryPanel.tsx`). The panel's options menu offers them as radio items and the Settings
 * page as segmented controls; both read these tables and write the same config keys.
 */

/** The History options menu's two choices, each a radio group (`history-option-{key}`). */
export const HISTORY_VIEW_OPTIONS = [
  { value: 'folders', key: 'view.folders', label: 'Folders' },
  { value: 'recent', key: 'view.recent', label: 'Recent' }
] as const
export const HISTORY_DENSITY_OPTIONS = [
  { value: 'comfortable', key: 'density.comfortable', label: 'Comfortable' },
  { value: 'compact', key: 'density.compact', label: 'Compact' }
] as const

export type HistoryViewChoice = (typeof HISTORY_VIEW_OPTIONS)[number]['value']
export type HistoryDensityChoice = (typeof HISTORY_DENSITY_OPTIONS)[number]['value']

/** The stored view mode and density, read the way the history panel reads them. */
export function useHistoryListOptions(): { viewMode: HistoryViewChoice; density: HistoryDensityChoice } {
  const viewMode = useConfigStore((s) => viewModeFromConfig(s.config?.history_view_mode ?? 'folders'))
  const density = useConfigStore((s) => densityFromConfig(s.config?.history_density ?? 'comfortable'))
  return { viewMode, density }
}

/** Writes a view mode picked anywhere; anything else is ignored. */
export function pickHistoryViewMode(value: unknown): void {
  if (value === 'folders' || value === 'recent') void useConfigStore.getState().patch({ history_view_mode: value })
}

/** Writes a density picked anywhere; anything else is ignored. */
export function pickHistoryDensity(value: unknown): void {
  if (value === 'comfortable' || value === 'compact') void useConfigStore.getState().patch({ history_density: value })
}

/** Folders or Recent, as a segmented control. Options are `<testId>-<value>`. */
export function HistoryViewModeControl({ testId }: { testId: string }): React.JSX.Element {
  const { viewMode } = useHistoryListOptions()
  return (
    <SegmentedControl<HistoryViewChoice>
      label="History view"
      testId={testId}
      value={viewMode}
      onChange={pickHistoryViewMode}
      options={HISTORY_VIEW_OPTIONS.map((option) => ({
        value: option.value,
        label: option.label,
        testId: `${testId}-${option.value}`
      }))}
    />
  )
}

/** Comfortable or Compact, as a segmented control. Options are `<testId>-<value>`. */
export function HistoryDensityControl({ testId }: { testId: string }): React.JSX.Element {
  const { density } = useHistoryListOptions()
  return (
    <SegmentedControl<HistoryDensityChoice>
      label="History density"
      testId={testId}
      value={density}
      onChange={pickHistoryDensity}
      options={HISTORY_DENSITY_OPTIONS.map((option) => ({
        value: option.value,
        label: option.label,
        testId: `${testId}-${option.value}`
      }))}
    />
  )
}
