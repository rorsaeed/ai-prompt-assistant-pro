import { useEffect, useRef } from 'react'
import {
  UI_ZOOM_DEFAULT,
  UI_ZOOM_PRESETS,
  UI_ZOOM_SHORTCUTS,
  uiZoomLabel
} from '@shared/ui-zoom'
import { useConfigStore } from '../../stores/config'
import { SegmentedControl } from '../ui/controls'
import { showSnackbar } from '../ui/Snackbar'
import type { PickerPlacement } from './picker-placement'

/**
 * The interface size: one zoom for the whole window, `ui_zoom` in the config.
 * MAIN applies it as the window's zoom factor, so nothing here measures or scales; this
 * file is the picker, and the toast that names a size reached without the picker.
 *
 * One control in every design. The title bar's theme menu and Workbench's settings panel
 * both show it.
 */

/** How long the size toast stays, ms: long enough to read a number, short enough to follow a wheel. */
const ANNOUNCE_MS = 1600
/** One toast for the size, replaced in place as the wheel turns. */
const ANNOUNCE_KEY = 'ui-zoom'

/**
 * The size a control here asked for and MAIN has not echoed yet. The picker is its own
 * confirmation, so that echo is not announced.
 */
let pickedHere: number | null = null

/** Stores a size picked from a control. */
export async function pickUiZoom(percent: number): Promise<void> {
  pickedHere = percent
  try {
    await useConfigStore.getState().patch({ ui_zoom: percent })
  } catch (error) {
    pickedHere = null
    throw error
  }
}

export function useUiZoom(): number {
  return useConfigStore((s) => s.config?.ui_zoom ?? UI_ZOOM_DEFAULT)
}

/**
 * Says the new size in a toast when it changes by Ctrl + wheel, a zoom chord or a command:
 * a change with no control on screen to show it. Mounted once, beside the toast host.
 */
export function UiZoomAnnouncer(): null {
  const zoom = useConfigStore((s) => s.config?.ui_zoom)
  const shown = useRef<number | undefined>(undefined)

  useEffect(() => {
    if (zoom === undefined) return
    const previous = shown.current
    shown.current = zoom
    // The first value is the stored size the window opened with, not a change.
    if (previous === undefined || previous === zoom) return
    if (pickedHere === zoom) {
      pickedHere = null
      return
    }
    showSnackbar(`Zoom ${uiZoomLabel(zoom)}`, ANNOUNCE_MS, undefined, ANNOUNCE_KEY)
  }, [zoom])

  return null
}

export function InterfaceSizeControl({
  placement
}: {
  /** Where it is shown; only the test ids differ, so all can be on screen at once. */
  placement: PickerPlacement
}): React.JSX.Element {
  const zoom = useUiZoom()
  const isPreset = UI_ZOOM_PRESETS.some((preset) => preset === zoom)

  return (
    <div
      className="shell-zoom"
      data-testid={
        placement === 'menu' ? 'ui-zoom' : placement === 'settings' ? 'settings-ui-zoom' : 'settings-page-ui-zoom'
      }
    >
      <SegmentedControl<string>
        label="Interface size"
        // A size reached by the wheel may sit between two presets: then none is chosen.
        value={String(zoom)}
        onChange={(next) => void pickUiZoom(Number(next))}
        options={UI_ZOOM_PRESETS.map((preset) => ({
          value: String(preset),
          label: uiZoomLabel(preset),
          testId:
            placement === 'menu'
              ? `ui-zoom-option-${String(preset)}`
              : placement === 'settings'
                ? `settings-ui-zoom-option-${String(preset)}`
                : `settings-page-ui-zoom-option-${String(preset)}`
        }))}
      />
      <p
        className="shell-zoom-hint"
        data-testid={
          placement === 'menu'
            ? 'ui-zoom-hint'
            : placement === 'settings'
              ? 'settings-ui-zoom-hint'
              : 'settings-page-ui-zoom-hint'
        }
      >
        {isPreset
          ? `${UI_ZOOM_SHORTCUTS.wheel} for any size`
          : `Now ${uiZoomLabel(zoom)}. ${UI_ZOOM_SHORTCUTS.reset} returns to ${uiZoomLabel(UI_ZOOM_DEFAULT)}`}
      </p>
    </div>
  )
}
