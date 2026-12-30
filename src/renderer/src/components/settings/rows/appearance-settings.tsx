import { HistoryDensityControl, HistoryViewModeControl } from '../../history/history-options'
import { InterfaceSizeControl } from '../../shell/InterfaceSize'
import { DesignGrid, ThemeGrid } from '../../shell/ThemePicker'
import { ThemeModeControl } from '../../sidebar/settings-controls'
import { SettingRow } from '../SettingRow'
import type { SettingRowProps } from '../settings-registry'

/**
 * The Appearance section's rows. The same controls as the title bar's theme
 * menu and Workbench's Workspace panel (`ThemePicker`, `InterfaceSize`, the theme-mode
 * segment), now in every design; and the history list's view and density, which the history
 * panel's options menu also offers. Design, mode and theme go through `patchAppearance`, the
 * interface size and the history list through the ordinary config patch, as everywhere else.
 */

export function DesignSetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting} layout="block">
      <DesignGrid label="Design" testId="settings-page-design" placement="page" />
    </SettingRow>
  )
}

export function ThemeModeSetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting}>
      <ThemeModeControl testId="settings-page-theme-mode" />
    </SettingRow>
  )
}

export function ColourThemeSetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting} layout="block">
      <ThemeGrid label="Colour theme" testId="settings-page-theme" placement="page" />
    </SettingRow>
  )
}

export function InterfaceSizeSetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting} layout="block">
      <InterfaceSizeControl placement="page" />
    </SettingRow>
  )
}

export function HistoryViewSetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting}>
      <HistoryViewModeControl testId="settings-page-history-view" />
    </SettingRow>
  )
}

export function HistoryDensitySetting({ setting }: SettingRowProps): React.JSX.Element {
  return (
    <SettingRow setting={setting}>
      <HistoryDensityControl testId="settings-page-history-density" />
    </SettingRow>
  )
}
