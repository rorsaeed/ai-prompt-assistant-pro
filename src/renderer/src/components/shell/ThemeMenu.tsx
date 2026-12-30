import { useLocation, useNavigate } from 'react-router-dom'
import { useConfigStore } from '../../stores/config'
import { patchAppearance } from '../../theme/theme-transition'
import { Button, IconButton, SegmentedControl } from '../ui/controls'
import { Popover, PopoverClose, PopoverPopup, PopoverTrigger } from '../ui/Popover'
import { PaletteIcon, SettingsIcon } from '../icons'
import { isSettingsPath, settingsRoute } from '../settings/settings-registry'
import { asThemeMode, THEME_MODE_CYCLE, THEME_MODE_NAMES, ThemeModeIcon, type ThemeMode } from './NavPane'
import { InterfaceSizeControl } from './InterfaceSize'
import { DesignGrid, ThemeGrid } from './ThemePicker'

/**
 * The title bar's theme menu: a popover with four sections.
 *
 * 1. Appearance — System / Light / Dark, setting `theme_mode`.
 * 2. Interface size — the whole window's zoom, setting `ui_zoom`. It sits near
 *    the top so it is still in reach when a large size has made the menu scroll.
 * 3. Design — Signal / Workbench / Stitch, setting `design_style`.
 * 4. Theme — one card per theme id.
 *
 * The design and the theme are picked from thumbnails (`ThemePicker`): a miniature
 * of the window in the colours that choice paints.
 *
 * Picking stays in the popover: the whole window repaints behind it, which is the
 * comparison the user opened it for. Escape or a click outside closes it.
 *
 * Its foot links to the Settings page, which closes the menu.
 */

export function ThemeMenu(): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const themeMode = asThemeMode(config?.theme_mode)
  const navigate = useNavigate()
  const location = useLocation()

  return (
    <Popover>
      <PopoverTrigger render={<IconButton label="Choose theme" data-testid="theme-palette" />}>
        <PaletteIcon />
      </PopoverTrigger>
      <PopoverPopup label="Choose theme" side="bottom" align="end" className="shell-theme-menu" testId="theme-menu">
        <section className="shell-theme-section">
          <h3 className="shell-theme-eyebrow">Appearance</h3>
          <SegmentedControl<ThemeMode>
            label="Theme mode"
            className="w-full"
            value={themeMode}
            // The segment just pressed has the focus, so the reveal grows from it.
            onChange={(next) => void patchAppearance({ theme_mode: next })}
            options={THEME_MODE_CYCLE.map((value) => ({
              value,
              testId: `theme-mode-option-${value}`,
              label: (
                <span className="inline-flex items-center gap-1">
                  <ThemeModeIcon mode={value} size={14} />
                  {THEME_MODE_NAMES[value]}
                </span>
              )
            }))}
          />
        </section>

        <section className="shell-theme-section">
          <h3 className="shell-theme-eyebrow">Interface size</h3>
          <InterfaceSizeControl placement="menu" />
        </section>

        {/* The visual identity sits above the palettes: it is the larger of
            the two choices, and every palette applies inside either design. */}
        <section className="shell-theme-section">
          <h3 className="shell-theme-eyebrow">Design</h3>
          <DesignGrid label="Design" placement="menu" />
        </section>

        <section className="shell-theme-section">
          <h3 className="shell-theme-eyebrow">Theme</h3>
          <ThemeGrid label="Theme" placement="menu" />
        </section>

        <div className="shell-theme-foot">
          <PopoverClose
            render={<Button variant="text" size="sm" />}
            data-testid="theme-menu-all-settings"
            onClick={() => {
              // Already on the page, it stays on the open section, as the footer's gear does.
              if (!isSettingsPath(location.pathname)) void navigate(settingsRoute())
            }}
          >
            <SettingsIcon size={14} />
            All settings…
          </PopoverClose>
        </div>
      </PopoverPopup>
    </Popover>
  )
}
