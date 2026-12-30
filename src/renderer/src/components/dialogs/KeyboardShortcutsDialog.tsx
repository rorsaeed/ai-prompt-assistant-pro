import { APP_TAB_LABELS, AppTabs, TAB_SHORTCUT_COUNT } from '@shared/app-tabs'
import { UI_ZOOM_DEFAULT, UI_ZOOM_SHORTCUTS, uiZoomLabel } from '@shared/ui-zoom'
import { shortcutLabel } from '../../shortcuts'
import { useConfigStore } from '../../stores/config'
import { Dialog, DialogBody, DialogTitle } from '../ui/Dialog'
import { IconButton, Kbd, Switch } from '../ui/controls'
import { CloseIcon, KeyboardIcon } from '../icons'

/**
 * Accelerator strings come from `shortcutLabel` and tab names from
 * `APP_TAB_LABELS`, so a rebinding cannot leave this dialog lying. The chat row
 * reads the live preference for the same reason.
 *
 * The kit's dialog head, keycaps and switch, with the sections laid out as
 * Signal's shortcut grid (columns of at least 220px). Each chord is one keycap whose text is
 * the chord as written ("Ctrl+5"), and a row with two chords shows both caps.
 */

type Row = readonly [chords: readonly string[], description: string]

export function KeyboardShortcutsDialog({
  open,
  onClose
}: {
  open: boolean
  onClose: () => void
}): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const sendWithEnter = config?.send_with_enter ?? false

  return (
    <Dialog
      open={open}
      onClose={onClose}
      label="Keyboard Shortcuts"
      maxWidth={640}
      maxHeight={680}
      testId="shortcuts-dialog"
    >
      <div className="gd-head">
        <span className="gd-tile" aria-hidden="true">
          <KeyboardIcon size={20} />
        </span>
        <div className="gd-head-text">
          <DialogTitle>Keyboard Shortcuts</DialogTitle>
          <p className="gd-sub">Every key the app answers to</p>
        </div>
        <IconButton label="Close" onClick={onClose}>
          <CloseIcon size={18} />
        </IconButton>
      </div>
      <DialogBody>
        <div className="gd-keys">
          <div className="gd-keys-stack">
            <Section
              title="Global"
              rows={[
                [[shortcutLabel('commandPalette')], 'Search everything'],
                [[shortcutLabel('newSession')], 'New chat or session'],
                [[shortcutLabel('toggleHistory')], 'Show or hide history'],
                [[shortcutLabel('toggleSettings')], 'Collapse or expand settings'],
                [[shortcutLabel('showShortcuts'), 'F1'], 'This dialog'],
                [[shortcutLabel('openSettings')], 'Open Settings'],
                [[shortcutLabel('cancelGeneration')], 'Stop generating']
              ]}
            />
            {/* The interface size. MAIN answers these, in every dialog too. */}
            <Section
              title="Interface size"
              rows={[
                [[UI_ZOOM_SHORTCUTS.in], 'Larger'],
                [[UI_ZOOM_SHORTCUTS.out], 'Smaller'],
                [[UI_ZOOM_SHORTCUTS.reset], `Back to ${uiZoomLabel(UI_ZOOM_DEFAULT)}`],
                [[UI_ZOOM_SHORTCUTS.wheel], 'Any size']
              ]}
            />
          </div>
          <Section
            title="Switch tabs"
            // Capped at `TAB_SHORTCUT_COUNT` rather than `AppTabs.count`
            //: no tab has Ctrl+0 (it resets the
            // interface size) and there is no Ctrl+10, and advertising a chord that does
            // not exist would be worse than saying nothing.
            rows={Array.from(
              { length: Math.min(AppTabs.count, TAB_SHORTCUT_COUNT) },
              (_, i): Row => [[`Ctrl+${i + 1}`], APP_TAB_LABELS[i]!]
            )}
          />
          <div>
            <Section
              title="Chat composer"
              rows={[
                [['Ctrl+Enter'], 'Send message'],
                [['Shift+Enter'], 'New line'],
                [['Enter'], sendWithEnter ? 'Send message' : 'New line']
              ]}
            />
            {/* The one binding that is a preference rather than a fact, so it is
                editable right where it is documented — the Enter row above rewrites
                itself as this flips. */}
            <label className="gd-pref gd-card">
              <span className="min-w-0 flex-1">
                <span className="gd-pref-label block">Send message with Enter</span>
                <span className="gd-pref-help block">Off: Enter adds a new line, Ctrl+Enter sends</span>
              </span>
              <Switch
                label="Send message with Enter"
                checked={sendWithEnter}
                onChange={(next) => void patch({ send_with_enter: next })}
              />
            </label>
          </div>
        </div>
      </DialogBody>
    </Dialog>
  )
}

function Section({ title, rows }: { title: string; rows: readonly Row[] }): React.JSX.Element {
  return (
    <section>
      <h3 className="gd-section-title">{title}</h3>
      {rows.map(([chords, description]) => (
        <div key={`${chords.join(',')}-${description}`} className="gd-key-row">
          <span className="min-w-0 truncate">{description}</span>
          <span className="gd-key-caps">
            {chords.map((chord, index) => (
              <span key={chord} className="contents">
                {index > 0 ? <span aria-hidden="true">or</span> : null}
                <Kbd whole>{chord}</Kbd>
              </span>
            ))}
          </span>
        </div>
      ))}
    </section>
  )
}
