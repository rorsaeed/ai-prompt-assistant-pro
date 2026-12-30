import { useEffect, useRef, useState } from 'react'
import { SOURCE_PAGE_URL } from '../../links'

import { AppIcon } from '../ui/AppIcon'
import { Dialog } from '../ui/Dialog'
import { Badge, IconButton } from '../ui/controls'
import { RippleSurface } from '../Ripple'
import {
  ChevronRightIcon,
  CloseIcon,
  LanguageIcon
} from '../icons'

/** The app's mark, its version, what it is, where its source is, and its licence. */

/** The mark's edge, in CSS pixels; `.gd-about-mark` is the same square. */
const ABOUT_MARK_SIZE = 88

const DESCRIPTION = [
  'A prompt writer for image and video models.',
  'Write, analyze and improve prompts with online',
  'and local models, side by side.'
].join('\n')

function LinkTile({
  icon,
  label,
  sublabel,
  testId,
  onClick
}: {
  icon: React.JSX.Element
  label: string
  sublabel: string
  testId: string
  onClick: () => void
}): React.JSX.Element {
  return (
    <RippleSurface
      role="button"
      tabIndex={0}
      data-testid={testId}
      aria-label={label}
      onClick={onClick}
      onKeyDown={(event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault()
          onClick()
        }
      }}
      className="gd-link gd-card"
    >
      <span className="gd-tile" aria-hidden="true">
        {icon}
      </span>
      <span className="gd-link-text">
        <span className="gd-link-label">{label}</span>
        <span className="gd-link-sub" dir="ltr">
          {sublabel}
        </span>
      </span>
      <ChevronRightIcon size={16} className="gd-chevron" />
    </RippleSurface>
  )
}

export function AboutDialog({
  open,
  onClose
}: {
  open: boolean
  onClose: () => void
}): React.JSX.Element {
  const [version, setVersion] = useState('')
  // `_loadPackageInfo` awaits and then `setState`s.
  // Its own `if (mounted)` guard is what this ref reproduces: the dialog can be
  // dismissed inside the round trip, and in a test environment it can be torn
  // down entirely.
  const mounted = useRef(true)

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  useEffect(() => {
    if (!open) return
    void (async () => {
      const value = await window.api.app.version()
      if (mounted.current) setVersion(value)
    })()
  }, [open])

  return (
    <Dialog
      open={open}
      onClose={onClose}
      label="About"
      maxWidth={480}
      maxHeight={720}
      testId="about-dialog"
    >
      <div className="gd-about">
        <IconButton label="Close" data-testid="about-close" className="gd-about-close" onClick={onClose}>
          <CloseIcon size={18} />
        </IconButton>

        <div className="gd-about-mark" data-testid="about-app-mark" aria-hidden="true">
          <AppIcon size={ABOUT_MARK_SIZE} />
        </div>

        <h2 className="gd-about-name">AI Prompt Writer</h2>

        <Badge tone="accent" testId="about-version">
          {version.length > 0 ? `v${version}` : 'Loading…'}
        </Badge>

        <p className="gd-about-desc">{DESCRIPTION}</p>

        <hr className="gd-divider w-full" />

        <div className="gd-links">
          <LinkTile
            icon={<LanguageIcon size={20} />}
            label="Source code"
            sublabel="github.com/rorsaeed/ai-prompt-assistant-pro"
            testId="about-link-source"
            onClick={() => void window.api.shell.openExternal(SOURCE_PAGE_URL)}
          />
        </div>

        <hr className="gd-divider mb-4 w-full" />

        <p className="gd-fine">Free for noncommercial use, under the PolyForm Noncommercial License 1.0.0.</p>
      </div>
    </Dialog>
  )
}
