import type { ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import { APP_TAB_LABELS, APP_TAB_ROUTES, AppTabs } from '@shared/app-tabs'
import { useChatModeStore } from '../../stores/chat-mode'
import { EditNoteIcon, ExtensionIcon, GraphicEqIcon, ImageAndVideoIcon, MovieFilterIcon } from '../icons'
import { Badge, Button } from '../ui/controls'

interface ReleaseOnlyFeature {
  readonly icon: ReactNode
  readonly description: string
}

const FEATURES: Readonly<Record<number, ReleaseOnlyFeature>> = {
  [AppTabs.studio]: {
    icon: <ImageAndVideoIcon size={32} />,
    description: 'Make images and videos from your prompts, with online providers and local engines, in one history.'
  },
  [AppTabs.songStoryboard]: {
    icon: <GraphicEqIcon size={32} />,
    description: 'Turn a song into a storyboard: its parts, a scene for each, and the images and clips of the whole video.'
  },
  [AppTabs.storyboard]: {
    icon: <MovieFilterIcon size={32} />,
    description: 'Take a video apart into its shots, and write the prompts to make it again.'
  },
  [AppTabs.promptFill]: {
    icon: <ExtensionIcon size={32} />,
    description: 'Prompt templates with banks of ready values to fill them in.'
  }
}

/**
 * What a feature that this edition does not hold shows in its place: its name, what it does, and that it is available
 * only in the release version of the app.
 */
export function ReleaseOnlyPanel({
  name,
  icon,
  description
}: {
  name: string
  icon: ReactNode
  description: string
}): React.JSX.Element {
  const navigate = useNavigate()
  return (
    <div className="release-only" data-testid="release-only">
      <div className="release-only-card">
        <span className="release-only-icon" aria-hidden="true">
          {icon}
        </span>
        <Badge tone="accent">Release version only</Badge>
        <h2 className="release-only-title">{name} is available only in the release version</h2>
        <p className="release-only-text">{description}</p>
        <p className="release-only-note">
          This edition is the prompt writer: Chat, Prompts, SVG Studio and Bulk Analysis all work here.
        </p>
        <Button
          variant="primary"
          data-testid="release-only-chat"
          onClick={() => {
            useChatModeStore.getState().setMode('writer')
            void navigate(APP_TAB_ROUTES[AppTabs.chat] ?? '/chat')
          }}
        >
          <EditNoteIcon size={16} />
          Open the prompt writer
        </Button>
      </div>
    </div>
  )
}

/** A tab of the release version. */
export function ReleaseOnlyScreen({ tab }: { tab: number }): React.JSX.Element | null {
  const feature = FEATURES[tab]
  if (feature === undefined) return null
  return <ReleaseOnlyPanel name={APP_TAB_LABELS[tab] ?? ''} icon={feature.icon} description={feature.description} />
}
