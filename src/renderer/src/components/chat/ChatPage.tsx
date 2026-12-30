import { useChatModeStore } from '../../stores/chat-mode'
import { ReleaseOnlyPanel } from '../release-only/ReleaseOnlyScreen'
import { SmartToyIcon } from '../icons'
import { ChatModeToggle } from './ChatModeToggle'
import { ChatScreen } from './ChatScreen'
import { CoCreatorDraftScope } from './InteractiveCoCreatorBubble'

/**
 * The Chat tab: the prompt writer, and behind the toggle in its header the page that says the agent is part of the
 * release version. The co-creator's edits are kept here, above the toggle, so a switch of mode does not lose them.
 */
export function ChatPage(): React.JSX.Element {
  const mode = useChatModeStore((s) => s.mode)
  return <CoCreatorDraftScope>{mode === 'agent' ? <AgentNote /> : <ChatScreen />}</CoCreatorDraftScope>
}

function AgentNote(): React.JSX.Element {
  return (
    <div className="flex h-full min-h-0 flex-col" data-testid="chat-agent-note">
      <header className="flex min-h-[48px] shrink-0 items-center gap-sm border-b border-line px-md py-xs">
        <h2 className="min-w-0 flex-1 truncate font-display text-fs-md font-semibold text-fg">Agent</h2>
        <ChatModeToggle />
      </header>
      <ReleaseOnlyPanel
        name="Agent mode"
        icon={<SmartToyIcon size={32} />}
        description="One model that works a task through step by step: it searches the prompt library, asks other models, and makes images and videos with tools."
      />
    </div>
  )
}
