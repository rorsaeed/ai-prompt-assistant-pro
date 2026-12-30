import { useChatModeStore, type ChatMode } from '../../stores/chat-mode'
import { EditNoteIcon, SmartToyIcon } from '../icons'
import { SegmentedControl, type SegmentOption } from '../ui/controls'

const OPTIONS: ReadonlyArray<SegmentOption<ChatMode>> = [
  {
    value: 'writer',
    label: (
      <>
        <EditNoteIcon size={14} />
        Prompt writer
      </>
    ),
    testId: 'chat-mode-writer'
  },
  {
    value: 'agent',
    label: (
      <>
        <SmartToyIcon size={14} />
        Agent
      </>
    ),
    testId: 'chat-mode-agent'
  }
]

/** The Chat tab's mode: the prompt writer, or the note on the agent. Both headers put it in the same place. */
export function ChatModeToggle(): React.JSX.Element {
  const mode = useChatModeStore((s) => s.mode)
  const setMode = useChatModeStore((s) => s.setMode)
  return (
    <SegmentedControl
      label="Chat mode"
      size="sm"
      testId="chat-mode-toggle"
      className="chat-mode-toggle"
      value={mode}
      onChange={setMode}
      options={OPTIONS}
    />
  )
}
