import { Button } from '../ui/controls'
import { Menu, MenuItem, MenuPopup, MenuTrigger } from '../ui/Menu'
import { AddCommentIcon, ExpandMoreIcon } from '../icons'
import { ChatModeToggle } from './ChatModeToggle'

/**
 * The Chat screen's header. Both prototypes
 * move New Chat out of the composer into the screen header as a split button: the main part
 * starts a new chat, and the caret — which keeps the `chat-new` test id, as the control that
 * opens the menu — offers both entries exactly as the composer's menu did: "New Chat" and
 * "New Chat (Keep Uploads)".
 */
export function ChatHeader({
  title,
  onNewChat
}: {
  title: string
  onNewChat: (options: { keepUploads: boolean }) => void
}): React.JSX.Element {
  return (
    <header
      className="flex min-h-[48px] shrink-0 items-center gap-sm border-b border-line px-md py-xs"
      data-testid="chat-header"
    >
      <h2 dir="auto" className="min-w-0 flex-1 truncate font-display text-fs-md font-semibold text-fg">
        {title}
      </h2>
      <ChatModeToggle />
      <div role="group" aria-label="New Chat" className="kit-split" data-variant="tonal" data-size="sm">
        <Button
          variant="tonal"
          size="sm"
          className="kit-split-main"
          data-testid="chat-new-main"
          onClick={() => onNewChat({ keepUploads: false })}
        >
          <AddCommentIcon size={14} />
          New Chat
        </Button>
        <Menu>
          <MenuTrigger
            render={
              <Button
                variant="tonal"
                size="sm"
                aria-label="New Chat options"
                tooltip="New Chat options"
                className="kit-split-caret"
                data-testid="chat-new"
              />
            }
          >
            <ExpandMoreIcon size={14} className="motion-disclosure kit-split-chevron" />
          </MenuTrigger>
          <MenuPopup label="New Chat" align="end" className="min-w-[220px]">
            <MenuItem testId="chat-new-plain" onClick={() => onNewChat({ keepUploads: false })}>
              New Chat
            </MenuItem>
            <MenuItem testId="chat-new-keep-uploads" onClick={() => onNewChat({ keepUploads: true })}>
              New Chat (Keep Uploads)
            </MenuItem>
          </MenuPopup>
        </Menu>
      </div>
    </header>
  )
}
