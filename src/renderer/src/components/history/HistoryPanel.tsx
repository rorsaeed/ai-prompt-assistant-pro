import { useEffect, useState, type ReactNode } from 'react'
import { densityFromConfig, viewModeFromConfig } from '../../history-grouping'

import { startNewConversation } from '../../stores/chat-mode'
import { useConfigStore } from '../../stores/config'
import { useHistoryStore } from '../../stores/history'

import { tabHasHistory, useShellStore } from '../../stores/shell'
import { useDesign } from '../../theme/design'
import {
  Menu,
  MenuGroup,
  MenuGroupLabel,
  MenuItem,
  MenuPopup,
  MenuRadioGroup,
  MenuRadioItem,
  MenuSeparator,
  MenuTrigger
} from '../ui/Menu'
import { Button, IconButton, Spinner } from '../ui/controls'
import {
  AddIcon,
  ChevronLeftIcon,
  CloseIcon,
  CreateFolderIcon,
  ExpandMoreIcon,
  HistoryIcon,
  MoreVertIcon,
  TuneIcon
} from '../icons'
import { ConversationSearchBar } from './SearchBar'
import { ConversationTree } from './ConversationTree'
import { ChatRecentList } from './HistoryRecentList'
import { FolderDialog } from './FolderDialog'
import {
  HISTORY_DENSITY_OPTIONS,
  HISTORY_VIEW_OPTIONS,
  pickHistoryDensity,
  pickHistoryViewMode,
  useHistoryListOptions
} from './history-options'

/**
 * Each design arranges the same controls its own way. Signal: the block under the sidebar's navigation, an eyebrow head
 * ("History") holding New folder, History options and Hide as 24px icon buttons, then a
 * full-width 26px New Chat split button (New Session elsewhere) and a 28px search.
 * Workbench: the history card's 48px head with the tab's title ("Chats",
 * "Studio sessions") and New, New Chat options, New folder, History options and Hide as 28px
 * icon buttons, then a 32px search. The list follows. The arrangement is the one place this
 * folder reads the design; the paint is history/history.css.
 */

/** The panel's chrome, which HistoryPanel hands to whichever list the tab shows. */
interface PanelChrome {
  asPersistentPanel: boolean
  onCollapse: (() => void) | undefined
}

export function HistoryPanel({
  asPersistentPanel = false,
  onCollapse
}: {
  asPersistentPanel?: boolean
  onCollapse?: () => void
}): React.JSX.Element | null {
  const activeTab = useShellStore((s) => s.selectedIndex)
  if (!tabHasHistory(activeTab)) return null
  const chrome: PanelChrome = { asPersistentPanel, onCollapse }
  const onOpened = (): void => {
    if (!asPersistentPanel) onCollapse?.()
  }

  return (
    <div className="history-panel" data-testid="history-panel">
      <ConversationsList chrome={chrome} onOpened={onOpened} />
    </div>
  )
}

/** What one tab puts into the shared frame. */
interface FrameProps {
  chrome: PanelChrome
  /** Workbench's card title. */
  title: string
  /** "New Chat" or "New Session". */
  newLabel: string
  newTestId: string
  newDisabled?: boolean
  onNew: () => void
  /** Chat's "New Chat Options" menu items; absent on the session tabs. */
  newOptions?: ReactNode
  newFolderTestId: string
  onNewFolder: () => void
  query: string
  onSearch: (query: string) => void
  /** The list itself: a spinner, the tree or the recent list. */
  children: ReactNode
}

function HistoryFrame(props: FrameProps): React.JSX.Element {
  const design = useDesign()
  const { chrome } = props

  const newFolder = (
    <IconButton label="New folder" size="sm" data-testid={props.newFolderTestId} onClick={props.onNewFolder}>
      <CreateFolderIcon />
    </IconButton>
  )
  const hide =
    chrome.asPersistentPanel && chrome.onCollapse !== undefined ? (
      <IconButton label="Hide history" size="sm" data-testid="history-collapse" onClick={chrome.onCollapse}>
        <ChevronLeftIcon />
      </IconButton>
    ) : !chrome.asPersistentPanel ? (
      <IconButton label="Close" size="sm" onClick={() => chrome.onCollapse?.()}>
        <CloseIcon />
      </IconButton>
    ) : null
  const newOptionsMenu = (trigger: React.JSX.Element, glyph: ReactNode): ReactNode =>
    props.newOptions === undefined ? null : (
      <Menu>
        <MenuTrigger render={trigger}>{glyph}</MenuTrigger>
        <MenuPopup label="New Chat Options" align="end">
          {props.newOptions}
        </MenuPopup>
      </Menu>
    )

  if (design === 'workbench') {
    return (
      <>
        <div className="history-head">
          <h2 className="history-heading min-w-0 flex-1 truncate">{props.title}</h2>
          <IconButton
            label={props.newLabel}
            size="sm"
            tooltipKbd="Ctrl+N"
            aria-keyshortcuts="Control+N"
            data-testid={props.newTestId}
            disabled={props.newDisabled}
            onClick={props.onNew}
          >
            <AddIcon />
          </IconButton>
          {newOptionsMenu(
            <IconButton label="New Chat Options" size="sm" data-testid="history-new-chat-options" />,
            <ExpandMoreIcon className="motion-disclosure kit-split-chevron" />
          )}
          {newFolder}
          <HistoryOptionsMenu glyph={<MoreVertIcon />} />
          {hide}
        </div>
        <div className="history-tools">
          <ConversationSearchBar initialQuery={props.query} onSearchChanged={props.onSearch} />
        </div>
        <div className="history-scroll">{props.children}</div>
      </>
    )
  }

  const newMain = (className: string): React.JSX.Element => (
    <Button
      variant="tonal"
      size="sm"
      className={className}
      tooltipKbd="Ctrl+N"
      aria-keyshortcuts="Control+N"
      data-testid={props.newTestId}
      disabled={props.newDisabled}
      onClick={props.onNew}
    >
      <AddIcon />
      <span className="history-new-label">{props.newLabel}</span>
    </Button>
  )

  return (
    <>
      <div className="history-head">
        <h2 className="history-heading min-w-0 flex-1 truncate">History</h2>
        {newFolder}
        <HistoryOptionsMenu glyph={<TuneIcon />} />
        {hide}
      </div>
      <div className="history-tools">
        <div className="history-new">
          {props.newOptions === undefined ? (
            newMain('history-new-block')
          ) : (
            <div role="group" className="kit-split" data-variant="tonal" data-size="sm">
              {newMain('kit-split-main')}
              {newOptionsMenu(
                <Button
                  variant="tonal"
                  size="sm"
                  className="kit-split-caret"
                  aria-label="New Chat Options"
                  tooltip="New Chat Options"
                  data-testid="history-new-chat-options"
                />,
                <ExpandMoreIcon size={14} className="motion-disclosure kit-split-chevron" />
              )}
            </div>
          )}
        </div>
        <ConversationSearchBar initialQuery={props.query} onSearchChanged={props.onSearch} />
      </div>
      <div className="history-scroll">{props.children}</div>
    </>
  )
}

/** The list while the first load is in flight: `tree ?? const Center(child: CircularProgressIndicator)`. */
function ListLoading(): React.JSX.Element {
  return (
    <div className="history-loading">
      <Spinner label="Loading" size={24} />
    </div>
  )
}

/** View mode and density, the two things about the list itself worth changing (`history-options`). */
function HistoryOptionsMenu({ glyph }: { glyph: ReactNode }): React.JSX.Element {
  const { viewMode, density } = useHistoryListOptions()

  return (
    <Menu>
      <MenuTrigger render={<IconButton label="History options" size="sm" data-testid="history-options" />}>
        {glyph}
      </MenuTrigger>
      <MenuPopup label="History options" align="end">
        <MenuGroup>
          <MenuGroupLabel>View</MenuGroupLabel>
          <MenuRadioGroup
            value={viewMode}
            onValueChange={pickHistoryViewMode}
          >
            {HISTORY_VIEW_OPTIONS.map((option) => (
              <MenuRadioItem
                key={option.key}
                value={option.value}
                closeOnClick
                testId={`history-option-${option.key}`}
              >
                {option.label}
              </MenuRadioItem>
            ))}
          </MenuRadioGroup>
        </MenuGroup>
        <MenuSeparator />
        <MenuGroup>
          <MenuGroupLabel>Density</MenuGroupLabel>
          <MenuRadioGroup
            value={density}
            onValueChange={pickHistoryDensity}
          >
            {HISTORY_DENSITY_OPTIONS.map((option) => (
              <MenuRadioItem
                key={option.key}
                value={option.value}
                closeOnClick
                testId={`history-option-${option.key}`}
              >
                {option.label}
              </MenuRadioItem>
            ))}
          </MenuRadioGroup>
        </MenuGroup>
      </MenuPopup>
    </Menu>
  )
}

function ConversationsList({
  chrome,
  onOpened
}: {
  chrome: PanelChrome
  onOpened: () => void
}): React.JSX.Element {
  const history = useHistoryStore()
  const config = useConfigStore((s) => s.config)
  const [folderDialogOpen, setFolderDialogOpen] = useState(false)

  useEffect(() => {
    void history.reloadAll()
    // Intentionally runs once on mount; every mutation path reloads explicitly.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const query = history.searchQuery
  // An active search always forces the Recent view: matches can live in any
  // folder, and the folder tree would hide them behind collapsed branches.
  const recentView =
    query.length > 0 || viewModeFromConfig(config?.history_view_mode ?? 'folders') === 'recent'
  const density = densityFromConfig(config?.history_density ?? 'comfortable')

  return (
    <HistoryFrame
      chrome={chrome}
      title="Chats"
      newLabel="New Chat"
      newTestId="history-new-chat"
      onNew={() => {
        startNewConversation()
        onOpened()
      }}
      newOptions={
        <MenuItem
          onClick={() => {
            startNewConversation({ keepUploads: true })
            onOpened()
          }}
        >
          Keep Uploads
        </MenuItem>
      }
      newFolderTestId="history-new-folder"
      onNewFolder={() => setFolderDialogOpen(true)}
      query={query}
      onSearch={(next) => void history.setSearchQuery(next)}
    >
      {history.conversations === null ? (
        <ListLoading />
      ) : recentView ? (
        <ChatRecentList density={density} onOpened={onOpened} />
      ) : (
        <div data-density={density}>
          <ConversationTree onOpened={onOpened} />
        </div>
      )}
      <FolderDialog
        open={folderDialogOpen}
        title="New Folder"
        onClose={() => setFolderDialogOpen(false)}
        onSave={async (name) => {
          await window.api.folders.create(name, null)
          await history.loadFolders()
        }}
      />
    </HistoryFrame>
  )
}

/**
 * 48px rail shown in place of the panel when history is hidden. Mirrors the
 * settings rail so both edges of the shell behave the same way.
 */
export function CollapsedHistoryRail({
  onExpand
}: {
  onExpand: () => void
}): React.JSX.Element {
  // Workbench's 48px rail card. Signal folds history to a row inside its sidebar instead (AppShell).
  return (
    <div role="group" aria-label="History" className="shell-history-rail" data-testid="collapsed-history-rail">
      <IconButton
        label="Show history"
        tooltipKbd="Ctrl+H"
        aria-keyshortcuts="Control+H"
        data-testid="rail-expand-history"
        onClick={onExpand}
      >
        <HistoryIcon />
      </IconButton>
    </div>
  )
}
