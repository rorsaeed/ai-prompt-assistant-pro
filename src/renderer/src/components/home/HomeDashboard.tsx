import { useCallback, useEffect, useId, useRef, useState } from 'react'
import { LOCAL_ENHANCER_LABEL } from '@shared/config'
import { useNavigate } from 'react-router-dom'
import { APP_TAB_ROUTES, AppTabs, TAB_SHORTCUT_COUNT } from '@shared/app-tabs'

import type { UniversalPromptData } from '@shared/models'

import { openWriterConversation, putInComposer, startNewConversation } from '../../stores/chat-mode'

import { columnsAt, HOME_LAYOUT, launchColumnsAt } from '../../theme/layout'
import { useResolvedColors } from '../../theme/ThemeProvider'
import { showSnackbar } from '../ui/Snackbar'
import { FilledButton, Spinner, TextButton } from '../ui/controls'
import { RippleSurface } from '../Ripple'
import {
  AddCircleOutlineIcon,
  AnalyticsIcon,
  AutoFixIcon,
  CategoryIcon,
  ChatBubbleIcon,
  ChevronRightIcon,
  CollectionsBookmarkIcon,
  DrawIcon,
  ForumIcon,
  GraphicEqIcon,
  HistoryIcon,
  ImageAndVideoIcon,
  MosaicIcon,
  MovieFilterIcon,
  PhotoLibraryIcon,
  PsychologyAltIcon,
  RefreshIcon,
  TuneIcon
} from '../icons'

import { DashboardBackground } from './DashboardBackground'
import { ExamplesCarousel } from './ExamplesCarousel'

import { SourcePill, hueStyle, useElementWidth } from './parts'
import {
  ACCENT,
  buildDashboardData,
  featuredExampleFor,
  PENDING_DASHBOARD_DATA,
  quote,
  relativeTime,
  shuffledExamples,
  type DashboardData,
  type PromptExample,
  type RecentActivityItem
} from './dashboard-data'

/**
 * Port of `HomeDashboardScreen`.
 *
 * The screen reloads its data on every entry: `_loadData` runs from `initState`
 * and Home unmounts when the tab changes, so a mount is an
 * entry. That refetch is behaviour, not an accident — caching the route would
 * change it.
 *
 * `AutomaticKeepAliveClientMixin` is present on the Flutter widget but the
 * shell's `_LazyPageSwitcher` disposes the page anyway, which is why `_shuffleSeed`
 * and the future are both listed as lost on tab switch (table).
 *
 * The original Home from branch `main`, the same page in every design: the
 * hero with its round badge and gradient title, the quick-launch tiles, Featured beside
 * Recent, the capabilities and the examples, on glass cards over the animated canvas. Each
 * tile, capability, recent session and example carries its feature hue (`--home-hue`), which
 * home/home.css turns into a coloured glyph and a coloured glow and edge, stronger on hover.
 * Only colours, type and radii follow the design and theme, through tokens; the sizes the
 * grids and the carousel compute with are `HOME_LAYOUT`.
 */

export interface HomeDashboardProps {
  /**
   * The `universalDataLoader` constructor seam, which
   * `main_screen.dart` forwards from its own parameter and the widget test
   * overrides. Defaults to the bundled catalog.
   */
  universalDataLoader?: () => Promise<UniversalPromptData>
}

export function HomeDashboard({
  universalDataLoader
}: HomeDashboardProps): React.JSX.Element {
  const navigate = useNavigate()
  const { colors } = useResolvedColors()
  const layout = HOME_LAYOUT

  const [data, setData] = useState<DashboardData>(PENDING_DASHBOARD_DATA)
  const [shuffleSeed, setShuffleSeed] = useState(() => Date.now())
  const [refreshing, setRefreshing] = useState(false)

  const [outerRef, outerWidth] = useElementWidth<HTMLDivElement>()
  const [contentRef, contentWidth] = useElementWidth<HTMLDivElement>()
  // `constraints.maxWidth < 920`; the threshold is the layout table's.
  const isCompact = outerWidth > 0 && outerWidth < layout.compactBelow

  /** `_loadData`. */
  const loadData = useCallback(async (): Promise<DashboardData> => {
    const [conversations, universalData] = await Promise.all([
      window.api.conversations.list(),
      (universalDataLoader ?? (() => window.api.universalPrompts.load()))()
    ])
    return buildDashboardData({ conversations, universalData })
  }, [universalDataLoader])

  const alive = useRef(true)
  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
    }
  }, [])

  useEffect(() => {
    void (async () => {
      try {
        const next = await loadData()
        if (alive.current) setData(next)
      } catch (cause) {
        // `FutureBuilder` has no error branch: `snapshot.data ?? …` leaves the
        // pending value on screen, so a failed load renders the fallback
        // examples and an empty Recent list. The UI stays exactly
        // that, but the cause is logged — a broken IPC channel or an unreadable
        // catalog is otherwise indistinguishable from a genuinely empty one.
        console.error('Home dashboard load failed', cause)
      }
    })()
  }, [loadData])

  const refresh = useCallback(async () => {
    setRefreshing(true)
    try {
      const next = await loadData()
      if (alive.current) setData(next)
    } catch (cause) {
      // Same as the initial load.
      console.error('Home dashboard refresh failed', cause)
    } finally {
      if (alive.current) setRefreshing(false)
    }
  }, [loadData])

  /** `_goTo`. `ConversationProvider.switchTab` is a no-op — every tab
   * maps to type 0, so `_currentTabType` never changes and no listener fires
   * — leaving the tab index as the only
   * observable effect. */
  const goTo = useCallback(
    (tab: number) => {
      const route = APP_TAB_ROUTES[tab]
      if (route !== undefined) void navigate(route)
    },
    [navigate]
  )

  /** `_startNewChat`. */
  const startNewChat = useCallback(() => {
    startNewConversation()
    goTo(AppTabs.chat)
  }, [goTo])

  /** `_openRecent`. */
  const openRecent = useCallback(
    async (item: RecentActivityItem) => {
      await openWriterConversation(item.id)
      if (alive.current) goTo(AppTabs.chat)
    },
    [goTo]
  )

  /** `_copyPrompt`. */
  const copyPrompt = useCallback((example: PromptExample) => {
    // Fire-and-forget like `Clipboard.setData`, which the original also
    // leaves un-awaited — but a rejecting promise here would surface as an
    // unhandled rejection, so it is absorbed rather than dropped.
    void navigator.clipboard.writeText(example.prompt).catch(() => undefined)
    showSnackbar('Prompt copied to clipboard.', 2000)
  }, [])

  /** Use: the prompt goes in the writer's message box, unsent. */
  const usePrompt = useCallback(
    (example: PromptExample) => {
      putInComposer(example.prompt)
      goTo(AppTabs.chat)
    },
    [goTo]
  )

  const featured = featuredExampleFor(data, shuffleSeed)
  const inline = isCompact ? layout.padding.inlineCompact : layout.padding.inline

  const featuredPanel = (
    <FeaturedPromptPanel example={featured} onUse={usePrompt} />
  )
  const recentPanel = (
    <RecentSessionsPanel
      items={data.recentItems}
      onOpen={openRecent}
      onViewAll={() => goTo(AppTabs.chat)}
    />
  )

  return (
    <div className="home-root" data-testid="home-dashboard" style={homeRootStyle}>
      <DashboardBackground
        primary={colors.accent}
        secondary={colors['accent-text']}
        surface={colors.surface}
        washMid={colors['surface-app']}
        washEnd={colors['surface-inset']}
      />
      <PullToRefresh onRefresh={refresh} active={refreshing}>
        <div
          ref={outerRef}
          data-testid="home-scroll"
          className="relative h-full w-full overflow-y-auto overflow-x-hidden"
          style={{
            padding: `${layout.padding.blockStart}px ${inline}px ${layout.padding.blockEnd}px`
          }}
        >
          <div
            ref={contentRef}
            className="mx-auto flex flex-col items-stretch"
            style={{ maxWidth: layout.maxWidth, gap: layout.sectionGap }}
          >
            <HeroSection onNewChat={startNewChat} />
            <QuickLaunchGrid width={contentWidth} onNewChat={startNewChat} onNavigate={goTo} />
            {/* Featured beside Recent (6: 4), stacked below the compact width. */}
            <div
              className={isCompact ? 'flex flex-col' : 'flex items-start'}
              style={{ gap: layout.panelGap }}
            >
              <div className="min-w-0" style={isCompact ? undefined : { flex: '6 1 0' }}>
                {featuredPanel}
              </div>
              <div className="min-w-0" style={isCompact ? undefined : { flex: '4 1 0' }}>
                {recentPanel}
              </div>
            </div>
            <CapabilitiesGrid width={contentWidth} onNavigate={goTo} />
            <ExamplesCarousel
              examples={shuffledExamples(data, shuffleSeed)}
              onCopy={copyPrompt}
              onUse={usePrompt}
              onShuffle={() => setShuffleSeed((seed) => seed + 1)}
            />
          </div>
        </div>
      </PullToRefresh>
    </div>
  )
}

/**
 * The original's second hue, the cyan its hero badge and title fade into and its featured
 * eyebrow is written in (#06B6D4 / #22D3EE on main), handed to home.css as data.
 */
const homeRootStyle = { '--home-cyan': ACCENT.cyan } as React.CSSProperties

/**
 * `RefreshIndicator` over an `AlwaysScrollableScrollPhysics` scroll view.
 *
 * The page's scroll view keeps the default `dragDevices`, which exclude
 * `PointerDeviceKind.mouse` — the carousel opts mouse in explicitly and the page
 * does not. So this gesture is reachable by touch and pen and **not** by mouse,
 * exactly as on Windows today; the practical refresh path is leaving the tab and
 * coming back, which reruns the load.
 */
function PullToRefresh({
  children,
  onRefresh,
  active
}: {
  children: React.ReactNode
  onRefresh: () => Promise<void>
  active: boolean
}): React.JSX.Element {
  const start = useRef<{ y: number; scrollTop: number } | null>(null)
  const [pull, setPull] = useState(0)

  const onPointerDown = (event: React.PointerEvent<HTMLDivElement>): void => {
    if (event.pointerType === 'mouse') return
    const scroller = event.currentTarget.querySelector('[data-testid="home-scroll"]')
    start.current = { y: event.clientY, scrollTop: scroller?.scrollTop ?? 0 }
  }

  const onPointerMove = (event: React.PointerEvent<HTMLDivElement>): void => {
    const from = start.current
    if (from === null || from.scrollTop > 0) return
    setPull(Math.max(0, Math.min(event.clientY - from.y, 120)))
  }

  const onPointerUp = (): void => {
    if (pull >= 80) void onRefresh()
    start.current = null
    setPull(0)
  }

  return (
    <div
      className="relative h-full w-full"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
    >
      {pull > 0 || active ? (
        <div
          data-testid="home-refresh-indicator"
          className="home-refresh"
          style={{ opacity: active ? 1 : Math.min(pull / 80, 1) }}
        >
          {active ? (
            <Spinner size={16} />
          ) : (
            <span className="home-refresh-glyph" style={{ rotate: `${(pull / 80) * 270}deg` }}>
              <RefreshIcon size={16} />
            </span>
          )}
        </div>
      ) : null}
      {children}
    </div>
  )
}

/**
 * `_HeroSection`: the round badge on a gradient from the accent to cyan, the
 * app's name written in a gradient from the text colour through the accent to cyan (a
 * `ShaderMask` on main), the tagline, and the filled New Conversation button. Neither
 * prototype's time-of-day greeting is drawn: it is a feature the app does not have
 * (the measurements, Home).
 */
function HeroSection({ onNewChat }: { onNewChat: () => void }): React.JSX.Element {
  return (
    <header className="home-hero">
      <div className="home-hero-badge" data-testid="home-hero-badge" aria-hidden="true">
        <PsychologyAltIcon size={42} />
      </div>
      <h1 className="home-title">AI Prompt Writer</h1>
      <p className="home-tagline">Write, analyze and improve prompts for image and video models</p>
      <FilledButton
        size="lg"
        onClick={onNewChat}
        data-testid="home-new-conversation"
        className="home-hero-action"
      >
        <AddCircleOutlineIcon size={18} />
        New Conversation
      </FilledButton>
    </header>
  )
}

/** A section's heading row: its title, an optional hint, and its actions at the end. */
function SectionHead({
  id,
  title,
  hint,
  children
}: {
  id: string
  title: string
  hint?: string
  children?: React.ReactNode
}): React.JSX.Element {
  return (
    <div className="home-section-head">
      <h2 id={id} className="home-section-title">
        {title}
      </h2>
      {hint === undefined ? null : (
        <span className="home-section-hint" dir="auto">
          {hint}
        </span>
      )}
      <span className="home-spacer" />
      {children}
    </div>
  )
}

/** Space and Enter activate a `role="button"` surface; Space must not also scroll the page. */
function activateOnKey(onTap: () => void): (event: React.KeyboardEvent<HTMLDivElement>) => void {
  return (event) => {
    if (event.key !== 'Enter' && event.key !== ' ') return
    event.preventDefault()
    onTap()
  }
}

interface LaunchItem {
  title: string
  icon: React.ReactNode
  color: string
  onTap: () => void
  /** The tool is part of the release version only. */
  releaseOnly?: boolean
}

/**
 * `_QuickLaunchGrid`: 142px glass tiles on one row when the window is wide, as
 * many columns as tiles, and on 4 / 3 / 2 columns below that, each with its
 * glyph in its hue. A hovered tile grows with an overshoot and tilts its glyph (home.css).
 * The heading and its tab-shortcut hint were Workbench's; every design shows them now.
 */
function QuickLaunchGrid({
  width,
  onNewChat,
  onNavigate
}: {
  width: number
  onNewChat: () => void
  onNavigate: (tab: number) => void
}): React.JSX.Element {
  const layout = HOME_LAYOUT
  const items: LaunchItem[] = [
    { title: 'New Chat', icon: <AddCircleOutlineIcon size={38} />, color: ACCENT.violet, onTap: onNewChat },
    { title: 'Studio', icon: <ImageAndVideoIcon size={38} />, color: ACCENT.cyan, onTap: () => onNavigate(AppTabs.studio), releaseOnly: true },
    { title: 'Song Storyboard', icon: <GraphicEqIcon size={38} />, color: ACCENT.fuchsia, onTap: () => onNavigate(AppTabs.songStoryboard), releaseOnly: true },
    { title: 'Video Storyboard', icon: <MovieFilterIcon size={38} />, color: ACCENT.green, onTap: () => onNavigate(AppTabs.storyboard), releaseOnly: true },
    { title: 'SVG Studio', icon: <CategoryIcon size={38} />, color: ACCENT.amber, onTap: () => onNavigate(AppTabs.svgStudio) },
    { title: 'PromptFill', icon: <AutoFixIcon size={38} />, color: ACCENT.pink, onTap: () => onNavigate(AppTabs.promptFill), releaseOnly: true },
    { title: 'Prompts', icon: <CollectionsBookmarkIcon size={38} />, color: ACCENT.blue, onTap: () => onNavigate(AppTabs.prompts) },
    { title: 'Bulk Analysis', icon: <AnalyticsIcon size={38} />, color: ACCENT.emerald, onTap: () => onNavigate(AppTabs.bulkAnalysis) }
  ]

  const columns = launchColumnsAt(layout, width, items.length)

  return (
    <section className="flex flex-col items-stretch" aria-labelledby="home-launch-title">
      <SectionHead
        id="home-launch-title"
        title="Quick Launch"
        hint={`Ctrl+1…${TAB_SHORTCUT_COUNT} switches tabs from anywhere`}
      />
      <div
        data-testid="home-quick-launch"
        data-columns={columns}
        className="home-grid"
        style={{
          gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`,
          gridAutoRows: `${layout.launchRowHeight}px`
        }}
      >
        {items.map((item) => (
          <LaunchTile key={item.title} item={item} />
        ))}
      </div>
    </section>
  )
}

/** A tile is named by its title alone; that its tool is in the release version describes it. */
function LaunchTile({ item }: { item: LaunchItem }): React.JSX.Element {
  const id = useId()
  return (
    <RippleSurface
      role="button"
      tabIndex={0}
      aria-labelledby={`${id}-title`}
      aria-describedby={item.releaseOnly === true ? `${id}-status` : undefined}
      data-testid="home-launch-tile"
      className="home-card home-tile kit-focus"
      style={hueStyle(item.color)}
      onClick={item.onTap}
      onKeyDown={activateOnKey(item.onTap)}
    >
      <span className="home-glyph" aria-hidden="true">
        {item.icon}
      </span>
      <span id={`${id}-title`} className="home-tile-title">
        {item.title}
      </span>
      {item.releaseOnly === true ? (
        <span id={`${id}-status`} className="home-tile-status" data-testid="home-tile-status">
          Release version
        </span>
      ) : null}
    </RippleSurface>
  )
}

/** `_FeaturedPromptPanel`. */
function FeaturedPromptPanel({
  example,
  onUse
}: {
  example: PromptExample
  onUse: (example: PromptExample) => void
}): React.JSX.Element {
  return (
    <section className="flex flex-col items-stretch" aria-labelledby="home-featured-heading">
      <SectionHead id="home-featured-heading" title="Featured Prompt" />
      <div className="home-card home-panel" data-testid="home-featured">
        <div className="home-featured-head">
          <div className="flex min-w-0 flex-1 flex-col items-start">
            <span className="home-eyebrow">Featured Engine</span>
            <h3 className="home-featured-title" dir="auto">
              {example.title}
            </h3>
          </div>
          <SourcePill label={example.sourceLabel} />
        </div>
        <div className="home-quote" dir="auto">
          {quote(example.prompt)}
        </div>
        <div className="home-actions">
          <FilledButton onClick={() => onUse(example)} data-testid="home-featured-use">
            <ChatBubbleIcon size={16} />
            Use Prompt
          </FilledButton>
        </div>
      </div>
    </section>
  )
}

/** `_RecentSessionsPanel`. */
function RecentSessionsPanel({
  items,
  onOpen,
  onViewAll
}: {
  items: RecentActivityItem[]
  onOpen: (item: RecentActivityItem) => void | Promise<void>
  onViewAll: () => void
}): React.JSX.Element {
  return (
    <section
      className="flex flex-col items-stretch"
      data-testid="home-recent"
      aria-labelledby="home-recent-title"
    >
      <SectionHead id="home-recent-title" title="Recent Sessions">
        <TextButton size="sm" onClick={onViewAll} data-testid="home-view-all">
          View All
        </TextButton>
      </SectionHead>
      {items.length === 0 ? (
        <div className="home-card home-empty" data-testid="home-recent-empty">
          <span className="home-empty-glyph" aria-hidden="true">
            <HistoryIcon size={24} />
          </span>
          <span className="home-empty-text">
            Your recent conversations will appear here.
          </span>
        </div>
      ) : (
        <div className="home-recent-list">
          {items.map((item) => (
            <RecentSessionTile
              key={item.id}
              item={item}
              onTap={() => void onOpen(item)}
            />
          ))}
        </div>
      )}
    </section>
  )
}

/** `_RecentSessionTile`: a glass row led by a bar and a glyph in the kind's hue. */
function RecentSessionTile({
  item,
  onTap
}: {
  item: RecentActivityItem
  onTap: () => void
}): React.JSX.Element {
  // `_relativeTime` reads `DateTime.now` at build time; this recomputes on
  // each render for the same reason, and the E2E clock is frozen.
  const subtitle = `${item.kindLabel} · ${relativeTime(item.modifiedAt, Date.now())}`

  return (
    <RippleSurface
      role="button"
      tabIndex={0}
      data-testid="home-recent-tile"
      className="home-card home-recent-row kit-focus"
      style={hueStyle(item.color)}
      onClick={onTap}
      onKeyDown={activateOnKey(onTap)}
    >
      <span className="home-recent-bar" aria-hidden="true" />
      <span className="home-glyph" aria-hidden="true">
        <ChatBubbleIcon size={24} />
      </span>
      <span className="home-recent-text">
        <span className="home-recent-title" dir="auto">
          {item.title}
        </span>
        <span className="home-recent-meta">{subtitle}</span>
      </span>
      <span className="home-recent-chevron" aria-hidden="true">
        <ChevronRightIcon size={24} />
      </span>
    </RippleSurface>
  )
}

interface CapabilityItem {
  title: string
  body: string
  icon: React.ReactNode
  color: string
  tab: number
}

/** `_CapabilitiesGrid`: 176px glass cards on 4 / 2 / 1 columns, glyph above the text. */
function CapabilitiesGrid({
  width,
  onNavigate
}: {
  width: number
  onNavigate: (tab: number) => void
}): React.JSX.Element {
  const layout = HOME_LAYOUT
  const items: CapabilityItem[] = [
    {
      title: 'Chat',
      body: 'Write prompts with several models side by side, from words, images and videos.',
      icon: <ForumIcon size={30} />,
      color: ACCENT.violet,
      tab: AppTabs.chat
    },
    {
      title: 'SVG Studio',
      body: 'Scalable vector generation, animated SVG, previews, and export tools.',
      icon: <DrawIcon size={30} />,
      color: ACCENT.amber,
      tab: AppTabs.svgStudio
    },
    {
      title: 'Prompts',
      body: 'Browse a collection of image prompts and start from them in Chat.',
      icon: <MosaicIcon size={30} />,
      color: ACCENT.blue,
      tab: AppTabs.prompts
    },
    {
      title: 'Bulk Analysis',
      body: 'Batch-process folders of images and compare model output at scale.',
      icon: <PhotoLibraryIcon size={30} />,
      color: ACCENT.emerald,
      tab: AppTabs.bulkAnalysis
    },
    {
      // It has no tab of its own, so this card goes to Chat.
      title: LOCAL_ENHANCER_LABEL,
      body: 'The app’s own offline model: prompt enhancement with auto mode detection for image and video.',
      icon: <TuneIcon size={30} />,
      color: ACCENT.orange,
      tab: AppTabs.chat
    }
  ]

  const columns = columnsAt(layout.capabilityColumns, width)

  return (
    <section className="flex flex-col items-stretch" aria-labelledby="home-capabilities-title">
      <SectionHead id="home-capabilities-title" title="Capabilities" />
      <div
        data-testid="home-capabilities"
        data-columns={columns}
        className="home-grid"
        style={{
          gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`,
          gridAutoRows: `${layout.capabilityRowHeight}px`
        }}
      >
        {items.map((item) => (
          <RippleSurface
            key={item.title}
            role="button"
            tabIndex={0}
            data-testid="home-capability-card"
            className="home-card home-cap kit-focus"
            style={hueStyle(item.color)}
            onClick={() => onNavigate(item.tab)}
            onKeyDown={activateOnKey(() => onNavigate(item.tab))}
          >
            <span className="home-glyph" aria-hidden="true">
              {item.icon}
            </span>
            <span className="home-cap-text">
              <span className="home-cap-title">{item.title}</span>
              <span className="home-cap-body">{item.body}</span>
            </span>
          </RippleSurface>
        ))}
      </div>
    </section>
  )
}
