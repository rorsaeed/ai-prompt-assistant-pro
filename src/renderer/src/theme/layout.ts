import { useDesign, type DesignStyle } from './design'

/**
 * The sizes JavaScript or a test reads (Fixed decision 8; the measurements
 * §2, composer.md §1). They live here, in TypeScript, never in a CSS variant: jsdom
 * cannot see CSS, and the auto-growing text areas compute their height from line metrics.
 *
 * Since the design unification almost every size is one shared constant — the kit
 * field, the composers, the overlays, Home and Prompts. Only two things
 * keep a per-design row in `DESIGN_LAYOUT`: the control heights (density, which follows each
 * design's type) and the shell's frame (`shell`: title bar,
 * navigation, panel widths, gutters and the window widths at which a panel turns into a rail
 * or a drawer). Where a CSS variable carries the same size (`--control-h-sm`, …), the static
 * tokens mirror this table and `tests/component/ui-kit.test.tsx` checks that they agree.
 */

/** The line metrics an auto-growing text area computes its height from. */
export interface LineMetrics {
  /** Font size in px, matching the `--fs-*` token the element is drawn with. */
  readonly fontPx: number
  /** Unitless line height; one line is `fontPx × lineHeight` px. */
  readonly lineHeight: number
  /** Block-start plus block-end padding, px. */
  readonly paddingBlockPx: number
  /** Block-start plus block-end border, px (the field's 1px edge on both sides). */
  readonly borderBlockPx: number
  /** The smallest content height, px (padding and border excluded). */
  readonly minContentPx: number
  /**
   * The largest content height for a viewport this tall, px. Taller content scrolls. A
   * caller's `maxRows` replaces it.
   */
  readonly maxContentPx: (viewportHeight: number) => number
}

/** What still differs per design: density and the window arrangement. */
export interface DesignLayout {
  /** `--control-h-sm`: small buttons, chips, the segmented options' track. */
  readonly controlHeightSm: number
  /** `--control-h`: buttons, fields, selects. */
  readonly controlHeight: number
  /** `--control-h-lg`. */
  readonly controlHeightLg: number
  /** The window frame: title bar, navigation, panels and breakpoints (shell.md §2). */
  readonly shell: ShellLayout
}

/**
 * The command palette's measured geometry. Its list keeps the selected row in view by
 * arithmetic on these numbers (CommandPalette.tsx `rowTop`), and the same numbers size the
 * rows and group headers inline, so the drawing and the arithmetic cannot disagree.
 */
export interface PaletteLayout {
  /** The popup's width, px; never wider than the window leaves. */
  readonly width: number
  /** The popup's height cap, a CSS length. */
  readonly maxHeight: string
  /** One row: a label over a subtitle, px. */
  readonly rowHeight: number
  /** One group header (Recent, Sessions, Go to, Actions), px. */
  readonly groupHeaderHeight: number
  /** The list's padding at its top and bottom, px. */
  readonly listPaddingBlock: number
}

/** One step of a measured column table: `columns` from `minWidth` px of content up. */
export interface ColumnStep {
  readonly minWidth: number
  readonly columns: number
}

/**
 * Home's sizes, the same in every design (the original Home, restored from
 * branch `main`). Its grids take their column count from the measured content width (a
 * `ResizeObserver`), so the thresholds live here rather than in CSS: jsdom sees no CSS, and
 * the component tests read the same table.
 */
export interface HomeLayout {
  /** Below this width of the scroll container the dashboard stacks Featured above Recent. */
  readonly compactBelow: number
  /** The content column's maximum width, px. */
  readonly maxWidth: number
  /** The scroll container's padding, px; `inlineCompact` below `compactBelow`. */
  readonly padding: {
    readonly blockStart: number
    readonly blockEnd: number
    readonly inline: number
    readonly inlineCompact: number
  }
  /** From this content width, px, the setup card and *Try a prompt* stand side by side. */
  readonly startBesideFrom: number
  /**
   * From this content width, px, the quick-launch tiles share one row: as many columns as
   * there are tiles, so the row is full whatever their number.
   */
  readonly launchSingleRowFrom: number
  /** Quick-launch columns below that width, widest step first; the last step is the floor. */
  readonly launchColumns: readonly ColumnStep[]
  /** Capability columns, widest step first; the last step is the floor. */
  readonly capabilityColumns: readonly ColumnStep[]
  /** Fixed quick-launch row height, px. */
  readonly launchRowHeight: number
  /** Fixed capability row height, px. */
  readonly capabilityRowHeight: number
  /** Vertical space between sections, px. */
  readonly sectionGap: number
  /** Space between Featured and Recent, side by side or stacked, px. */
  readonly panelGap: number
  /** The examples carousel's strip height and card width, px. */
  readonly carouselHeight: number
  readonly exampleCardWidth: number
  /** How far one press of a carousel arrow scrolls, px. */
  readonly carouselStep: number
}

/**
 * The Prompts tab's measured sizes. The library masonry positions every card from
 * JavaScript, and the system prompt browser animates its filter band to a height, so both
 * read their numbers here rather than from CSS (Fixed decision 8).
 */
export interface PromptsLayout {
  /** Space between masonry cards, both ways, px. */
  readonly masonryGap: number
  /** Columns at the Large thumbnail step, widest step first; the last step is the floor. */
  readonly masonryColumns: readonly ColumnStep[]
  /** Medium and Small add one and two columns to that, up to this many. */
  readonly masonryMaxColumns: number
  /**
   * The system prompt browser's filter band: its maximum height when expanded, and the
   * padding above and below its one visible row of chips when collapsed. The collapsed
   * height is one kit chip (`controlHeightSm`, a density value that still follows the
   * design) plus `2 * collapsedPaddingBlock`.
   */
  readonly browserFilters: { readonly expandedMax: number; readonly collapsedPaddingBlock: number }
  /** The system prompt browser's list column, px. */
  readonly browserListWidth: number
  /** The library detail dialog's width (px) and maximum height (vh). */
  readonly detailDialog: { readonly maxWidth: number; readonly maxHeightVh: number }
}

/**
 * The browser's collapsed filter band: one row of chips and its padding, px. The kit chip's
 * height is `--control-h-sm` (kit.css), so `chipHeight` is the active design's
 * `controlHeightSm`.
 */
export function browserFiltersCollapsedHeight(layout: PromptsLayout, chipHeight: number): number {
  return chipHeight + 2 * layout.browserFilters.collapsedPaddingBlock
}

/** The column count `steps` gives at `width`. */
export function columnsAt(steps: readonly ColumnStep[], width: number): number {
  for (const step of steps) if (width >= step.minWidth) return step.columns
  return steps[steps.length - 1]?.columns ?? 1
}

/**
 * Home's quick-launch columns at `width` for `tileCount` tiles.
 * On a wide window the count follows the tiles: a
 * fixed number leaves a hole in the row the moment a tile is added or removed, which is
 * what a fixed eight did to today's seven.
 */
export function launchColumnsAt(layout: HomeLayout, width: number, tileCount: number): number {
  if (width >= layout.launchSingleRowFrom) return Math.max(1, tileCount)
  return columnsAt(layout.launchColumns, width)
}

/** A resizable panel's width: what a reset restores, and the range a stored width is clamped to. */
export interface PanelWidth {
  readonly default: number
  readonly min: number
  readonly max: number
}

/**
 * The shell's row of the layout table (shell.md §2). Every width is px. A breakpoint named
 * `…Below` applies while `window.innerWidth` is strictly less than it; `null` means the design
 * has no such breakpoint.
 */
export interface ShellLayout {
  /** The title bar's height (`--titlebar-h`). */
  readonly titleBarHeight: number
  /** The full navigation's width when nothing else sets it (`--nav-w`). Signal's sidebar takes `history` instead. */
  readonly navWidth: number
  /** The navigation's rail width (`--nav-rail-w`). */
  readonly navRailWidth: number
  /** A navigation row in the full pane. */
  readonly navItemHeight: number
  /** A navigation row in the rail. */
  readonly navRailItemHeight: number
  /** A navigation row's glyph, px. */
  readonly navGlyph: number
  /**
   * Signal draws history inside its sidebar, so `history_panel_width` is the sidebar's width
   * and the full navigation is as wide as the history (shell.md section 4).
   */
  readonly navWidthIsHistoryWidth: boolean
  /** History: the Signal sidebar, the Workbench history card (`--history-w` is the default). */
  readonly history: PanelWidth
  /** The settings sidebar: Signal's inspector, Workbench's settings card (`--inspector-w`). */
  readonly settings: PanelWidth
  /** A collapsed history or settings rail. */
  readonly collapsedRailWidth: number
  /** Signal's history block folded to one row inside the sidebar. */
  readonly historyFoldHeight: number
  /** The space around and between the cards (`--content-gutter`). */
  readonly gutter: number
  /** The page card's corner radius (`--r-xl`). */
  readonly pageRadius: number
  /** A reading column's width (`--reading-w`). */
  readonly readingWidth: number
  /** The wide reading column (`--reading-w-wide`). */
  readonly readingWidthWide: number
  /** A resize handle's hit area. */
  readonly resizeHandleHit: number
  /** One arrow-key step of a resize handle, px (shell.md section 6). */
  readonly resizeStep: number
  /** An arrow-key step with Shift held (Workbench), or `null` where Shift changes nothing. */
  readonly resizeStepLarge: number | null
  /** Enter on a focused resize handle collapses its panel (Signal). */
  readonly resizeEnterCollapses: boolean
  /**
   * Dragging Signal's sidebar narrower than this snaps it to the rail and sets
   * `nav_pane_collapsed`; `null` where nothing snaps.
   */
  readonly navRailSnapBelow: number | null
  /** Narrower than this, the navigation is forced to its rail without changing the stored key. */
  readonly navRailBelow: number
  /** Narrower than this, the settings sidebar is an overlay drawer instead of a docked panel. */
  readonly settingsDrawerBelow: number
  /** Narrower than this, history is a drawer instead of an inline panel. */
  readonly historyInlineMin: number
  /** Narrower than this, the title-bar search stops being a centred fixed-width field. */
  readonly searchCompactBelow: number
  /** Narrower than this, the wordmark hides (Signal). */
  readonly brandNameHiddenBelow: number | null
  /** Narrower than this, the breadcrumb after the wordmark hides (Workbench). */
  readonly breadcrumbHiddenBelow: number | null
  /** Narrower than this, the search shows only its icon and keys (Workbench). */
  readonly searchIconOnlyBelow: number | null
}

/**
 * The composer frame (composer.md §1 "Frame and metrics"). The editor's padding is applied
 * inline from here, so the auto-grow arithmetic and the painted box cannot disagree; the
 * container thresholds are mirrored by the `@container composer` rules in
 * components/composer/composer.css, and a test holds the two together.
 */
export interface ComposerFrameLayout {
  /** The editor's padding, px. `blockStart + blockEnd` is `composer.paddingBlockPx`. */
  readonly editorPadding: { readonly blockStart: number; readonly blockEnd: number; readonly inline: number }
  /** At or below this frame width the Chat tools drop their labels and stay named icon buttons. */
  readonly toolLabelsHiddenAt: number
  /** At or below this frame width the composer compacts further: the model pill's label narrows. */
  readonly compactAt: number
  /** The model pill's widest inline size, px, before and after `toolLabelsHiddenAt`. */
  readonly modelPillMax: number
  readonly modelPillMaxNarrow: number
  /** A tray thumbnail's side, px. */
  readonly thumbPx: number
  /** A studio reference thumbnail's side, px: the 44px row beside the mode (composer.md §2). */
  readonly referenceThumbPx: number
  /**
   * At or below this frame width the studio helper chips drop their visible labels and stay
   * named icon buttons (composer.md §1).
   */
  readonly studioLabelsHiddenAt: number
  /**
   * A Video Studio frame slot (composer.md §2, Video Studio), px: a row `block` tall that grows
   * with its caption, showing a `thumb`-sized thumbnail box.
   */
  readonly videoSlot: {
    readonly block: number
    readonly thumb: { readonly inline: number; readonly block: number }
  }
  /**
   * The dock floats over the thread, which keeps the dock's height plus this much clear under
   * its last message.
   */
  readonly overlayClearance: number
}

/** The toast stack's placement (kit.md §3 "Toast"). */
export interface ToastLayout {
  /** The stack drops from the top centre under the title bar (every design). */
  readonly placement: 'top'
  /** Distance from the title bar, px. */
  readonly offsetPx: number
  /** Toasts on screen at once; an older one beyond this gives way to the newest. */
  readonly limit: number
}

/** Rows the kit's text area may grow to before it scrolls, when the caller names none. */
export const FIELD_DEFAULT_MAX_ROWS = 8

/**
 * The kit's multi-line field (`TextArea`), in every design: 13px at 1.5, padding 8px each block
 * side, a 1px edge, min 64px border-box like `.kit-textarea` in kit.css, eight lines at most.
 */
export const FIELD_METRICS: LineMetrics = {
  fontPx: 13,
  lineHeight: 1.5,
  paddingBlockPx: 16,
  borderBlockPx: 2,
  minContentPx: 64 - 16 - 2,
  maxContentPx: () => 13 * 1.5 * FIELD_DEFAULT_MAX_ROWS
}

/*
 * The overlays' geometry is the same in every design (Signal's), so it is written
 * once here rather than in each design's table.
 */

/**
 * The command palette, Signal's: 640px, 11vh down, min(520px, 76dvh) tall; rows min 40px with
 * padding 6px 10px, here a 13px label over a 12px subtitle, so 48px; the list is padded 6px.
 */
export const PALETTE_LAYOUT: PaletteLayout = {
  width: 640,
  maxHeight: 'min(520px, 76dvh)',
  rowHeight: 48,
  groupHeaderHeight: 28,
  listPaddingBlock: 6
}

/** The toast stack: top centre at --titlebar-h + 12px, at most three. */
export const TOAST_LAYOUT: ToastLayout = { placement: 'top', offsetPx: 12, limit: 3 }

/**
 * The Studio's model Library (the set's fixed decision 10): it fills the app's window with a 24px margin
 * on every side, up to 2000 × 1200 px, and is centred above that, with no maximise button. Below `filtersFoldBelow`
 * px of its own width its filters column folds into a drawer. The list's rows have one block size each, so
 * PageUp / PageDown and the scroll know a page's rows.
 */
export const MODEL_WINDOW_LAYOUT = {
  marginPx: 24,
  maxWidth: 2000,
  maxHeight: 1200,
  filtersFoldBelow: 1180,
  /** The filters' column beside the list, and the drawer they fold into below `filtersFoldBelow`. */
  filtersWidth: 248,
  modelRowHeight: 48,
  wayRowHeight: 44,
  groupHeaderHeight: 30,
  /**
   * A key typed in the search draws this many rows (more than the tallest list shows), and the others
   * follow in steps of as many once the typing pauses for `restAfterMs`. With 400 WanGP rows drawing them all took
   * about 150 ms of every key.
   */
  rowsAtOnce: 40,
  restAfterMs: 200
} as const

/** The same rule as CSS, for the dialog's popup: its size from the window, centred by the kit dialog's `margin: auto`. */
export function modelWindowFrameStyle(layout = MODEL_WINDOW_LAYOUT): { readonly width: string; readonly height: string } {
  return {
    width: `min(${layout.maxWidth}px, calc(100vw - ${2 * layout.marginPx}px))`,
    height: `min(${layout.maxHeight}px, calc(100vh - ${2 * layout.marginPx}px))`
  }
}

/**
 * The Home dashboard: the original page from branch `main` in every design —
 * a 1360px column, quick-launch tiles 142px tall on one row from 1220px and on 4 / 3 / 2
 * columns at 920 / 620px, capability cards 176px tall on 4 / 2 / 1 columns at 1100 / 720px, and a 372px
 * examples strip of 314px cards that an arrow moves 340px. Its spacing is main's, held to
 * the 4px grid.
 */
export const HOME_LAYOUT: HomeLayout = {
  compactBelow: 920,
  maxWidth: 1360,
  padding: { blockStart: 28, blockEnd: 40, inline: 32, inlineCompact: 16 },
  // Beside the Workspace panel at 1440 px too, so that Quick Launch stays in the first view.
  startBesideFrom: 620,
  launchSingleRowFrom: 1220,
  launchColumns: [
    { minWidth: 920, columns: 4 },
    { minWidth: 620, columns: 3 },
    { minWidth: 0, columns: 2 }
  ],
  capabilityColumns: [
    { minWidth: 1100, columns: 4 },
    { minWidth: 720, columns: 2 },
    { minWidth: 0, columns: 1 }
  ],
  launchRowHeight: 142,
  capabilityRowHeight: 176,
  sectionGap: 28,
  panelGap: 24,
  carouselHeight: 372,
  exampleCardWidth: 314,
  carouselStep: 340
}

/**
 * The composer editors' line metrics, every design (Signal's composer).
 * 15px at 1.55 (23.25px a line), padding 14 / 2, min one line, max eight lines.
 * ComposerEditor sets the font size and line height inline from
 * here, so the painted lines and the auto-grow arithmetic cannot disagree.
 */
export const COMPOSER_METRICS: LineMetrics = {
  fontPx: 15,
  lineHeight: 1.55,
  paddingBlockPx: 14 + 2,
  borderBlockPx: 0,
  minContentPx: 15 * 1.55,
  maxContentPx: () => 15 * 1.55 * 8
}

/**
 * The Chat composer's frame rows, every design (Signal's dock; S composer.css:19-24,
 * 151-168). The @container rules in
 * components/composer/composer.css mirror the thresholds and pill widths.
 */
export const CHAT_COMPOSER_FRAME = {
  editorPadding: { blockStart: 14, blockEnd: 2, inline: 18 },
  toolLabelsHiddenAt: 600,
  compactAt: 440,
  modelPillMax: 220,
  modelPillMaxNarrow: 150,
  thumbPx: 68,
  overlayClearance: 28
} as const satisfies Pick<
  ComposerFrameLayout,
  'editorPadding' | 'toolLabelsHiddenAt' | 'compactAt' | 'modelPillMax' | 'modelPillMaxNarrow' | 'thumbPx' | 'overlayClearance'
>

/**
 * The studio composers' rows, every design (Signal's studios; S composer.css:129-146,
 * 235-248). The @container rule at the end of components/studio/studio.css mirrors
 * `studioLabelsHiddenAt`.
 */
export const STUDIO_COMPOSER_FRAME = {
  referenceThumbPx: 44,
  studioLabelsHiddenAt: 440,
  videoSlot: { block: 44, thumb: { inline: 44, block: 32 } }
} as const satisfies Pick<ComposerFrameLayout, 'referenceThumbPx' | 'studioLabelsHiddenAt' | 'videoSlot'>

/** The composer frame, the same in every design. */
export const COMPOSER_FRAME: ComposerFrameLayout = { ...CHAT_COMPOSER_FRAME, ...STUDIO_COMPOSER_FRAME }

/**
 * The Prompts tab's sizes, the same in every design — Signal's: media cards
 * 12px apart (.lib-grid) on the app's own column steps (1400 / 1000 /
 * 680 px), the filter band's 168px ceiling and 10px collapsed padding, and a 360px browser list.
 */
export const PROMPTS_LAYOUT: PromptsLayout = {
  masonryGap: 12,
  masonryColumns: [
    { minWidth: 1400, columns: 4 },
    { minWidth: 1000, columns: 3 },
    { minWidth: 680, columns: 2 },
    { minWidth: 0, columns: 1 }
  ],
  masonryMaxColumns: 6,
  browserFilters: { expandedMax: 168, collapsedPaddingBlock: 10 },
  browserListWidth: 360,
  detailDialog: { maxWidth: 860, maxHeightVh: 88 }
}

/** `--control-h` and `--control-h-lg`: the same in both designs; only `--control-h-sm` differs. */
const CONTROL_HEIGHT = 32
const CONTROL_HEIGHT_LG = 40

export const DESIGN_LAYOUT: Record<DesignStyle, DesignLayout> = {
  signal: {
    controlHeightSm: 26,
    controlHeight: CONTROL_HEIGHT,
    controlHeightLg: CONTROL_HEIGHT_LG,
    // S shell.css:8-24,:79-112,:165-204; S app.js:115-132.
    shell: {
      titleBarHeight: 44,
      navWidth: 264,
      navRailWidth: 56,
      navItemHeight: 32,
      navRailItemHeight: 36,
      navGlyph: 17,
      navWidthIsHistoryWidth: true,
      history: { default: 264, min: 220, max: 400 },
      settings: { default: 328, min: 280, max: 460 },
      collapsedRailWidth: 44,
      historyFoldHeight: 30,
      gutter: 8,
      pageRadius: 16,
      readingWidth: 820,
      readingWidthWide: 980,
      resizeHandleHit: 11,
      resizeStep: 16,
      resizeStepLarge: null,
      resizeEnterCollapses: true,
      navRailSnapBelow: 170,
      navRailBelow: 1100,
      settingsDrawerBelow: 1240,
      historyInlineMin: 1100,
      searchCompactBelow: 1100,
      brandNameHiddenBelow: 1020,
      breadcrumbHiddenBelow: null,
      searchIconOnlyBelow: null
    }
  },
  workbench: {
    controlHeightSm: 28,
    controlHeight: CONTROL_HEIGHT,
    controlHeightLg: CONTROL_HEIGHT_LG,
    // W app.css:263-441,:447-480 and its responsive rules.
    shell: {
      titleBarHeight: 42,
      navWidth: 216,
      navRailWidth: 60,
      navItemHeight: 34,
      navRailItemHeight: 34,
      navGlyph: 18,
      navWidthIsHistoryWidth: false,
      history: { default: 276, min: 220, max: 440 },
      settings: { default: 328, min: 280, max: 480 },
      collapsedRailWidth: 48,
      historyFoldHeight: 48,
      gutter: 8,
      pageRadius: 16,
      readingWidth: 860,
      readingWidthWide: 1040,
      resizeHandleHit: 10,
      resizeStep: 16,
      resizeStepLarge: 48,
      resizeEnterCollapses: false,
      navRailSnapBelow: null,
      navRailBelow: 1081,
      settingsDrawerBelow: 1281,
      historyInlineMin: 1081,
      searchCompactBelow: 1180,
      brandNameHiddenBelow: null,
      breadcrumbHiddenBelow: 1180,
      searchIconOnlyBelow: 980
    }
  }
}

/** One line of `metrics`, px. */
export function lineHeightPx(metrics: LineMetrics): number {
  return metrics.fontPx * metrics.lineHeight
}

export function layoutFor(design: DesignStyle): DesignLayout {
  return DESIGN_LAYOUT[design]
}

/** The active design's row of the layout table. */
export function useDesignLayout(): DesignLayout {
  return layoutFor(useDesign())
}

/** `width` held to `range`. A stored width is clamped on read and never rewritten by it. */
export function clampPanelWidth(width: number, range: PanelWidth): number {
  if (!Number.isFinite(width)) return range.default
  return Math.min(Math.max(width, range.min), range.max)
}
