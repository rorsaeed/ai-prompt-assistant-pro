/** The nine tabs: indices, labels and routes. */
export const AppTabs = {
  home: 0,
  chat: 1,
  studio: 2,
  songStoryboard: 3,
  storyboard: 4,
  svgStudio: 5,
  promptFill: 6,
  prompts: 7,
  bulkAnalysis: 8,
  count: 9
} as const

/**
 * Display names, indexed by the constants above. The nav pane and the keyboard
 * cheatsheet both render these, so they live here rather than as inline strings
 * in whichever component happened to need them first.
 */
export const APP_TAB_LABELS: readonly string[] = [
  'Home',
  'Chat',
  'Studio',
  'Song Storyboard',
  'Video Storyboard',
  'SVG Studio',
  'PromptFill',
  'Prompts',
  'Bulk Analysis'
]

/** Route path per tab index. Chat lives at /chat, Home at /. */
export const APP_TAB_ROUTES: readonly string[] = [
  '/',
  '/chat',
  '/studio',
  '/song-storyboard',
  '/storyboard',
  '/svg-studio',
  '/prompt-fill',
  '/prompts',
  '/bulk-analysis'
]

/**
 * How many tabs a Ctrl+digit chord can reach (`tabShortcutCount`,
 * app_shortcuts.dart). No tab has Ctrl+0 (it resets the interface size), so
 * nine is the ceiling however many
 * tabs the table grows to. With nine tabs every one of them has a chord, but
 * the cheatsheet still reads this rather than `AppTabs.count` so a tenth tab
 * could never make it advertise a chord that does not exist.
 */
export const TAB_SHORTCUT_COUNT = 9

export function tabIndexForPath(pathname: string): number {
  const exact = APP_TAB_ROUTES.indexOf(pathname)
  if (exact >= 0) return exact
  return AppTabs.home
}
