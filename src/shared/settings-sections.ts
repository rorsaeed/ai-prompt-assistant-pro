/**
 * The Settings page's section ids, in the order the page lists them. The ids are
 * fixed: deep links (`/settings/<id>`) use them. They live here, not only in the renderer's
 * registry, because MAIN groups a settings import's preview by them.
 */
export const SETTINGS_SECTION_IDS = [
  'general',
  'appearance',
  'input',
  'providers',
  'studios',
  'chat',
  'storage',
  'notifications',
  'advanced'
] as const

export type SettingsSectionId = (typeof SETTINGS_SECTION_IDS)[number]
