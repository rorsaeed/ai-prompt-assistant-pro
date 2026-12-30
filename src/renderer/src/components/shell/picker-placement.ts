/**
 * Where a shared appearance control is shown. The title-bar menu, the Workspace panel and the
 * Settings page can be on screen together, so each names its parts apart: `theme-option-…` in
 * the menu, `settings-theme-option-…` in the panel and `settings-page-theme-option-…` on the
 * page. Only the test ids differ; each is written out where it is produced, so
 * the test-id guard (`tests/design/testids.ts`) can read it.
 */
export type PickerPlacement = 'menu' | 'settings' | 'page'
