import { describe, expect, it } from 'vitest'
import {
  groupSettingsByHeading,
  groupSettingsBySection,
  isSettingsPath,
  resolveSettingsSection,
  searchSettings,
  settingsInSection,
  settingsRoute,
  SETTINGS,
  SETTINGS_SECTION_IDS,
  SETTINGS_SECTIONS,
  visibleSettingsSections,
  type SettingDef,
  type SettingsSectionId
} from '@/components/settings/settings-registry'

/**
 * The Settings page's registry: the sections in their fixed order, the rule
 * that a section with no rows is hidden, the search, and the route resolution. Pure
 * functions, held both to the real registry and to a table of the test's own.
 */

const ORDER: readonly SettingsSectionId[] = [
  'general',
  'appearance',
  'input',
  'providers',
  'studios',
  'chat',
  'storage',
  'notifications',
  'advanced'
]

function row(id: string, section: SettingsSectionId, extra: Partial<SettingDef> = {}): SettingDef {
  return {
    id,
    section,
    group: 'Group',
    label: id,
    hint: '',
    keywords: [],
    component: () => null,
    ...extra
  }
}

/** A table of the test's own: two sections with rows, the rest empty. */
const TABLE: readonly SettingDef[] = [
  row('alpha', 'storage', { label: 'Clean temporary files', keywords: ['cache', 'تنظيف'] }),
  row('beta', 'storage', { label: 'Folder sizes', group: 'Usage' }),
  row('gamma', 'advanced', { label: 'Send crash reports', hint: 'Only when you agree' })
]

describe('sections', () => {
  it('declares every section id exactly once, in order', () => {
    expect(SETTINGS_SECTION_IDS).toEqual(ORDER)
    expect(SETTINGS_SECTIONS.map((section) => section.id)).toEqual(ORDER)
    expect(new Set(SETTINGS_SECTIONS.map((section) => section.id)).size).toBe(ORDER.length)
  })

  it('gives every section a label, a description and an icon', () => {
    for (const section of SETTINGS_SECTIONS) {
      expect(section.label.length).toBeGreaterThan(0)
      expect(section.description.length).toBeGreaterThan(0)
      expect(typeof section.icon).toBe('function')
    }
  })

  it('hides a section with no rows', () => {
    expect(visibleSettingsSections(TABLE).map((section) => section.id)).toEqual(['storage', 'advanced'])
    expect(visibleSettingsSections([])).toEqual([])
  })

  it('shows exactly the registry sections that have rows, in page order', () => {
    const withRows = ORDER.filter((id) => SETTINGS.some((setting) => setting.section === id))
    expect(visibleSettingsSections().map((section) => section.id)).toEqual(withRows)
    for (const section of visibleSettingsSections()) {
      expect(settingsInSection(section.id).length).toBeGreaterThan(0)
    }
  })
})

describe('the registry rows', () => {
  it('has unique row ids, each with a label, a hint and a component', () => {
    expect(new Set(SETTINGS.map((setting) => setting.id)).size).toBe(SETTINGS.length)
    for (const setting of SETTINGS) {
      expect(setting.label.length).toBeGreaterThan(0)
      expect(setting.hint.length).toBeGreaterThan(0)
      expect(typeof setting.component).toBe('function')
    }
  })

  it('fills Input & keyboard', () => {
    expect(settingsInSection('input').map((setting) => setting.id)).toEqual(['send-with-enter', 'keyboard-shortcuts'])
  })
})

describe('search', () => {
  it('finds a row by a keyword', () => {
    expect(searchSettings('cache', TABLE).map((setting) => setting.id)).toEqual(['alpha'])
    expect(searchSettings('shortcuts').map((setting) => setting.id)).toEqual(['keyboard-shortcuts'])
  })

  it('ignores case', () => {
    expect(searchSettings('FOLDER SIZES', TABLE).map((setting) => setting.id)).toEqual(['beta'])
    expect(searchSettings('Send With ENTER').map((setting) => setting.id)).toEqual(['send-with-enter'])
  })

  it('matches Arabic as typed, with or without its optional marks', () => {
    expect(searchSettings('تنظيف', TABLE).map((setting) => setting.id)).toEqual(['alpha'])
    expect(searchSettings('تَنْظِيف', TABLE).map((setting) => setting.id)).toEqual(['alpha'])
  })

  // the audit found Arabic typed with the article, or without the hamza most
  // keyboards leave out, finding nothing, and four sections not found by their Arabic names.
  it.each([
    ['الإشعارات', 'notifications'],
    ['اشعارات', 'notifications'],
    ['اعدادات', 'storage'],
    ['المظهر', 'appearance'],
    ['التخزين', 'storage'],
    ['الاستوديو', 'studios'],
    ['المهلة', 'advanced'],
    ['عام', 'general'],
    ['إدخال', 'input'],
    ['ادخال', 'input'],
    ['المحادثة', 'chat'],
    ['المزودات', 'providers']
  ] as const)('the Arabic word %s finds the %s section', (query, section) => {
    expect(searchSettings(query).map((setting) => setting.section)).toContain(section)
  })

  // the Local Enhancer's models folder is found from either language.
  it.each(['local enhancer models', 'gguf folder', 'llama path', 'مسار النماذج', 'مجلد المحسن', 'تخزين النماذج'])(
    'the query %s finds the Local Enhancer models folder',
    (query) => {
      expect(searchSettings(query).map((setting) => setting.id)).toContain('local-enhancer-storage')
    }
  )

  it('reads alef with or without its hamza, and the article, as the same word', () => {
    expect(searchSettings('إشعار').map((setting) => setting.id)).toEqual(searchSettings('اشعار').map((setting) => setting.id))
    expect(searchSettings('النافذة').map((setting) => setting.id)).toContain('window-restore-bounds')
  })

  it('matches the label, the hint, the group and the section name, every word of the query', () => {
    expect(searchSettings('agree', TABLE).map((setting) => setting.id)).toEqual(['gamma'])
    expect(searchSettings('usage', TABLE).map((setting) => setting.id)).toEqual(['beta'])
    expect(searchSettings('storage', TABLE).map((setting) => setting.id)).toEqual(['alpha', 'beta'])
    expect(searchSettings('storage folder', TABLE).map((setting) => setting.id)).toEqual(['beta'])
  })

  it('returns no rows for nonsense or an empty query', () => {
    expect(searchSettings('zqxjvw', TABLE)).toEqual([])
    expect(searchSettings('zqxjvw')).toEqual([])
    expect(searchSettings('   ')).toEqual([])
    expect(searchSettings('')).toEqual([])
  })

  it('groups results by section, in page order', () => {
    const groups = groupSettingsBySection([TABLE[2]!, TABLE[0]!])
    expect(groups.map((group) => group.section.id)).toEqual(['storage', 'advanced'])
    expect(groups[0]!.rows.map((setting) => setting.id)).toEqual(['alpha'])
  })

  it('groups a section by its headings, in first-appearance order', () => {
    expect(groupSettingsByHeading(TABLE.slice(0, 2)).map((group) => group.title)).toEqual(['Group', 'Usage'])
  })

})

describe('routes', () => {
  it('resolves a visible section to itself', () => {
    expect(resolveSettingsSection('advanced', TABLE)).toBe('advanced')
    expect(resolveSettingsSection('chat')).toBe('chat')
  })

  it('resolves an unknown, hidden or missing section to the first visible one', () => {
    expect(resolveSettingsSection('nonsense', TABLE)).toBe('storage')
    expect(resolveSettingsSection('general', TABLE)).toBe('storage')
    expect(resolveSettingsSection(undefined, TABLE)).toBe('storage')
    const first = visibleSettingsSections()[0]!.id
    expect(resolveSettingsSection('nonsense')).toBe(first)
    expect(resolveSettingsSection(undefined)).toBe(first)
  })

  it('builds and recognises the page routes', () => {
    expect(settingsRoute()).toBe('/settings')
    expect(settingsRoute('storage')).toBe('/settings/storage')
    expect(isSettingsPath('/settings')).toBe(true)
    expect(isSettingsPath('/settings/storage')).toBe(true)
    expect(isSettingsPath('/settingsx')).toBe(false)
    expect(isSettingsPath('/')).toBe(false)
    expect(isSettingsPath('/chat')).toBe(false)
  })
})

describe('the settings the page gathers', () => {
  const found = (query: string): string[] => searchSettings(query).map((setting) => setting.id)

  it('gives every section its rows, so none is hidden', () => {
    expect(visibleSettingsSections().map((section) => section.id)).toEqual([
      'general',
      'appearance',
      'input',
      // the providers section has its row.
      'providers',
      // the studios' own providers.
      'studios',
      'chat',
      'storage',
      // being told when long work finishes.
      'notifications',
      // the request timeouts.
      'advanced'
    ])
    expect(visibleSettingsSections().map((section) => section.id)).toEqual([...SETTINGS_SECTION_IDS])
  })

  it('finds the Notifications rows by their words, English and Arabic', () => {
    const rows = ['notify-when-done', 'notify-sound', 'test-notification']
    for (const word of ['notification', 'notify', 'sound', 'toast', 'done', 'finished', 'إشعار', 'صوت']) {
      expect(found(word)).toEqual(expect.arrayContaining(rows))
    }
    expect(found('NOTIFY')).toEqual(expect.arrayContaining(rows))
  })

  it('finds the Studios rows by their words, English and Arabic', () => {
    expect(found('svg')).toEqual(expect.arrayContaining(['svg-studio-provider', 'svg-studio-restore']))
    expect(found('bulk')).toEqual(expect.arrayContaining(['bulk-analysis-provider', 'bulk-analysis-restore']))
    expect(found('استوديو')).toEqual(expect.arrayContaining(['bulk-analysis-provider', 'svg-studio-provider']))
    expect(found('افتراضي')).toContain('svg-studio-restore')
  })

  it('finds the matching rows by their words, English and Arabic', () => {
    expect(found('theme')).toEqual(expect.arrayContaining(['theme-mode', 'colour-theme']))
    expect(found('ثيم')).toEqual(expect.arrayContaining(['theme-mode', 'colour-theme']))
    expect(found('density')).toEqual(['history-density'])
    expect(found('temp')).toEqual(expect.arrayContaining(['delete-temp-files']))
  })

})

describe('the providers section', () => {
  const found = (query: string): string[] => searchSettings(query).map((setting) => setting.id)

  it('is found by every provider and engine name, and by the words a user would type', () => {
    for (const query of [
      'OpenAI',
      'anthropic',
      'Ollama',
      'LM Studio',
      'API key',
      'base URL',
      'Local Enhancer',
      'مفتاح',
      'مزود'
    ]) {
      expect(found(query), query).toContain('api-providers')
    }
  })

  // Built-in AI · Text's model list joined it, as a row of its own after the providers.
  it('holds the providers and, after them, the model list of Built-in AI · Text', () => {
    expect(settingsInSection('providers').map((setting) => setting.id)).toEqual(['api-providers', 'local-enhancer-models'])
  })
})
