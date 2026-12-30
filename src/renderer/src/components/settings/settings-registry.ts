import type { ComponentType } from 'react'

import { BUILT_IN_PROVIDERS, LOCAL_ENHANCER_LABEL, providerLabel } from '@shared/config'

import { SETTINGS_SECTION_IDS, type SettingsSectionId } from '@shared/settings-sections'
import { foldedTerms, matchesAllTerms } from '../../text-fold'

import type { IconComponent } from '../icon-glyphs/design-icon'
import {
  ChatIcon,
  CloudIcon,
  FolderIcon,
  KeyboardIcon,
  NotificationsIcon,
  PaletteIcon,
  PhotoLibraryIcon,
  SettingsIcon,
  TuneIcon
} from '../icons'
import {
  AdvancedRestoreSetting,
  ChatTimeoutSetting,
  SvgTimeoutSetting
} from './rows/advanced-settings'

import {
  ColourThemeSetting,
  DesignSetting,
  HistoryDensitySetting,
  HistoryViewSetting,
  InterfaceSizeSetting,
  ThemeModeSetting
} from './rows/appearance-settings'
import {
  AutoSystemPromptSetting,
  ChatModelsSetting,
  ChatProviderSetting,
  DefaultSystemPromptSetting,
  OutputTypeSetting,
  SystemPromptToolsSetting
} from './rows/chat-settings'
import {
  StartWithWindowsSetting,
  StartupTabSetting,
  WindowRestoreSetting
} from './rows/general-settings'
import {
  BulkProviderSetting,
  BulkRestoreSetting,
  SvgProviderSetting,
  SvgRestoreSetting
} from './rows/studios-settings'
import { KeyboardShortcutsSetting, SendWithEnterSetting } from './rows/input-settings'
import { ProvidersSetting } from './rows/providers-settings'
import { LocalEnhancerModelsSetting } from './rows/local-enhancer-models-settings'
import {
  NotifySoundSetting,
  NotifyWhenDoneSetting,
  TestNotificationSetting
} from './rows/notifications-settings'

import { ExportSettingsSetting, ImportSettingsSetting, ResetSettingsSetting } from './rows/backup-settings'
import {
  DataFolderSetting,
  DefaultSaveFolderSetting,
  DeleteAllDataSetting,
  DeleteTempFilesSetting,
  LocalEnhancerStorageSetting,
  StorageUsageSetting,
  TempAutoCleanSetting
} from './rows/storage-settings'

/**
 * The Settings page's one registry: every section and every setting row.
 *
 * The section list, the search and the command palette's "Settings: <Section>" entries all
 * read it, so a setting added later is one row here. A section with no rows is hidden from
 * all three and its route redirects to the first visible section: there are no placeholder
 * sections. The functions below are pure, and take the rows as an argument (defaulting to
 * the registry's) so a test can hold them to a table of its own.
 */

/** The page's route. Each section is `/settings/<id>`, so any control can deep-link to it. */
export const SETTINGS_ROUTE = '/settings'

/**
 * Every section, in the order the page lists them. The ids are fixed: deep links use them. They
 * are shared (`@shared/settings-sections`) because MAIN groups a settings import's preview by
 * them.
 */
export { SETTINGS_SECTION_IDS, type SettingsSectionId }

export interface SettingsSectionDef {
  readonly id: SettingsSectionId
  readonly label: string
  /** One line under the section's title. */
  readonly description: string
  /**
   * The section's name in Arabic: words every row of it is found by, as its
   * English label finds them.
   */
  readonly keywords: readonly string[]
  readonly icon: IconComponent
}

/** What a setting row's component is given: its own registry entry. */
export interface SettingRowProps {
  readonly setting: SettingDef
}

export interface SettingDef {
  /** Unique across the registry; the row's test id is `settings-page-row-<id>`. */
  readonly id: string
  readonly section: SettingsSectionId
  /** The heading the row sits under inside its section. */
  readonly group: string
  readonly label: string
  /** The one-line hint under the label (a row may show a live one instead). */
  readonly hint: string
  /** Extra words the search matches, English and Arabic, as a user would type them. */
  readonly keywords: readonly string[]
  /** Draws the row: the shared frame (`SettingRow`) around the control. */
  readonly component: ComponentType<SettingRowProps>
}

/** The words every Backup row is found by. */
const BACKUP_KEYWORDS: readonly string[] = [
  'backup',
  'export',
  'import',
  'reset',
  'restore',
  'settings',
  'نسخ احتياطي',
  'استيراد',
  'تصدير',
  'استعادة',
  'إعدادات'
]

/** The words every Notifications row is found by. */
const NOTIFICATION_KEYWORDS: readonly string[] = [
  'notification',
  'notifications',
  'notify',
  'sound',
  'toast',
  'done',
  'finished',
  'background',
  'إشعار',
  'إشعارات',
  'صوت'
]

/** The words every Advanced row is found by. */
const ADVANCED_KEYWORDS: readonly string[] = [
  'advanced',
  'timeout',
  'time out',
  'time limit',
  'slow',
  'wait',
  'seconds',
  'مهلة',
  'متقدم',
  'متقدمة'
]

export const SETTINGS_SECTIONS: readonly SettingsSectionDef[] = [
  {
    id: 'general',
    label: 'General & startup',
    description: 'How the app starts and how its window opens',
    keywords: ['عام', 'عامة', 'بدء التشغيل'],
    icon: SettingsIcon
  },
  {
    id: 'appearance',
    label: 'Appearance',
    description: 'Design, theme, colours and interface size',
    keywords: ['مظهر', 'ثيم', 'سمة', 'تصميم', 'ألوان'],
    icon: PaletteIcon
  },
  {
    id: 'input',
    label: 'Input & keyboard',
    description: 'How the composers take the Enter key, and every shortcut',
    keywords: ['إدخال', 'لوحة المفاتيح', 'اختصارات'],
    icon: KeyboardIcon
  },
  {
    id: 'providers',
    label: 'Providers & models',
    description: 'API keys, providers and their models',
    keywords: ['مزود', 'مزودات', 'نماذج', 'مفاتيح'],
    icon: CloudIcon
  },
  {
    id: 'studios',
    label: 'Studios',
    description: 'The provider and model SVG Studio and Bulk Analysis use',
    keywords: ['استوديو', 'استوديوهات'],
    icon: PhotoLibraryIcon
  },
  {
    id: 'chat',
    label: 'Chat & system prompts',
    description: 'The prompt writer and the system prompts it writes with',
    keywords: ['محادثة', 'دردشة', 'موجه النظام'],
    icon: ChatIcon
  },
  {
    id: 'storage',
    label: 'Storage & data',
    description: 'Where files are kept, how much room they take, and cleaning up',
    keywords: ['تخزين', 'بيانات', 'ملفات'],
    icon: FolderIcon
  },
  {
    id: 'notifications',
    label: 'Notifications',
    description: 'Being told when a long job finishes',
    keywords: ['إشعارات', 'تنبيهات'],
    icon: NotificationsIcon
  },
  {
    id: 'advanced',
    label: 'Advanced',
    description: 'Change these only if requests time out',
    keywords: ['متقدم', 'متقدمة', 'مهلة'],
    icon: TuneIcon
  },
]

/** Every setting row, in the order each section shows them. */
export const SETTINGS: readonly SettingDef[] = [
  // ── General & startup ──
  {
    id: 'startup-tab',
    section: 'general',
    group: 'Startup',
    label: 'First tab',
    hint: 'The tab the app opens on: Home, or the one you used last',
    keywords: ['startup', 'start', 'launch', 'open', 'first tab', 'home', 'last tab', 'restore', 'بدء', 'تشغيل', 'تبويب'],
    component: StartupTabSetting
  },
  {
    id: 'start-with-windows',
    section: 'general',
    group: 'Startup',
    label: 'Start with Windows',
    hint: 'Opens the app when you sign in to Windows',
    keywords: ['startup', 'start', 'launch', 'login', 'log in', 'sign in', 'boot', 'windows', 'autostart', 'بدء', 'تشغيل', 'ويندوز'],
    component: StartWithWindowsSetting
  },
  {
    id: 'window-restore-bounds',
    section: 'general',
    group: 'Window',
    label: 'Remember window size and place',
    hint: 'Off opens the window maximized at every launch',
    keywords: ['window', 'size', 'position', 'place', 'bounds', 'maximize', 'maximized', 'restore', 'remember', 'نافذة', 'حجم', 'مكان'],
    component: WindowRestoreSetting
  },

  // ── Appearance ──
  {
    id: 'design',
    section: 'appearance',
    group: 'Design',
    label: 'Design',
    hint: 'The window arrangement, type and shape: Signal, Workbench or Stitch',
    keywords: ['design', 'style', 'look', 'layout', 'signal', 'workbench', 'stitch', 'skin', 'تصميم', 'شكل', 'مظهر'],
    component: DesignSetting
  },
  {
    id: 'theme-mode',
    section: 'appearance',
    group: 'Colours',
    label: 'Theme mode',
    hint: 'Light, dark, or follow Windows',
    keywords: ['theme', 'mode', 'dark', 'light', 'system', 'night', 'ثيم', 'سمة', 'داكن', 'فاتح', 'ليلي'],
    component: ThemeModeSetting
  },
  {
    id: 'colour-theme',
    section: 'appearance',
    group: 'Colours',
    label: 'Colour theme',
    hint: 'The colours every design wears, or a custom accent of your own',
    keywords: ['theme', 'colour', 'color', 'palette', 'accent', 'custom', 'ثيم', 'سمة', 'ألوان', 'لون'],
    component: ColourThemeSetting
  },
  {
    id: 'interface-size',
    section: 'appearance',
    group: 'Size',
    label: 'Interface size',
    hint: 'Text, icons and spacing grow together',
    keywords: ['zoom', 'size', 'scale', 'bigger', 'smaller', 'text size', 'font', 'تكبير', 'حجم', 'خط'],
    component: InterfaceSizeSetting
  },
  {
    id: 'history-view',
    section: 'appearance',
    group: 'History panel',
    label: 'History view',
    hint: 'Conversations in their folders, or newest first',
    keywords: ['history', 'view', 'folders', 'recent', 'conversations', 'list', 'السجل', 'مجلدات', 'الأحدث'],
    component: HistoryViewSetting
  },
  {
    id: 'history-density',
    section: 'appearance',
    group: 'History panel',
    label: 'History density',
    hint: 'Compact rows drop the second line',
    keywords: ['history', 'density', 'compact', 'comfortable', 'rows', 'spacing', 'السجل', 'كثافة', 'مضغوط'],
    component: HistoryDensitySetting
  },

  // ── Input & keyboard ──
  {
    id: 'send-with-enter',
    section: 'input',
    group: 'Composer',
    label: 'Send with Enter',
    hint: 'Off: Enter adds a new line and Ctrl+Enter sends',
    keywords: ['enter', 'send', 'message', 'new line', 'newline', 'ctrl+enter', 'composer', 'إرسال', 'سطر جديد'],
    component: SendWithEnterSetting
  },
  {
    id: 'keyboard-shortcuts',
    section: 'input',
    group: 'Shortcuts',
    label: 'Keyboard shortcuts',
    hint: 'Every key the app answers to',
    keywords: ['shortcuts', 'keys', 'hotkeys', 'chords', 'cheatsheet', 'keyboard', 'اختصارات', 'لوحة المفاتيح'],
    component: KeyboardShortcutsSetting
  },

  // ── Providers & models ──
  {
    id: 'api-providers',
    section: 'providers',
    group: 'Providers',
    label: 'Providers',
    hint: 'Switch a provider on to list it in the provider menu, and open one to set its URL and API key.',
    keywords: [
      ...BUILT_IN_PROVIDERS.map((provider) => providerLabel(provider)),
      'API key',
      'key',
      'base URL',
      'URL',
      'custom provider',
      'Local Enhancer',
      'built-in AI',
      'llama.cpp',
      // Built-in AI · Text's backend, chosen in its settings dialog on this row's card.
      'backend',
      'CUDA',
      'Vulkan',
      'CPU',
      'GPU',
      'graphics card',
      'كرت الشاشة',
      'بطاقة الرسومات',
      'المعالج',
      'مدمج',
      'الذكاء المدمج',
      'Unsloth Studio',
      'أنسلوث',
      'مفتاح',
      'مزود',
      'مزودين'
    ],
    component: ProvidersSetting
  },
  {
    // Built-in AI · Text's model list: download, delete and choose its models, and check for new ones.
    id: 'local-enhancer-models',
    section: 'providers',
    group: 'Providers',
    label: `${LOCAL_ENHANCER_LABEL} models`,
    hint: 'Download, delete and choose the models it runs on this computer, search Hugging Face for others, and use GGUF files of your own',
    keywords: [
      'models',
      // The user's own GGUF files, their folders and LM Studio's.
      'your files',
      'own files',
      'my models',
      'GGUF file',
      'add folder',
      'folder',
      'LM Studio',
      'lmstudio',
      'ملفاتي',
      'ملفاتك',
      'ملف GGUF',
      'مجلد',
      'إضافة مجلد',
      'نماذجي',
      'إل إم ستوديو',
      'model list',
      'download',
      'delete',
      'GGUF',
      'llama.cpp',
      'Local Enhancer',
      'built-in AI',
      'text model',
      'new models',
      'check for new models',
      'Gemma',
      'Qwen',
      'Ministral',
      'gpt-oss',
      'نماذج',
      'النماذج',
      'تنزيل',
      'تحميل',
      'حذف',
      'الذكاء المدمج',
      'مدمج',
      'نموذج نصي',
      'نماذج جديدة',
      // The search of Hugging Face, and what its results are told apart by.
      'Hugging Face',
      'huggingface',
      'search models',
      'find a model',
      'quantization',
      'quantisation',
      'Q4_K_M',
      'graphics card memory',
      'VRAM',
      'هاجينغ فيس',
      'هجنج فيس',
      'بحث عن نموذج',
      'تكميم',
      'ذاكرة البطاقة'
    ],
    component: LocalEnhancerModelsSetting
  },

  // ── Studios ──
  {
    id: 'svg-studio-provider',
    section: 'studios',
    group: 'SVG Studio',
    label: 'Provider',
    hint: 'SVG Studio uses its own provider and model instead of the chat provider',
    keywords: ['svg', 'svg studio', 'vector', 'provider', 'model', 'follow chat', 'override', 'متجه', 'مزود', 'studio', 'studios', 'default', 'defaults', 'استوديو', 'افتراضي'],
    component: SvgProviderSetting
  },
  {
    id: 'svg-studio-restore',
    section: 'studios',
    group: 'SVG Studio',
    label: 'Restore app defaults',
    hint: 'SVG Studio follows the chat provider again',
    keywords: ['svg', 'svg studio', 'restore', 'reset', 'استعادة', 'studio', 'studios', 'default', 'defaults', 'استوديو', 'افتراضي'],
    component: SvgRestoreSetting
  },
  {
    id: 'bulk-analysis-provider',
    section: 'studios',
    group: 'Bulk Analysis',
    label: 'Provider',
    hint: 'Bulk Analysis uses its own provider and model instead of the chat provider',
    keywords: ['bulk', 'bulk analysis', 'analysis', 'analyze', 'provider', 'model', 'follow chat', 'override', 'تحليل', 'مزود', 'studio', 'studios', 'default', 'defaults', 'استوديو', 'افتراضي'],
    component: BulkProviderSetting
  },
  {
    id: 'bulk-analysis-restore',
    section: 'studios',
    group: 'Bulk Analysis',
    label: 'Restore app defaults',
    hint: 'Bulk Analysis follows the chat provider again',
    keywords: ['bulk', 'bulk analysis', 'restore', 'reset', 'تحليل', 'استعادة', 'studio', 'studios', 'default', 'defaults', 'استوديو', 'افتراضي'],
    component: BulkRestoreSetting
  },

  // ── Chat & system prompts ──
  {
    id: 'chat-provider',
    section: 'chat',
    group: 'Model',
    label: 'Provider',
    hint: "The prompt writer's provider; the Workspace panel and the composer show it too",
    keywords: ['provider', 'api', 'chat', 'model', 'llm', 'مزود', 'محادثة'],
    component: ChatProviderSetting
  },
  {
    id: 'chat-models',
    section: 'chat',
    group: 'Model',
    label: 'Models',
    hint: 'Every ticked model answers, side by side',
    keywords: ['model', 'models', 'chat', 'llm', 'multi', 'نموذج', 'نماذج'],
    component: ChatModelsSetting
  },
  {
    id: 'auto-system-prompt',
    section: 'chat',
    group: 'System prompt',
    label: 'Auto System Prompt',
    hint: 'Picks prompt by output type',
    keywords: ['system prompt', 'auto', 'automatic', 'prompt', 'موجه النظام', 'تلقائي'],
    component: AutoSystemPromptSetting
  },
  {
    id: 'output-type',
    section: 'chat',
    group: 'System prompt',
    label: 'Output type',
    hint: 'Image or video: which system prompt Auto System Prompt picks',
    keywords: ['output', 'type', 'image', 'video', 'generation', 'صورة', 'فيديو', 'نوع'],
    component: OutputTypeSetting
  },
  {
    id: 'default-system-prompt',
    section: 'chat',
    group: 'System prompt',
    label: 'System prompt',
    hint: 'The system prompt the prompt writer uses',
    keywords: ['system prompt', 'prompt', 'default', 'instructions', 'موجه النظام', 'موجه'],
    component: DefaultSystemPromptSetting
  },
  {
    id: 'system-prompt-tools',
    section: 'chat',
    group: 'System prompt',
    label: 'System prompts and Prompt Builder',
    hint: 'Browse every system prompt, or build one of your own',
    keywords: ['system prompt', 'browse', 'builder', 'prompt builder', 'library', 'منشئ', 'تصفح'],
    component: SystemPromptToolsSetting
  },

  // ── Storage & data ──
  {
    id: 'data-folder',
    section: 'storage',
    group: 'Location',
    label: 'Data folder',
    hint: 'Where conversations, settings and generated files are kept',
    keywords: ['storage', 'data', 'folder', 'location', 'path', 'documents', 'open', 'explorer', 'disk', 'تخزين', 'مجلد', 'البيانات', 'مسار'],
    component: DataFolderSetting
  },
  {
    id: 'local-enhancer-storage',
    section: 'storage',
    group: 'Location',
    label: 'Built-in AI models',
    hint: `Where ${LOCAL_ENHANCER_LABEL} keeps its downloaded models and its runtime`,
    keywords: [
      'local enhancer',
      'built-in AI',
      'built-in',
      'llama.cpp',
      'مدمج',
      'الذكاء المدمج',
      'enhancer',
      'models',
      'model',
      'gguf',
      'llama',
      'llama.cpp',
      'weights',
      'download',
      'storage',
      'location',
      'path',
      'folder',
      'custom path',
      'appdata',
      'disk',
      'المحسن المحلي',
      'المحسن',
      'نماذج',
      'النماذج',
      'تنزيل',
      'تخزين',
      'مسار',
      'مجلد',
      'مكان'
    ],
    component: LocalEnhancerStorageSetting
  },
  {
    id: 'storage-usage',
    section: 'storage',
    group: 'Usage',
    label: 'Space used',
    hint: 'How much room each folder takes, and how many files it holds',
    keywords: ['storage', 'disk', 'size', 'space', 'usage', 'folder', 'files', 'bytes', 'تخزين', 'حجم', 'مساحة', 'مجلد'],
    component: StorageUsageSetting
  },
  {
    id: 'default-save-folder',
    section: 'storage',
    group: 'Saving',
    label: 'Default save folder',
    hint: 'Not set: each save dialog opens where Windows chooses',
    keywords: ['save', 'folder', 'default', 'download', 'export', 'location', 'حفظ', 'مجلد', 'افتراضي'],
    component: DefaultSaveFolderSetting
  },
  // ── Backup: the settings file, and the reset ──
  {
    id: 'export-settings',
    section: 'storage',
    group: 'Backup',
    label: 'Export settings',
    hint: 'Saves your settings to a file, without API keys or this computer’s folders',
    keywords: [...BACKUP_KEYWORDS, 'save', 'file', 'json', 'حفظ', 'ملف'],
    component: ExportSettingsSetting
  },
  {
    id: 'import-settings',
    section: 'storage',
    group: 'Backup',
    label: 'Import settings',
    hint: 'Applies a settings file; you see what will change before anything does',
    keywords: [...BACKUP_KEYWORDS, 'load', 'file', 'json', 'transfer', 'ملف', 'نقل'],
    component: ImportSettingsSetting
  },
  {
    id: 'reset-settings',
    section: 'storage',
    group: 'Backup',
    label: 'Reset settings to defaults',
    hint: 'API keys, providers, models and remembered preferences are kept',
    keywords: [...BACKUP_KEYWORDS, 'defaults', 'default', 'factory', 'افتراضي', 'إعادة تعيين'],
    component: ResetSettingsSetting
  },
  {
    id: 'temp-auto-clean',
    section: 'storage',
    group: 'Clean up',
    label: 'Delete temporary files automatically',
    hint: 'At launch and once a day; conversations that showed those files lose their previews',
    keywords: ['temp', 'temporary', 'clean', 'automatic', 'auto', 'delete', 'old', 'storage', 'disk', 'مؤقتة', 'تنظيف', 'تلقائي', 'تخزين'],
    component: TempAutoCleanSetting
  },
  {
    id: 'delete-temp-files',
    section: 'storage',
    group: 'Clean up',
    label: 'Temporary files',
    hint: 'Uploaded images and videos kept in the temporary folders',
    keywords: ['temp', 'temporary', 'files', 'clean', 'delete', 'cache', 'uploads', 'مؤقتة', 'حذف', 'تنظيف'],
    component: DeleteTempFilesSetting
  },
  {
    id: 'delete-all-data',
    section: 'storage',
    group: 'Clean up',
    label: 'All data',
    hint: 'Every conversation, folder and temporary file',
    keywords: ['delete', 'all', 'data', 'conversations', 'reset', 'erase', 'wipe', 'حذف', 'البيانات', 'الكل'],
    component: DeleteAllDataSetting
  },

  // ── Notifications ──
  {
    id: 'notify-when-done',
    section: 'notifications',
    group: 'When work finishes',
    label: 'Notify me when long work finishes',
    hint: 'Only while the app is in the background: long chat turns and analyses',
    keywords: NOTIFICATION_KEYWORDS,
    component: NotifyWhenDoneSetting
  },
  {
    id: 'notify-sound',
    section: 'notifications',
    group: 'When work finishes',
    label: 'Play a sound',
    hint: "Windows' notification sound plays with each notification",
    keywords: [...NOTIFICATION_KEYWORDS, 'audio', 'chime', 'silent', 'mute', 'صامت'],
    component: NotifySoundSetting
  },
  {
    id: 'test-notification',
    section: 'notifications',
    group: 'When work finishes',
    label: 'Send a test notification',
    hint: 'Shows one now, so you can see how it looks',
    keywords: [...NOTIFICATION_KEYWORDS, 'test', 'try', 'preview', 'تجربة'],
    component: TestNotificationSetting
  },

  // ── Advanced ──
  {
    id: 'timeout-chat',
    section: 'advanced',
    group: 'Request timeouts',
    label: 'Chat',
    hint: 'How long a chat model may take to start answering, and pause mid-answer · 30–1800 s',
    keywords: [...ADVANCED_KEYWORDS, 'chat', 'stream', 'local model', 'llm', 'محادثة'],
    component: ChatTimeoutSetting
  },
  {
    id: 'timeout-svg',
    section: 'advanced',
    group: 'Request timeouts',
    label: 'SVG Studio',
    hint: "How long SVG Studio's model may take to answer · 30–1800 s",
    keywords: [...ADVANCED_KEYWORDS, 'svg', 'vector'],
    component: SvgTimeoutSetting
  },
  {
    id: 'advanced-restore',
    section: 'advanced',
    group: 'Defaults',
    label: 'Restore defaults',
    hint: 'Every timeout back to its default',
    keywords: [...ADVANCED_KEYWORDS, 'restore', 'default', 'reset', 'استعادة', 'افتراضي'],
    component: AdvancedRestoreSetting
  },
]

/** The section with this id. Every id in `SETTINGS_SECTION_IDS` has one. */
export function settingsSection(id: SettingsSectionId): SettingsSectionDef {
  const found = SETTINGS_SECTIONS.find((section) => section.id === id)
  if (found === undefined) throw new Error(`no settings section ${id}`)
  return found
}

/** The rows of one section, in registry order. */
export function settingsInSection(
  id: SettingsSectionId,
  rows: readonly SettingDef[] = SETTINGS
): SettingDef[] {
  return rows.filter((row) => row.section === id)
}

/** The sections that have at least one row, in page order. The rest are hidden everywhere. */
export function visibleSettingsSections(rows: readonly SettingDef[] = SETTINGS): SettingsSectionDef[] {
  return SETTINGS_SECTIONS.filter((section) => rows.some((row) => row.section === section.id))
}

/**
 * The section a route asks for, when it is a visible one; otherwise (no section, an unknown
 * id, or a section with no rows yet) the first visible section.
 */
export function resolveSettingsSection(
  requested: string | undefined,
  rows: readonly SettingDef[] = SETTINGS
): SettingsSectionId {
  const visible = visibleSettingsSections(rows)
  const match = visible.find((section) => section.id === requested)
  return (match ?? visible[0])?.id ?? SETTINGS_SECTION_IDS[0]
}

/** The page's route, or one section's. */
export function settingsRoute(section?: SettingsSectionId): string {
  return section === undefined ? SETTINGS_ROUTE : `${SETTINGS_ROUTE}/${section}`
}

/** Whether a router pathname is the Settings page (any section of it). */
export function isSettingsPath(pathname: string): boolean {
  return pathname === SETTINGS_ROUTE || pathname.startsWith(`${SETTINGS_ROUTE}/`)
}

/**
 * The rows a query finds: every word of the query must appear in the row's label, hint,
 * group, section name, the section's Arabic name or the row's keywords. Case is ignored, and an
 * Arabic word may carry the article; an empty query finds nothing (the page then shows the
 * selected section).
 */
export function searchSettings(query: string, rows: readonly SettingDef[] = SETTINGS): SettingDef[] {
  const terms = foldedTerms(query)
  if (terms.length === 0) return []
  return rows.filter((row) => {
    const section = settingsSection(row.section)
    return matchesAllTerms(terms, [row.label, row.hint, row.group, section.label, ...section.keywords, ...row.keywords])
  })
}

export interface SettingsSectionGroup {
  readonly section: SettingsSectionDef
  readonly rows: readonly SettingDef[]
}

/** Rows grouped under their sections, the sections in page order. Empty sections are left out. */
export function groupSettingsBySection(rows: readonly SettingDef[]): SettingsSectionGroup[] {
  return SETTINGS_SECTIONS.map((section) => ({
    section,
    rows: rows.filter((row) => row.section === section.id)
  })).filter((group) => group.rows.length > 0)
}

export interface SettingsRowGroup {
  readonly title: string
  readonly rows: readonly SettingDef[]
}

/** One section's rows under their group headings, each group where its first row is. */
export function groupSettingsByHeading(rows: readonly SettingDef[]): SettingsRowGroup[] {
  const groups: { title: string; rows: SettingDef[] }[] = []
  for (const row of rows) {
    const existing = groups.find((group) => group.title === row.group)
    if (existing === undefined) groups.push({ title: row.group, rows: [row] })
    else existing.rows.push(row)
  }
  return groups
}
