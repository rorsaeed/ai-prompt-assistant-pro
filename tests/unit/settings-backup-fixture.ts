import { configSchema, defaultConfig, type AppConfig } from '@shared/config'

/**
 * a config that has changed a setting in every exported area, and holds a value in
 * every excluded one: API keys in several providers, the legacy Google key, the Local Enhancer's
 * weights folder, the window's place, the last tab, the default save folder and the version marker.
 * `tests/fixtures/settings-export/settings-v1.json` is what exporting it wrote.
 */

/** Every secret the source config holds, to scan an export's text for. */
export const SOURCE_SECRETS: readonly string[] = [
  'sk-source-openai-0123456789',
  'sk-ant-source-anthropic-0123456789',
  'AIza-source-google-0123456789',
  'AIza-legacy-google-0123456789',
  'or-source-openrouter-0123456789'
]

/** Every excluded value the source config holds that is not a secret. */
export const SOURCE_PRIVATE_VALUES: readonly string[] = [
  'E:\\Models\\local-enhancer',
  'D:\\Exports\\Prompts'
]

export function settingsSourceConfig(): AppConfig {
  const config = defaultConfig()
  config.api_provider = 'OpenAI'
  config.last_system_prompt_name = 'Default Text-to-Video'
  config.theme_mode = 'dark'
  config.theme_name = 'ocean'
  config.design_style = 'workbench'
  config.custom_accent_color = '#3366cc'
  config.ui_zoom = 125
  config.startup_tab = 'last'
  config.window_restore_bounds = true
  config.svg_studio_provider_override = { provider: 'Anthropic', model: 'claude-sonnet-4-5' }
  config.temp_auto_clean_days = 7
  config.auto_system_prompt = false
  config.generation_output_type = 'image'
  config.visible_providers = ['Free', 'Ollama', 'Google', 'OpenAI', 'Anthropic', 'OpenRouter']
  config.history_panel_visible = false
  config.history_panel_width = 340
  config.nav_pane_collapsed = true
  config.expanded_settings_sections = ['configuration', 'appearance']
  config.history_density = 'compact'
  config.history_view_mode = 'recent'
  config.send_with_enter = true

  const providers = config.providers
  providers['Ollama']!.keep_alive = 300
  providers['OpenAI']!.selected_models = ['gpt-4.1']
  providers['Google']!.google_thinking_level = 'high'
  providers['Google']!.google_search_grounding = true
  providers['local_enhancer']!.local_enhancer_temperature = 0.7

  // Everything below must never reach a settings file.
  providers['OpenAI']!.api_key = SOURCE_SECRETS[0]
  providers['Anthropic']!.api_key = SOURCE_SECRETS[1]
  providers['Google']!.api_key = SOURCE_SECRETS[2]
  config.google_api_key = SOURCE_SECRETS[3]
  providers['OpenRouter']!.api_key = SOURCE_SECRETS[4]
  providers['local_enhancer']!.local_enhancer_storage_mode = 'custom'
  providers['local_enhancer']!.local_enhancer_custom_path = 'E:\\Models\\local-enhancer'
  providers['local_enhancer']!.llama_cpp_build = 'b6000-cuda'
  config.window_bounds = { x: 120, y: 80, width: 1600, height: 1000, maximized: false }
  config.last_tab_route = '/chat'
  config.default_save_folder = 'D:\\Exports\\Prompts'
  config.local_enhancer_last_setup_app_version = '1.6.0'
  return configSchema.parse(config)
}

/** The date the fixture was exported on. */
export const FIXTURE_EXPORTED_AT = new Date('2026-12-01T09:30:00.000Z')
