import { useEffect, useState } from 'react'
import { HashRouter, Route, Routes } from 'react-router-dom'
import { MotionConfig } from 'motion/react'
import { APP_TAB_ROUTES, AppTabs } from '@shared/app-tabs'
import { startupRoute } from '@shared/startup-route'
import { AppShell } from './components/shell/AppShell'
import { BulkAnalysisScreen } from './components/bulk-analysis/BulkAnalysisScreen'
import { ChatPage } from './components/chat/ChatPage'
import { HomeDashboard } from './components/home/HomeDashboard'
import { SvgStudio } from './components/svg/SvgStudio'
import { PromptsLibraryPage } from './components/prompts/PromptsLibraryPage'
import { ReleaseOnlyScreen } from './components/release-only/ReleaseOnlyScreen'
import { SettingsPage } from './components/settings/SettingsPage'
import { UiZoomAnnouncer } from './components/shell/InterfaceSize'
import { SnackbarHost } from './components/ui/Snackbar'
import { useConfigStore } from './stores/config'
import { useLocalEnhancerStore } from './stores/local-enhancer'
import { usePromptStore } from './stores/prompts'
import { ThemeProvider } from './theme/ThemeProvider'

/**
 * The tab the app opens on, put in place before the router mounts so the first frame is already that tab and Home never
 * flashes. Only a launch whose address names no route yet is moved: a reload keeps the page it was on.
 */
function openStartupRoute(): void {
  const config = useConfigStore.getState().config
  if (config === null) return
  const current = window.location.hash.replace(/^#/u, '')
  if (current !== '' && current !== '/') return
  const route = startupRoute(config.startup_tab, config.last_tab_route)
  if (route === (APP_TAB_ROUTES[AppTabs.home] ?? '/')) return
  window.history.replaceState(window.history.state, '', `#${route}`)
}

export function App(): React.JSX.Element {
  const loadConfig = useConfigStore((s) => s.load)
  const replaceConfig = useConfigStore((s) => s.replace)
  const initializePrompts = usePromptStore((s) => s.initialize)
  const [ready, setReady] = useState(false)

  useEffect(() => {
    // MAIN broadcasts on every mutation, which keeps a second window (or a
    // main-side migration) from leaving this store stale.
    const unsubscribe = window.api.config.onChanged(replaceConfig)
    // `localEnhancer:changed` is the runtime's `ChangeNotifier`. Subscribed for
    // the whole session rather than per dialog, so a download started from Chat
    // is still reported after the dialog that started it has closed.
    const unsubscribeRuntime = useLocalEnhancerStore.getState().subscribe()
    void (async () => {
      await loadConfig()
      openStartupRoute()
      await initializePrompts()
      await useLocalEnhancerStore.getState().refresh()
      setReady(true)
    })()
    return () => {
      unsubscribe()
      unsubscribeRuntime()
    }
  }, [initializePrompts, loadConfig, replaceConfig])

  // The motion library honours the operating system's reduced-motion setting, as theme/motion.css does for CSS.
  return (
    <MotionConfig reducedMotion="user">
      <ThemeProvider>
        {ready ? (
          <HashRouter>
            <Routes>
              <Route element={<AppShell />}>
                <Route path={APP_TAB_ROUTES[AppTabs.home]} element={<HomeDashboard />} />
                <Route path={APP_TAB_ROUTES[AppTabs.chat]} element={<ChatPage />} />
                <Route path={APP_TAB_ROUTES[AppTabs.studio]} element={<ReleaseOnlyScreen tab={AppTabs.studio} />} />
                <Route
                  path={APP_TAB_ROUTES[AppTabs.songStoryboard]}
                  element={<ReleaseOnlyScreen tab={AppTabs.songStoryboard} />}
                />
                <Route
                  path={APP_TAB_ROUTES[AppTabs.storyboard]}
                  element={<ReleaseOnlyScreen tab={AppTabs.storyboard} />}
                />
                <Route
                  path={APP_TAB_ROUTES[AppTabs.svgStudio]}
                  element={<SvgStudio />}
                />
                <Route
                  path={APP_TAB_ROUTES[AppTabs.promptFill]}
                  element={<ReleaseOnlyScreen tab={AppTabs.promptFill} />}
                />
                <Route
                  path={APP_TAB_ROUTES[AppTabs.prompts]}
                  element={<PromptsLibraryPage />}
                />
                <Route
                  path={APP_TAB_ROUTES[AppTabs.bulkAnalysis]}
                  element={<BulkAnalysisScreen />}
                />
                {/* The Settings page: a route, not a tenth tab, with one
                    sub-route per section (`settings-registry.ts`'s SETTINGS_ROUTE). */}
                <Route path={'/settings'} element={<SettingsPage />} />
                <Route path={'/settings/:section'} element={<SettingsPage />} />
              </Route>
            </Routes>
          </HashRouter>
        ) : (
          <div
            className="flex h-full w-full items-center justify-center"
            data-testid="app-loading"
            // No fill of its own: the window behind it is already painted with
            // the stored design's app surface in the stored mode.
            style={{ color: 'var(--fg)' }}
          >
            <span className="text-sm">AI Prompt Writer</span>
          </div>
        )}
        <SnackbarHost />
        <UiZoomAnnouncer />
      </ThemeProvider>
    </MotionConfig>
  )
}
