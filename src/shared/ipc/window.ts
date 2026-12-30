/**
 * Window chrome — the frameless title bar's minimize / maximize / close, plus
 * the `window:maximizeChanged` push the main process sends when the window's
 * maximized state changes underneath the renderer.
 */
export const WINDOW_CHANNELS = {
  windowMinimize: 'window:minimize',
  windowToggleMaximize: 'window:toggleMaximize',
  windowClose: 'window:close',
  windowIsMaximized: 'window:isMaximized',
  windowMaximizeChanged: 'window:maximizeChanged',
} as const
