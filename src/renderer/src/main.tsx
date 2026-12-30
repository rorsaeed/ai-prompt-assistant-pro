import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import './theme/design-tokens.css'
import './theme/motion.css'
import './components/ui/kit.css'
import './components/shell/shell.css'
import './components/composer/composer.css'
import './components/chat/thread.css'
import './components/history/history.css'
import './components/sidebar/sidebar.css'

import './components/home/home.css'
import './components/studio/studio.css'
import './components/svg/svg.css'
import './components/release-only/release-only.css'
import './components/bulk-analysis/bulk-analysis.css'
import './components/prompts/prompts.css'
import './components/prompts/browser.css'
import './components/prompts/detail.css'

import './components/dialogs/dialogs.css'
import './components/dialogs/local-enhancer.css'

// The Stitch skin after every component sheet it refines.
import './theme/stitch.css'
import './index.css'

/**
 * Chromium's default action for a file dropped on a page is to navigate to it.
 * In a desktop shell that means the app is replaced by the dropped file with no
 * way back — the router, every store and the composer draft are gone. Only the
 * regions that handle drops themselves used to call `preventDefault`, so a drop
 * on the nav rail, the title bar, a placeholder tab or the gap between panels
 * destroyed the session. These swallow the default everywhere; the handlers that
 * want a drop still get their event first and stop propagation implicitly by
 * being deeper in the tree.
 */
window.addEventListener('dragover', (event) => event.preventDefault())
window.addEventListener('drop', (event) => event.preventDefault())

const container = document.getElementById('root')
if (container === null) throw new Error('#root is missing from index.html')

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>
)
