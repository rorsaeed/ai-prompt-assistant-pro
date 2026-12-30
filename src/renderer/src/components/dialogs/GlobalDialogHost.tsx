import { useGlobalDialogStore } from '../../stores/global-dialogs'
import { LocalEnhancerModelsHost } from '../local-enhancer/LocalEnhancerModelsHost'
import { AboutDialog } from './AboutDialog'
import { RecommendedModelsDialog } from './RecommendedModelsDialog'

/** The dialogs the shell owns, opened through `useGlobalDialogStore`. */
export function GlobalDialogHost(): React.JSX.Element {
  const aboutOpen = useGlobalDialogStore((s) => s.aboutOpen)
  const closeAbout = useGlobalDialogStore((s) => s.closeAbout)
  const recommendedModelsOpen = useGlobalDialogStore((s) => s.recommendedModelsOpen)
  const closeRecommendedModels = useGlobalDialogStore((s) => s.closeRecommendedModels)

  return (
    <>
      <AboutDialog open={aboutOpen} onClose={closeAbout} />
      <RecommendedModelsDialog open={recommendedModelsOpen} onClose={closeRecommendedModels} />
      <LocalEnhancerModelsHost />
    </>
  )
}
