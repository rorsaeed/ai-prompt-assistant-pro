import { isSvgReferencePath, useSvgStore } from '../../stores/svg'
import { showSnackbar } from '../ui/Snackbar'
import type { DroppedFile } from '../chat/drop'

/**
 * `_SvgGenerationScreenState._handleDroppedFiles`,
 * lifted out of the screen so the shell can
 * route to it without the SVG Studio route being mounted — the same shape the
 * Chat, Image and Video handlers take. In the original the shell reaches it
 * through `SvgGenerationScreenController.handleDroppedFiles` (`:23-25`).
 */
export function handleSvgDroppedFiles(files: DroppedFile[]): void {
  // `firstWhere(..., orElse:  => '')` — the **first** image wins and every
  // other dropped file is silently ignored, unlike the image and video tabs
  // which take them all.
  const imagePath = files.map((file) => file.path).find(isSvgReferencePath) ?? ''

  if (imagePath.length === 0) {
    showSnackbar('Drop an image file to use it as the SVG reference.')
    return
  }

  useSvgStore.getState().setReferenceImagePath(imagePath)
}
