import { useRef, useState } from 'react'
import type { SvgResult } from '../../stores/svg'
import { svgExportFileName } from '../../stores/svg'
import { showSnackbar } from '../ui/Snackbar'
import { Badge, Button, IconButton, Spinner } from '../ui/controls'
import { Menu, MenuGroup, MenuGroupLabel, MenuItem, MenuPopup, MenuTrigger } from '../ui/Menu'
import {
  AnimationIcon,
  CopyIcon,
  DownloadIcon,
  DrawIcon,
  GifBoxIcon,
  ImageIcon,
  MovieIcon,
  OpenInNewIcon,
  PlayCircleIcon,
  VideoFileIcon,
  WarningIcon
} from '../icons'
import { SvgPreviewFrame, type SvgPreviewHandle } from './SvgPreviewFrame'

/**
 * Port of `_SvgResultCard` / `_SvgResultCardState`.
 *
 *
 * Signal's panel in every design: a head row with its actions
 * over a checkerboard stage.
 *
 * The export menu's item set is deliberate and kept: one entry for a static result and five
 * for an animated one. WIDGET-SPEC D3 (the static card's square bottom corners) is no longer
 * reproduced: the card clips its stage.
 */

const EXPORT_FRAME_COUNT_ANIMATION = 24
const EXPORT_FRAME_COUNT_VIDEO = 60
const EXPORT_FRAME_RATE = 30

export function SvgResultCard({ result }: { result: SvgResult }): React.JSX.Element {
  const previewRef = useRef<SvgPreviewHandle | null>(null)
  const [exporting, setExporting] = useState(false)
  const [exportType, setExportType] = useState<string | null>(null)
  // `_errorMsg` (`:1423`). Unreachable in practice: the preview frame is a
  // document in the same Chromium that is already running the app, so there is
  // no runtime to be missing. The state, its layout and its strings are kept
  // verbatim because the brief is "Match Flutter layout, strings, states".
  const [frameFailed, setFrameFailed] = useState(false)

  /** `_copySvgCode` (`:625-635`) — a 2-second snackbar, unlike every other one here. */
  const copySvgCode = (): void => {
    void navigator.clipboard.writeText(result.svgContent).catch(() => {
      // The Dart neither awaits `Clipboard.setData` nor handles its failure, and
      // shows the snackbar unconditionally either way (`:626-627`).
    })
    showSnackbar('SVG code copied to clipboard', 2000)
  }

  /** `_downloadSvg` (`:637-657`). */
  const downloadSvg = async (): Promise<void> => {
    const name = svgExportFileName(result.prompt, 'svg', Date.now())
    const path = await window.api.svgGeneration.saveSvg(result.svgContent, name)
    // A cancelled dialog is silent (`:644`).
    if (path !== null) showSnackbar('SVG saved successfully.')
  }

  /** `_playAnimationInBrowser` (`:659-707`). */
  const playInBrowser = async (): Promise<void> => {
    try {
      const opened = await window.api.svgGeneration.openInBrowser(result.svgContent)
      if (!opened) showSnackbar('Could not open browser for animation preview.')
    } catch (cause) {
      showSnackbar(
        `Failed to open animation: ${cause instanceof Error ? cause.message : String(cause)}`
      )
    }
  }

  /**
   * The five exports share one shape: set the spinner and its label, do the
   * work, report, then clear in a `finally`.
   */
  /**
   * `spinnerLabel` feeds `Exporting <type>...` (`:1252`, from `_exportType`);
   * `failureLabel` feeds `<name> export failed: <e>`. They are the same word
   * everywhere except APNG, where the Dart sets `_exportType = 'APNG'` (`:939`)
   * but reports `Animated PNG export failed:` (`:963`).
   */
  const runExport = async (
    spinnerLabel: string,
    failureLabel: string,
    work: () => Promise<void>
  ): Promise<void> => {
    setExporting(true)
    setExportType(spinnerLabel)
    try {
      await work()
    } catch (cause) {
      showSnackbar(
        `${failureLabel} export failed: ${cause instanceof Error ? cause.message : String(cause)}`
      )
    } finally {
      setExporting(false)
      setExportType(null)
    }
  }

  /**
   * `_exportPng` (`:813-863`).
   *
   * The Dart branches here: an animated result is captured through the WebView's
   * JS, a static one through `RenderRepaintBoundary.toImage(pixelRatio: 2.0)`
   * (`:828-833`). Both paths land on the frame capture in this port, because
   * both previews *are* the frame — which also means WIDGET-SPEC's D6 (the
   * unguarded `currentContext!` that throws once the card scrolls out of
   * `ListView.builder`'s window) has nothing to reproduce: the card is always
   * mounted here, and there is no `RepaintBoundary` to look up.
   */
  const exportPng = (): Promise<void> =>
    runExport('PNG', 'PNG', async () => {
      const png = await requirePreview().capturePng()
      const name = svgExportFileName(result.prompt, 'png', Date.now())
      const path = await window.api.svgGeneration.savePng(png, name)
      if (path !== null) showSnackbar('PNG saved successfully.')
    })

  /** `_exportGif` (`:891-928`) and `_exportApng` (`:936-973`). */
  const exportAnimation = (kind: 'gif' | 'apng'): Promise<void> =>
    runExport(kind === 'gif' ? 'GIF' : 'APNG', kind === 'gif' ? 'GIF' : 'Animated PNG', async () => {
      const frames = await requirePreview().captureFrames(EXPORT_FRAME_COUNT_ANIMATION)
      if (frames.length === 0) throw new Error('No frames captured')
      const name = svgExportFileName(result.prompt, kind === 'gif' ? 'gif' : 'png', Date.now())
      const path = await window.api.svgGeneration.saveAnimation(kind, frames, name)
      if (path !== null) {
        showSnackbar(kind === 'gif' ? 'GIF saved successfully.' : 'Animated PNG saved successfully.')
      }
    })

  /** `_exportMp4` / `_exportMov` through `_exportVideoWithFfmpeg` (`:979-1087`). */
  const exportVideo = (format: 'mp4' | 'mov'): Promise<void> => {
    const label = format === 'mp4' ? 'MP4' : 'MOV (Lossless)'
    return runExport(label, label, async () => {
      const frames = await requirePreview().captureFrames(EXPORT_FRAME_COUNT_VIDEO)
      if (frames.length === 0) throw new Error('No frames captured')
      const name = svgExportFileName(result.prompt, format, Date.now())
      const path = await window.api.svgGeneration.saveVideo(
        format,
        frames,
        EXPORT_FRAME_RATE,
        name
      )
      if (path !== null) showSnackbar(`${label} saved successfully.`)
    })
  }

  /** `if (_animatedController == null) throw Exception('WebView not ready')` (`:870-872`). */
  const requirePreview = (): SvgPreviewHandle => {
    const handle = previewRef.current
    if (handle === null) throw new Error('WebView not ready')
    return handle
  }

  const exportLabel = exporting ? `Exporting ${String(exportType)}...` : 'Export'
  const glyphPx = 16

  return (
    <article
      className="svg-card"
      data-testid="svg-result-card"
      data-animated={result.isAnimated ? 'true' : 'false'}
      data-busy={exporting ? 'true' : undefined}
    >
      {/* The head (`:1165-1238`): the pen, the prompt as typed, and the Animated badge. */}
      <div className="svg-card-head">
        <span className="svg-card-glyph" aria-hidden="true">
          <DrawIcon size={glyphPx} />
        </span>
        <span className="svg-card-prompt" dir="auto" title={result.prompt} data-testid="svg-result-prompt">
          {result.prompt}
        </span>
        {result.isAnimated ? (
          <Badge tone="accent" className="svg-card-badge">
            Animated
          </Badge>
        ) : null}
      </div>

      {/* The actions: a row beside the head. */}
      <div className="svg-card-actions" role="group" aria-label="Result actions">
        {result.isAnimated ? (
          <IconButton
            size="sm"
            label="Play Animation in Browser"
            data-testid="svg-play-in-browser"
            onClick={() => void playInBrowser()}
          >
            <PlayCircleIcon size={glyphPx} />
          </IconButton>
        ) : null}
        <IconButton size="sm" label="Copy SVG Code" data-testid="svg-copy" onClick={copySvgCode}>
          <CopyIcon size={glyphPx} />
        </IconButton>
        <IconButton size="sm" label="Download SVG" data-testid="svg-download" onClick={() => void downloadSvg()}>
          <DownloadIcon size={glyphPx} />
        </IconButton>

        {/* `PopupMenuButton` (`:1239-1314`): the glyph becomes a spinner and the
            menu is disabled outright while an export runs (`:1253`). */}
        <Menu>
          <MenuTrigger
            disabled={exporting}
            render={<IconButton size="sm" label={exportLabel} data-testid="svg-export-menu" />}
          >
            {exporting ? <Spinner size={14} testId="svg-export-busy" /> : <OpenInNewIcon size={glyphPx} />}
          </MenuTrigger>
          <MenuPopup label="Export" align="end" className="min-w-[220px]">
            <MenuGroup>
              <MenuGroupLabel>Export</MenuGroupLabel>
              <MenuItem icon={<ImageIcon size={glyphPx} />} testId="svg-export-png" onClick={() => void exportPng()}>
                Export as PNG
              </MenuItem>
              {/* Only an animated result offers the other four (`:1271`). */}
              {result.isAnimated ? (
                <>
                  <MenuItem
                    icon={<GifBoxIcon size={glyphPx} />}
                    testId="svg-export-gif"
                    onClick={() => void exportAnimation('gif')}
                  >
                    Export as GIF
                  </MenuItem>
                  <MenuItem
                    icon={<AnimationIcon size={glyphPx} />}
                    testId="svg-export-apng"
                    onClick={() => void exportAnimation('apng')}
                  >
                    Export as Animated PNG
                  </MenuItem>
                  <MenuItem
                    icon={<VideoFileIcon size={glyphPx} />}
                    hint="Near-lossless, universal"
                    testId="svg-export-mp4"
                    onClick={() => void exportVideo('mp4')}
                  >
                    Export as MP4
                  </MenuItem>
                  <MenuItem
                    icon={<MovieIcon size={glyphPx} />}
                    hint="Lossless, VLC / QuickTime"
                    testId="svg-export-mov"
                    onClick={() => void exportVideo('mov')}
                  >
                    Export as MOV
                  </MenuItem>
                </>
              ) : null}
            </MenuGroup>
          </MenuPopup>
        </Menu>
      </div>

      {frameFailed ? (
        <PreviewUnavailable />
      ) : (
        /* Animated: a fixed-height stage (`SizedBox(height: 400)`, `:1321-1323`). Static:
           the padded stage the picture is fitted into (`:1333-1342`). Both on the
           checkerboard, which the frame paints itself. */
        <div className="svg-card-stage" data-mode={result.isAnimated ? 'animated' : 'static'}>
          <SvgPreviewFrame
            ref={previewRef}
            svgContent={result.svgContent}
            mode={result.isAnimated ? 'animated' : 'static'}
            background="stage"
            // Animated: `_isReady` gates it behind a 32px ring (`:1534-1545`). Static:
            // `SvgPicture.string`'s `placeholderBuilder`, a 48px ring (`:1098-1105`).
            showLoadingUntilReady
            {...(result.isAnimated ? {} : { loadingSize: 48 })}
            testId="svg-preview-frame"
            onLoadFailed={() => setFrameFailed(true)}
          />
        </div>
      )}
    </article>
  )
}

/**
 * `_AnimatedSvgPreviewState`'s error branch (`:1493-1531`), strings unchanged.
 *
 * In the original this is the WebView2 runtime being absent from the machine. It
 * has no Electron analogue — the preview frame is a plain document in the
 * browser the app is already running inside — so this is kept for the string
 * table and the layout, not because it can fire. The ledger records it as
 * knowingly unreachable.
 */
function PreviewUnavailable(): React.JSX.Element {
  return (
    <div className="svg-card-unavailable" role="alert" data-testid="svg-preview-unavailable">
      <span className="svg-card-unavailable-glyph" aria-hidden="true">
        <WarningIcon size={32} />
      </span>
      <p className="svg-card-unavailable-title">WebView2 Runtime Missing or Failed</p>
      <p className="svg-card-unavailable-text">
        Windows WebView2 runtime is required to play animated SVGs directly in the app.
      </p>
      <Button
        variant="danger-solid"
        size="sm"
        onClick={() =>
          void window.api.shell.openExternal('https://developer.microsoft.com/en-us/microsoft-edge/webview2/')
        }
      >
        <DownloadIcon size={16} />
        Download WebView2
      </Button>
    </div>
  )
}
