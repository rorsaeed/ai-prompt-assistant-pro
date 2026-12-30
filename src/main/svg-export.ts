import { existsSync } from 'node:fs'
import { mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { shell, type BrowserWindow } from 'electron'
import { sanitizeSvg } from '@shared/svg-sanitize'
import { decodeFrames, encodeApng, encodeGif, encodePng, type RasterImage } from './image-codecs'
import type { FfmpegService, ExecFile } from './ffmpeg'
import { runProcess } from './ffmpeg'
import { saveDialogDefaultPath } from './save-folder'
import { showSaveDialog } from './dialogs'

/**
 * Every `_SvgResultCardState` action that touches the filesystem, a subprocess
 * or the system browser, moved into MAIN.
 *
 * The renderer captures frames — it has to, they only exist in the preview
 * frame's DOM — and hands them here as base64 PNGs, exactly the shape
 * `_captureAnimationFrames` produces. It never sends a path outside the save
 * dialog's own result, never sends an FFmpeg argument, and never sends a URL:
 * the two video argument vectors below are constants, selected by a `'mp4'` /
 * `'mov'` discriminant.
 */

/** `_exportMp4`'s vector. */
const MP4_ARGS: readonly string[] = [
  '-vf',
  'scale=trunc(iw/2)*2:trunc(ih/2)*2',
  '-c:v',
  'libx264',
  '-crf',
  '18',
  '-pix_fmt',
  'yuv420p',
  '-movflags',
  '+faststart'
]

/** `_exportMov`'s vector (`:1081-1086`) — QuickTime RLE, lossless with alpha. */
const MOV_ARGS: readonly string[] = ['-c:v', 'qtrle', '-pix_fmt', 'argb']

export const SVG_VIDEO_FORMATS = {
  mp4: { label: 'MP4', dialogTitle: 'Save MP4', ext: 'mp4', args: MP4_ARGS },
  mov: { label: 'MOV (Lossless)', dialogTitle: 'Save MOV', ext: 'mov', args: MOV_ARGS }
} as const

export type SvgVideoFormat = keyof typeof SVG_VIDEO_FORMATS

export interface SvgExportEnvironment {
  ffmpeg: FfmpegService
  /** `Directory.systemTemp` (`:687`, `:992`). */
  tempDir?: string
  execFileImpl?: ExecFile
  now?: () => number
  /** `default_save_folder`: the folder the save dialogs start in, or `null`. */
  saveFolder?: () => string | null
}

export class SvgExportService {
  private readonly ffmpeg: FfmpegService
  private readonly tempDir: string
  private readonly execFileImpl: ExecFile
  private readonly now: () => number
  private readonly saveFolder: () => string | null

  constructor(env: SvgExportEnvironment) {
    this.ffmpeg = env.ffmpeg
    this.tempDir = env.tempDir ?? tmpdir()
    this.execFileImpl = env.execFileImpl ?? runProcess
    this.now = env.now ?? ((): number => Date.now())
    this.saveFolder = env.saveFolder ?? ((): null => null)
  }

  /** `_downloadSvg` (`:637-657`). A cancelled dialog writes nothing and says nothing. */
  async saveSvg(
    window: BrowserWindow | null,
    contents: string,
    suggestedName: string
  ): Promise<string | null> {
    const path = await this.pickSavePath(window, 'Save SVG', suggestedName, [
      { name: 'SVG', extensions: ['svg'] }
    ])
    if (path === null) return null
    // Re-sanitised at the boundary rather than trusted. The renderer only ever
    // passes an already-sanitised `svgContent`, but the channel's contract is a
    // bare string and the saved `.svg` is the one artefact a user double-clicks
    // into a browser with no CSP behind it — the same reasoning that makes
    // `openAnimationInBrowser` sanitise its input.
    await writeFile(path, sanitizeSvg(contents), 'utf8')
    return path
  }

  /** `_exportPng`'s tail (`:835-849`) — the capture itself happens renderer-side. */
  async savePng(
    window: BrowserWindow | null,
    pngBase64: string,
    suggestedName: string
  ): Promise<string | null> {
    const path = await this.pickSavePath(window, 'Save PNG', suggestedName, [
      { name: 'PNG', extensions: ['png'] }
    ])
    if (path === null) return null
    await writeFile(path, Buffer.from(pngBase64, 'base64'))
    return path
  }

  /**
   * `_exportGif` / `_exportApng` (`:891-973`). The decode-then-encode pass is
   * `_encodeGifIsolate` / `_encodeApngIsolate`, including the silent skip of any
   * frame the decoder rejects and the `Failed to decode frames` throw when none
   * survive.
   */
  async saveAnimation(
    window: BrowserWindow | null,
    kind: 'gif' | 'apng',
    framesBase64: readonly string[],
    suggestedName: string
  ): Promise<string | null> {
    const decoded = decodeFrames(framesBase64.map((b64) => Buffer.from(b64, 'base64')))
    if (decoded.length === 0) throw new Error('Failed to decode frames')
    const bytes = kind === 'gif' ? encodeGif(decoded) : encodeApng(decoded)

    const path = await this.pickSavePath(
      window,
      kind === 'gif' ? 'Save GIF' : 'Save Animated PNG',
      suggestedName,
      [{ name: kind === 'gif' ? 'GIF' : 'PNG', extensions: [kind === 'gif' ? 'gif' : 'png'] }]
    )
    if (path === null) return null
    await writeFile(path, bytes)
    return path
  }

  /**
   * `_exportVideoWithFfmpeg` (`:979-1051`).
   *
   * The Dart hardcodes `\\` in every path it builds here (`:992`, `:1000`,
   * `:1005`, `:1012`), which WIDGET-SPEC records as D8 and asks about in H3.
   * `join` is used instead: on Windows — the only platform F-10 targets and the
   * only one `getFFmpegPath`'s download step supports — it emits the identical
   * separator, so this is byte-identical where it runs and merely does not
   * corrupt paths where it does not.
   *
   * The `finally` ordering is preserved: the frame directory is removed *before*
   * the caller's spinner clears, exactly as `:1043-1049` does.
   */
  async saveVideo(
    window: BrowserWindow | null,
    format: SvgVideoFormat,
    framesBase64: readonly string[],
    frameRate: number,
    suggestedName: string
  ): Promise<string | null> {
    const spec = SVG_VIDEO_FORMATS[format]
    const timestamp = this.now()
    const frameDir = join(this.tempDir, `svr_frames_${timestamp}`)

    try {
      if (framesBase64.length === 0) throw new Error('No frames captured')

      await mkdir(frameDir, { recursive: true })
      for (let i = 0; i < framesBase64.length; i += 1) {
        await writeFile(
          join(frameDir, `frame${i}.png`),
          Buffer.from(framesBase64[i] as string, 'base64')
        )
      }

      const ffmpeg = await this.ffmpeg.getFFmpegPath()
      const tempOut = join(frameDir, `output.${spec.ext}`)
      const result = await this.execFileImpl(ffmpeg, [
        '-y',
        '-framerate',
        String(frameRate),
        '-i',
        join(frameDir, 'frame%d.png'),
        ...spec.args,
        tempOut
      ])
      if (result.exitCode !== 0) throw new Error(`FFmpeg error: ${result.stderr}`)

      const videoBytes = await readFile(tempOut)
      const path = await this.pickSavePath(window, spec.dialogTitle, suggestedName, [
        { name: spec.label, extensions: [spec.ext] }
      ])
      if (path === null) return null
      await writeFile(path, videoBytes)
      return path
    } finally {
      if (existsSync(frameDir)) await rm(frameDir, { recursive: true, force: true })
    }
  }

  /**
   * `_playAnimationInBrowser` (`:659-707`). The HTML wrapper is byte-for-byte
   * the Dart's (`:660-685`), including the `#1a1a2e` page background and the
   * `90vw`/`90vh` caps; `launchUrl(Uri.file(...))` becomes `shell.openPath`.
   *
   * The SVG has already been sanitised by `SvgGenerationService.generateSvg`, so
   * the file that lands in the user's default browser — which has no CSP and no
   * sandbox behind it — carries no script and no external reference. It is
   * sanitised again here because this is the one export that becomes a live
   * document rather than an image.
   */
  async openAnimationInBrowser(svgContent: string): Promise<boolean> {
    const html = `<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>SVG Animation Preview</title>
  <style>
    body {
      margin: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 100vh;
      background: #1a1a2e;
    }
    svg {
      max-width: 90vw;
      max-height: 90vh;
    }
  </style>
</head>
<body>
${sanitizeSvg(svgContent)}
</body>
</html>
`
    const file = join(this.tempDir, `svg_preview_${this.now()}.html`)
    await writeFile(file, html, 'utf8')
    // `launchUrl` returns false when nothing handled the URL; `openPath`
    // reports the same condition as a non-empty error string.
    const error = await shell.openPath(file)
    return error.length === 0
  }

  private async pickSavePath(
    window: BrowserWindow | null,
    title: string,
    suggestedName: string,
    filters: { name: string; extensions: string[] }[]
  ): Promise<string | null> {
    const options = { title, defaultPath: saveDialogDefaultPath(suggestedName, this.saveFolder()), filters }
    const result = await showSaveDialog(window, options)
    if (result.canceled || result.filePath === undefined) return null
    return result.filePath
  }
}

/** Re-exported so tests can assert against the encoder without a service. */
export type { RasterImage }
export { encodeGif, encodeApng, encodePng }
