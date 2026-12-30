import { execFile } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdir, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { GenerationCancelledError } from './providers/errors'

/**
 * FFmpeg: discovery, auto-download, and what a video attached to a chat needs (`extractFramesEvenly`). SVG Studio's export uses the same executable.
 *
 * **No arbitrary shell execution is exposed to the renderer.** Every function here builds its own fixed argument vector
 * and is reached through a named IPC method that takes file paths and nothing else. `execFile` is used rather than `exec`
 * so no shell parses the arguments at all: a path containing `&` or a quote is an argument, never a command.
 */

/** `_downloadFFmpegWindows`'s pinned release. */
export const FFMPEG_DOWNLOAD_URL =
  'https://github.com/GyanD/codexffmpeg/releases/download/2026-02-18-git-52b676bb29/ffmpeg-2026-02-18-git-52b676bb29-essentials_build.zip'

export interface FfmpegEnvironment {
  /** Where a downloaded `ffmpeg.exe` is cached — `getApplicationSupportDirectory`. */
  supportDir: string
  /** Where intermediate artefacts are written. */
  workDir: string
  execFileImpl?: ExecFile
  fetchImpl?: typeof fetch
  extractZipImpl?: (zipPath: string, targetDir: string) => Promise<void>
  now?: () => number
}

export interface ProcessResult {
  exitCode: number
  stdout: string
  stderr: string
}

export type ExecFile = (
  file: string,
  args: string[],
  signal?: AbortSignal
) => Promise<ProcessResult>

/**
 * `Process.run`. Never a shell: `execFile` passes the vector straight to
 * `CreateProcess`.
 *
 * A non-zero exit is a *result*, not a rejection — `Process.run` reports the
 * code in `ProcessResult` and every caller below branches on it. Only a failure
 * to spawn at all rejects.
 *
 * `signal` is what makes Stop reach the subprocess. Without it the run's
 * `AbortController` was only consulted *between* steps, so pressing Stop during
 * a concat on a large clip dropped the bubble while FFmpeg kept going to
 * completion and wrote an orphan file next to the user's source video.
 */
export const runProcess: ExecFile = (file, args, signal) =>
  new Promise((resolve, reject) => {
    execFile(
      file,
      args,
      { maxBuffer: 32 * 1024 * 1024, ...(signal === undefined ? {} : { signal }) },
      (error, stdout, stderr) => {
        if (error === null) {
          resolve({ exitCode: 0, stdout, stderr })
          return
        }
        // Killed because the run was cancelled. Reported as cancellation rather
        // than as an FFmpeg failure, so the studio drops it silently instead of
        // showing an error card for something the user asked to stop.
        if (signal?.aborted === true) {
          reject(new GenerationCancelledError())
          return
        }
        if (typeof error.code === 'number') {
          // A non-zero exit — `Process.run` reports this in `ProcessResult`.
          resolve({ exitCode: error.code, stdout, stderr })
          return
        }
        // ENOENT and friends: the binary is not there at all, or the spawn
        // itself failed. `Process.run` throws for these too.
        const failure: Error = error
        reject(failure)
      }
    )
  })

/**
 * The `powershell` argv for expanding one archive.
 *
 * Two things matter and both were wrong when the paths were interpolated into a
 * double-quoted PowerShell string:
 *
 * - Inside `"…"`, `$(…)` is command substitution and `` ` `` is an escape, and
 *   every one of those is a legal Windows path character. These paths are
 *   derived from the user profile, so they are not attacker-controlled in the
 *   usual sense — but they are not literals either.
 * - `-Path` accepts **wildcards**, so a perfectly ordinary `C:\Users\J[ohn]`
 *   silently matches nothing and the extraction fails with a message that
 *   points nowhere.
 *
 * A single-quoted PowerShell string performs no substitution at all; the only
 * character needing an escape is `'`, which doubles. `-LiteralPath` then turns
 * off globbing.
 *
 * Two more things, both measured on Windows 11 with PowerShell 7 installed:
 *
 * - **The archive module is loaded from `$PSHOME`.** `powershell` is Windows
 *   PowerShell 5.1, but it inherits `PSModulePath` from whatever started the
 *   app. A process started from a PowerShell 7 terminal (`npm run dev`, a
 *   shortcut a pwsh script opened) carries PowerShell 7's module folders
 *   first, so 5.1 autoloads PowerShell 7's `Microsoft.PowerShell.Archive`, whose
 *   `Expand-Archive` calls a.NET Core overload.NET Framework lacks ("Cannot
 *   find an overload for "ExtractToDirectory" and the argument count: "3"") and
 *   extracts nothing. Importing the module beside the running PowerShell by
 *   path takes the one that matches it, whatever the inherited path says.
 * - **`$ErrorActionPreference = 'Stop'`**, because `Expand-Archive` reports its
 *   failures (that one, a corrupt or truncated archive's "Central Directory
 *   corrupt.", a file another process holds) as *non-terminating* errors: they
 *   go to stderr and `powershell -Command` still exits 0. The callers treat
 *   exit 0 as success and drop stderr, so the cause was lost. With it, any such
 *   error ends the command with exit code 1 and its message on stderr.
 *
 * The module path uses `/`: a backslash here is one more layer of escaping for
 * nothing, and PowerShell takes either.
 */
export function expandArchiveArgs(zipPath: string, targetDir: string): string[] {
  const quote = (value: string): string => `'${value.replace(/'/g, "''")}'`
  return [
    '-NoProfile',
    '-Command',
    "$ErrorActionPreference = 'Stop'; " +
      "Import-Module (Join-Path $PSHOME 'Modules/Microsoft.PowerShell.Archive'); " +
      `Expand-Archive -LiteralPath ${quote(zipPath)} -DestinationPath ${quote(targetDir)} -Force`
  ]
}

export class FfmpegService {
  /**
   * `VideoUtils._ffmpegPath` — a static cache, so the PATH
   * probe and any download happen once per process.
   */
  private cachedPath: string | null = null
  private readonly env: Required<Omit<FfmpegEnvironment, 'extractZipImpl'>> & {
    extractZipImpl: (zipPath: string, targetDir: string) => Promise<void>
  }

  constructor(env: FfmpegEnvironment) {
    this.env = {
      supportDir: env.supportDir,
      workDir: env.workDir,
      execFileImpl: env.execFileImpl ?? runProcess,
      fetchImpl: env.fetchImpl ?? globalThis.fetch,
      extractZipImpl: env.extractZipImpl ?? ((zip, target) => this.extractZip(zip, target)),
      now: env.now ?? ((): number => Date.now())
    }
  }

  /** Test hook: forget the memoised discovery result. */
  resetCache(): void {
    this.cachedPath = null
  }

  /**
   * `VideoUtils.getFFmpegPath`.
   *
   * Three steps in order: probe `ffmpeg -version` on PATH, look for a
   * previously downloaded `ffmpeg.exe` beside the app's support directory, then
   * download one. The Dart guards the download with `Platform.isWindows`
   * because the archive is a Windows build; that guard is kept.
   */
  async getFFmpegPath(): Promise<string> {
    if (this.cachedPath !== null) return this.cachedPath

    // 1. On PATH.
    try {
      const result = await this.env.execFileImpl('ffmpeg', ['-version'])
      if (result.exitCode === 0) {
        this.cachedPath = 'ffmpeg'
        return this.cachedPath
      }
    } catch {
      // `catch (_) {}` — a missing binary is not an
      // error here, it just means step 2.
    }

    // 2. Previously downloaded.
    const localFfmpeg = join(this.env.supportDir, 'ffmpeg.exe')
    if (existsSync(localFfmpeg)) {
      this.cachedPath = localFfmpeg
      return this.cachedPath
    }

    // 3. Download it.
    if (process.platform === 'win32') {
      await this.downloadFFmpegWindows(this.env.supportDir)
      if (existsSync(localFfmpeg)) {
        this.cachedPath = localFfmpeg
        return this.cachedPath
      }
    }

    throw new Error('FFmpeg is not installed or available. Auto-download failed.')
  }

  /** `_downloadFFmpegWindows`. */
  private async downloadFFmpegWindows(targetDir: string): Promise<void> {
    await mkdir(targetDir, { recursive: true })
    await mkdir(this.env.workDir, { recursive: true })
    const zipPath = join(this.env.workDir, 'ffmpeg_temp.zip')

    try {
      const response = await this.env.fetchImpl(FFMPEG_DOWNLOAD_URL)
      if (!response.ok) {
        throw new Error(`FFmpeg download failed with HTTP ${response.status}.`)
      }
      await writeFile(zipPath, new Uint8Array(await response.arrayBuffer()))

      const extractDir = join(this.env.workDir, `ffmpeg_extract_${this.env.now()}`)
      await mkdir(extractDir, { recursive: true })
      try {
        await this.env.extractZipImpl(zipPath, extractDir)
        // The Dart walks the archive for the single entry whose name ends in
        // `ffmpeg.exe` and stops at the first hit (`:59-67`).
        const found = await findFile(extractDir, 'ffmpeg.exe')
        if (found !== null) {
          await writeFile(join(targetDir, 'ffmpeg.exe'), await readFile(found))
        }
      } finally {
        await rm(extractDir, { recursive: true, force: true })
      }
    } finally {
      // `finally { if (exists) delete }` (`:68-73`).
      await rm(zipPath, { force: true })
    }
  }

  /**
   * Expands the downloaded archive with `Expand-Archive`, as the Dart does; the
   * archive path is one this process just wrote, never a caller's string.
   * `expandArchiveArgs` makes a failure exit non-zero with its reason, which is
   * what is thrown here.
   */
  private async extractZip(zipPath: string, targetDir: string): Promise<void> {
    const result = await this.env.execFileImpl('powershell', expandArchiveArgs(zipPath, targetDir))
    if (result.exitCode !== 0) {
      throw new Error(`Failed to extract archive: ${result.stderr}`)
    }
  }

  /**
   * `VideoUtils.extractFramesEvenly`.
   *
   * Samples the clip at `fps` and keeps the first `maxFrames` results, so a
   * long video is summarised rather than exploded. The Dart writes into
   * `getTemporaryDirectory`; the port writes into the app's own
   * `media_tools` scratch root for the same reason `generatedImagesDir` exists —
   * an OS temp sweep must not empty something a request in flight is reading.
   *
   * The returned paths are sorted by name, which is frame order because
   * `frame_%04d.jpg` zero-pads.
   *
   * `maxEdge` (audit I4b) scales a frame down, keeping its shape, so that neither side exceeds it;
   * a smaller frame is left as it is. Only the agent's inspection asks for it: sixteen frames of a
   * 4K clip at full size could take a request past its provider's limit. Without it the arguments
   * are exactly the Dart's.
   */
  async extractFramesEvenly(
    videoPath: string,
    options: { maxFrames?: number; fps?: number; outDir?: string; maxEdge?: number } = {},
    signal?: AbortSignal
  ): Promise<string[]> {
    const maxFrames = options.maxFrames ?? 8
    const fps = options.fps ?? 1.0
    const ffmpeg = await this.getFFmpegPath()
    if (!existsSync(videoPath)) {
      throw new Error(`Video file not found at ${videoPath}`)
    }

    // `outDir`: the agent's inspection writes into its run's own folder, which the
    // run removes when it ends. It must be a folder of its own: every `.jpg` in it is returned.
    const outDir = options.outDir ?? join(this.env.workDir, `llama_video_frames_${this.env.now()}`)
    await mkdir(outDir, { recursive: true })
    const outPattern = join(outDir, 'frame_%04d.jpg')
    // The quotes are FFmpeg's filtergraph quoting, not a shell's (there is none): they keep the
    // comma inside `min(…)` from ending the filter.
    const edge = options.maxEdge === undefined ? null : Math.max(16, Math.floor(options.maxEdge))
    const scale = edge === null ? '' : `,scale='min(${edge},iw)':'min(${edge},ih)':force_original_aspect_ratio=decrease`

    const result = await this.env.execFileImpl(
      ffmpeg,
      [
        '-y',
        '-i',
        videoPath,
        '-vf',
        `fps=${formatFps(fps)}${scale}`,
        '-frames:v',
        String(maxFrames),
        '-q:v',
        '3',
        outPattern
      ],
      signal
    )
    if (result.exitCode !== 0) {
      throw new Error(`Failed to extract video frames: ${result.stderr}`)
    }

    const entries = await readdir(outDir, { withFileTypes: true })
    return entries
      .filter((entry) => entry.isFile() && entry.name.endsWith('.jpg'))
      .map((entry) => join(outDir, entry.name))
      .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))
  }
}

/**
 * `fps == fps.truncateToDouble ? fps.toInt: toStringAsFixed(4)` with the
 * trailing zeros stripped. `1.0` becomes `1`, `0.5`
 * becomes `0.5`, and nothing reaches FFmpeg as `0.5000`.
 */
function formatFps(fps: number): string {
  return Number.isInteger(fps) ? String(fps) : fps.toFixed(4).replace(/0+$/, '')
}

/** Depth-first search for the first file whose name matches, case-insensitively. */
async function findFile(root: string, name: string): Promise<string | null> {
  const lowered = name.toLowerCase()
  const entries = await readdir(root, { withFileTypes: true })
  for (const entry of entries) {
    const full = join(root, entry.name)
    if (entry.isFile() && entry.name.toLowerCase().endsWith(lowered)) return full
    if (entry.isDirectory()) {
      const nested = await findFile(full, name)
      if (nested !== null) return nested
    }
  }
  return null
}
