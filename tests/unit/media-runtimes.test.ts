import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { execFile } from 'node:child_process'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import {
  FFMPEG_DOWNLOAD_URL,
  FfmpegService,
  expandArchiveArgs,
  type ExecFile,
  type FfmpegEnvironment,
  type ProcessResult
} from '../../src/main/ffmpeg'
import { makeZip } from '../fixtures/make-zip'

/**
 * The two subprocess-backed runtimes, driven entirely through injected seams:
 * no real ffmpeg, no real whisper-server, no network, and no sleeps that a
 * developer would notice. Every assertion is on the argument vector or on the
 * file the step produced.
 */

let root: string
let supportDir: string
let workDir: string
let videoA: string
let videoB: string

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-rt-'))
  supportDir = join(root, 'support')
  workDir = join(root, 'work')
  mkdirSync(supportDir, { recursive: true })
  mkdirSync(workDir, { recursive: true })
  videoA = join(root, 'a.mp4')
  videoB = join(root, 'b.mp4')
  writeFileSync(videoA, 'A')
  writeFileSync(videoB, 'B')
})

afterEach(() => {
  rmSync(root, { recursive: true, force: true })
})

interface Invocation {
  file: string
  args: string[]
}

/** Records every spawn and answers from a per-call script. */
function recordingExec(
  handler: (call: Invocation, index: number) => ProcessResult | Promise<ProcessResult>
): { execFileImpl: ExecFile; calls: Invocation[]; signals: (AbortSignal | undefined)[] } {
  const signals: (AbortSignal | undefined)[] = []
  const calls: Invocation[] = []
  const execFileImpl: ExecFile = async (file, args, signal) => {
    const call = { file, args }
    signals.push(signal)
    calls.push(call)
    return handler(call, calls.length - 1)
  }
  return { execFileImpl, calls, signals }
}

const ok = (stderr = ''): ProcessResult => ({ exitCode: 0, stdout: '', stderr })
const fail = (stderr: string): ProcessResult => ({ exitCode: 1, stdout: '', stderr })

function ffmpeg(
  execFileImpl: ExecFile,
  overrides: Partial<FfmpegEnvironment> = {}
): FfmpegService {
  return new FfmpegService({
    supportDir,
    workDir,
    execFileImpl,
    now: () => 1700000000000,
    ...overrides
  })
}

// ══════════════════════════════════════════════════════════
// FFmpeg discovery
// ══════════════════════════════════════════════════════════

describe('FfmpegService.getFFmpegPath', () => {
  it('uses ffmpeg from PATH when the version probe succeeds', async () => {
    const { execFileImpl, calls } = recordingExec(() => ok())
    const path = await ffmpeg(execFileImpl).getFFmpegPath()
    expect(path).toBe('ffmpeg')
    expect(calls[0]).toEqual({ file: 'ffmpeg', args: ['-version'] })
  })

  it('memoises the result so the probe runs once per process', async () => {
    const { execFileImpl, calls } = recordingExec(() => ok())
    const service = ffmpeg(execFileImpl)
    await service.getFFmpegPath()
    await service.getFFmpegPath()
    await service.getFFmpegPath()
    expect(calls).toHaveLength(1)
  })

  it('falls through to a previously downloaded binary when PATH has none', async () => {
    const local = join(supportDir, 'ffmpeg.exe')
    writeFileSync(local, 'binary')
    const { execFileImpl, calls } = recordingExec(() => {
      // `Process.run` throws ENOENT when the executable does not exist; the
      // Dart's `catch (_) {}` swallows it and moves to step 2.
      const error = new Error('spawn ffmpeg ENOENT')
      throw error
    })
    expect(await ffmpeg(execFileImpl).getFFmpegPath()).toBe(local)
    expect(calls).toHaveLength(1)
  })

  it('treats a non-zero version probe as "not on PATH"', async () => {
    const local = join(supportDir, 'ffmpeg.exe')
    writeFileSync(local, 'binary')
    const { execFileImpl } = recordingExec(() => fail('bad'))
    expect(await ffmpeg(execFileImpl).getFFmpegPath()).toBe(local)
  })

  it('downloads and extracts the pinned build when nothing is installed', async () => {
    const { execFileImpl } = recordingExec(() => {
      throw new Error('spawn ffmpeg ENOENT')
    })
    let requested: string | null = null
    const fetchImpl = (async (url: string) => {
      requested = String(url)
      return new Response(new Uint8Array([1, 2, 3]), { status: 200 })
    }) as unknown as typeof fetch

    const extracted: { zip: string; target: string }[] = []
    const service = new FfmpegService({
      supportDir,
      workDir,
      execFileImpl,
      fetchImpl,
      now: () => 42,
      extractZipImpl: async (zip, target) => {
        extracted.push({ zip, target })
        // Stand in for the archive layout: a nested bin/ffmpeg.exe.
        mkdirSync(join(target, 'build', 'bin'), { recursive: true })
        writeFileSync(join(target, 'build', 'bin', 'ffmpeg.exe'), 'FFMPEG')
      }
    })

    // The Dart guards the download with `Platform.isWindows`; this suite runs
    // on Windows, and on any other platform the guard is the behaviour under
    // test rather than the download.
    if (process.platform !== 'win32') return

    const path = await service.getFFmpegPath()
    expect(requested).toBe(FFMPEG_DOWNLOAD_URL)
    expect(path).toBe(join(supportDir, 'ffmpeg.exe'))
    expect(readFileSync(path, 'utf8')).toBe('FFMPEG')
    // The archive and its extraction directory are both cleaned up.
    expect(existsSync(extracted[0]!.zip)).toBe(false)
    expect(existsSync(extracted[0]!.target)).toBe(false)
  })

  it('cleans up the archive when the download itself fails', async () => {
    if (process.platform !== 'win32') return
    const { execFileImpl } = recordingExec(() => {
      throw new Error('spawn ffmpeg ENOENT')
    })
    const fetchImpl = (async () =>
      new Response('nope', { status: 503 })) as unknown as typeof fetch
    const service = new FfmpegService({ supportDir, workDir, execFileImpl, fetchImpl })
    await expect(service.getFFmpegPath()).rejects.toThrow(
      'FFmpeg download failed with HTTP 503.'
    )
    expect(existsSync(join(workDir, 'ffmpeg_temp.zip'))).toBe(false)
  })

  it('reports the documented message when discovery and download both fail', async () => {
    const { execFileImpl } = recordingExec(() => {
      throw new Error('spawn ffmpeg ENOENT')
    })
    const fetchImpl = (async () =>
      new Response(new Uint8Array([1]), { status: 200 })) as unknown as typeof fetch
    const service = new FfmpegService({
      supportDir,
      workDir,
      execFileImpl,
      fetchImpl,
      // An archive that contains no ffmpeg.exe.
      extractZipImpl: async (_zip, target) => {
        mkdirSync(join(target, 'empty'), { recursive: true })
      }
    })
    await expect(service.getFFmpegPath()).rejects.toThrow(
      'FFmpeg is not installed or available. Auto-download failed.'
    )
  })
})

// ══════════════════════════════════════════════════════════
// The FFmpeg download's Expand-Archive, in real Windows PowerShell
// ══════════════════════════════════════════════════════════

/**
 * Started from a PowerShell 7 terminal, the app hands Windows PowerShell a
 * `PSModulePath` with PowerShell 7's folders first, and 5.1 then autoloads a
 * `Microsoft.PowerShell.Archive` that cannot run on .NET Framework: a
 * non-terminating error, nothing extracted, exit code 0. These tests put a
 * stand-in for that module first on the path and run the real `powershell`.
 */
describe.runIf(process.platform === 'win32')('expandArchiveArgs in Windows PowerShell', () => {
  // A Vitest worker's environment is a plain copy whose keys may be upper-cased
  // (`PSMODULEPATH`), so the variable is found and replaced whatever its case:
  // a second spelling beside it leaves Windows to pick either.
  const isModulePathKey = (key: string): boolean => key.toLowerCase() === 'psmodulepath'

  function shadowedModulePath(): string {
    const modules = join(root, 'pwsh7-modules')
    const dir = join(modules, 'Microsoft.PowerShell.Archive')
    mkdirSync(dir, { recursive: true })
    writeFileSync(
      join(dir, 'Microsoft.PowerShell.Archive.psm1'),
      'function Expand-Archive { param($LiteralPath, $DestinationPath, [switch]$Force) ' +
        "Write-Error 'the shadowing Expand-Archive ran' }\nExport-ModuleMember -Function Expand-Archive\n"
    )
    const inherited = Object.entries(process.env).find(([key]) => isModulePathKey(key))?.[1] ?? ''
    return `${modules};${inherited}`
  }

  function powershell(args: string[], psModulePath: string): Promise<{ code: number; stderr: string }> {
    const env: NodeJS.ProcessEnv = {}
    for (const [key, value] of Object.entries(process.env)) {
      if (!isModulePathKey(key)) env[key] = value
    }
    env['PSModulePath'] = psModulePath
    return new Promise((resolvePromise) => {
      execFile('powershell', args, { env }, (error, _stdout, stderr) => {
        const code = error === null ? 0 : typeof error.code === 'number' ? error.code : 1
        resolvePromise({ code, stderr })
      })
    })
  }

  function goodArchive(): string {
    const zip = join(workDir, 'good.zip')
    writeFileSync(zip, makeZip([{ name: 'Release/ffmpeg.exe', data: 'FFMPEG' }]))
    return zip
  }

  it('is a real trap: a bare Expand-Archive under that path extracts nothing and exits 0', async () => {
    const target = join(root, 'bare')
    mkdirSync(target)
    const result = await powershell(
      ['-NoProfile', '-Command', `Expand-Archive -LiteralPath '${goodArchive()}' -DestinationPath '${target}' -Force`],
      shadowedModulePath()
    )
    expect(result.code).toBe(0)
    expect(result.stderr).toContain('the shadowing Expand-Archive ran')
    expect(existsSync(join(target, 'Release', 'ffmpeg.exe'))).toBe(false)
  }, 30_000)

  it('extracts with the module beside this PowerShell even when another comes first', async () => {
    const target = join(root, 'extracted')
    const result = await powershell(expandArchiveArgs(goodArchive(), target), shadowedModulePath())
    expect(result).toEqual({ code: 0, stderr: '' })
    expect(readFileSync(join(target, 'Release', 'ffmpeg.exe'), 'utf8')).toBe('FFMPEG')
  }, 30_000)

  it('exits non-zero with the reason on stderr for a corrupt archive', async () => {
    const zip = join(workDir, 'corrupt.zip')
    writeFileSync(zip, 'this is not a zip archive')
    const target = join(root, 'corrupt')
    const result = await powershell(expandArchiveArgs(zip, target), shadowedModulePath())
    expect(result.code).not.toBe(0)
    // PowerShell's words are localised, so only their presence is checked.
    expect(result.stderr.trim().length).toBeGreaterThan(0)
    expect(result.stderr).not.toContain('the shadowing Expand-Archive ran')
  }, 30_000)
})
