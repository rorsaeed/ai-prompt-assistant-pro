

import { join } from 'node:path'
import { runAndCapture } from './capture'
import type { ChildEnvironment } from './child-env'

/* ---------------------------------------------------------------- the end */

/** One running process, as {@link listProcesses} reports it. */
export interface ProcessEntry {
  readonly pid: number
  readonly parent: number
  /** When it was created, on a scale of its own; 0 when Windows does not say. */
  readonly created: number
  /** The program it runs, or null when Windows does not say. */
  readonly path: string | null
}

const LIST_TIMEOUT_MS = 10_000

/** Read from stdin, so nothing of it is an argument. */
const LIST_SCRIPT = [
  '[Console]::OutputEncoding = [Text.Encoding]::UTF8',
  'Get-CimInstance -ClassName Win32_Process -Property ProcessId,ParentProcessId,CreationDate,ExecutablePath |' +
    " ForEach-Object { '{0}|{1}|{2}|{3}' -f $_.ProcessId, $_.ParentProcessId," +
    ' $(if ($_.CreationDate) { $_.CreationDate.Ticks } else { 0 }), $_.ExecutablePath }',
  ''
].join('\r\n')

/** The lines a script printed; [] when it could not be run. */
async function powershellLines(script: string, env: ChildEnvironment): Promise<string[]> {
  const root = env['SystemRoot'] ?? env['windir'] ?? 'C:\\Windows'
  const powershell = join(root, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe')
  try {
    const { stdout } = await runAndCapture(
      { path: powershell, kind: 'exe' },
      ['-NoProfile', '-NonInteractive', '-Command', '-'],
      { cwd: root, env, timeoutMs: LIST_TIMEOUT_MS, maxOutputBytes: 4 * 1024 * 1024, stdin: script }
    )
    return stdout.split(/\r?\n/)
  } catch {
    return []
  }
}

/** Every process on the machine; [] when they could not be listed. */
export async function listProcesses(env: ChildEnvironment): Promise<ProcessEntry[]> {
  return (await powershellLines(LIST_SCRIPT, env)).flatMap((line) => {
    const match = /^(\d+)\|(\d+)\|(\d+)\|(.*)$/.exec(line)
    if (match === null) return []
    const path = match[4] ?? ''
    return [
      { pid: Number(match[1]), parent: Number(match[2]), created: Number(match[3]), path: path === '' ? null : path }
    ]
  })
}
