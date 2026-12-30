import { spawn, type ChildProcess, type SpawnOptions } from 'node:child_process'
import { isAbsolute, join } from 'node:path'
import type { ChildEnvironment } from './child-env'
import { ProcessArgumentError } from './errors'
import type { ExecutableRef } from './executable'

/**
 * Starting an external program (decision 6). Never a shell.
 *
 * - An `.exe` is spawned directly.
 * - A `.cmd` / `.bat` shim is run by the absolute `%SystemRoot%\System32\cmd.exe` with verbatim
 *   arguments: `/d /s /v:off /c ""<shim>" <arg> <arg> …"`. Node refuses to spawn a batch file
 *   itself unless a shell is requested, and `cmd.exe` re-parses the line it is given, so every argument
 *   is checked first. One that holds a control character or a shell metacharacter is refused
 *   with {@link ProcessArgumentError}, never escaped; one that holds a space is wrapped in plain
 *   quotes, inside which the remaining characters are literal.
 *
 * The same check applies to an `.exe`'s arguments, although `CreateProcess` would carry them
 * safely, so that an argument list that works for a CLI's native build also works for its npm
 * `.cmd` shim: an adapter cannot pass a test against one and break on the other.
 *
 * Prompt, system and conversation text never travel in argv (stdin, a temp file or a protocol
 * message carries them), so the rule costs a caller nothing.
 */

/** The characters `cmd.exe` gives a meaning to, refused in every argument. */
export const FORBIDDEN_ARGUMENT_CHARACTERS: readonly string[] = [
  '"',
  '%',
  '^',
  '&',
  '|',
  '<',
  '>',
  '!',
  '(',
  ')',
  '`',
  ';'
]

/**
 * The executable path is always quoted on the `cmd.exe` line, and inside quotes `cmd` does not
 * treat parentheses specially, so `C:\Program Files (x86)\…` is allowed there (
 * *Console window*). Everything else stays refused, `%` above all: it expands even in quotes.
 */
const FORBIDDEN_IN_EXECUTABLE_PATH = FORBIDDEN_ARGUMENT_CHARACTERS.filter(
  (character) => character !== '(' && character !== ')'
)

// eslint-disable-next-line no-control-regex -- the point is to find control characters
const CONTROL_CHARACTER = /[\u0000-\u001f\u007f]/

function describeCharacter(character: string): string {
  return CONTROL_CHARACTER.test(character)
    ? `control character U+${character.charCodeAt(0).toString(16).padStart(4, '0').toUpperCase()}`
    : `"${character}"`
}

function findForbidden(value: string, forbidden: readonly string[]): string | null {
  for (const character of value) {
    if (CONTROL_CHARACTER.test(character) || forbidden.includes(character)) return character
  }
  return null
}

/**
 * Throws {@link ProcessArgumentError} when an argument holds a control character or a shell
 * metacharacter. The message names the argument's position and the character, never its text.
 */
export function assertSafeArguments(args: readonly string[]): void {
  args.forEach((arg, index) => {
    const bad = findForbidden(arg, FORBIDDEN_ARGUMENT_CHARACTERS)
    if (bad !== null) {
      throw new ProcessArgumentError(
        `Refusing to start the program: argument ${index + 1} contains ${describeCharacter(bad)}, which is not allowed.`
      )
    }
  })
}

/**
 * Throws {@link ProcessArgumentError} for a path the launcher will not start. A `.cmd` path is
 * re-parsed by `cmd.exe` and by the shim itself, so it gets the metacharacter check; an `.exe`
 * path goes to `CreateProcess` alone, where only a quote or a control character could break it
 * (a profile folder such as `C:\Users\Tom&Jerry` is a legal place for one).
 */
export function assertSafeExecutablePath(path: string, kind: ExecutableRef['kind'] = 'cmd'): void {
  if (!isAbsolute(path)) {
    throw new ProcessArgumentError('Refusing to start the program: its path is not absolute.')
  }
  const bad = findForbidden(path, kind === 'exe' ? ['"'] : FORBIDDEN_IN_EXECUTABLE_PATH)
  if (bad !== null) {
    throw new ProcessArgumentError(
      `Refusing to start the program: its path contains ${describeCharacter(bad)}, which is not allowed.`
    )
  }
}

/**
 * Wraps an argument holding whitespace in quotes. The program behind the shim splits its line by
 * the `CommandLineToArgvW` rules, where backslashes before a quote escape it, so a trailing run is
 * doubled; no other run can precede a quote, because a quote is refused.
 */
export function quoteForCmd(value: string): string {
  return value.length === 0 || /\s/.test(value) ? `"${value.replace(/(\\+)$/, '$1$1')}"` : value
}

/**
 * The verbatim argument list for `cmd.exe` running a batch shim. Exported for the tests and for
 * the console-window launcher (`terminal.ts`).
 */
export function cmdShimArguments(shimPath: string, args: readonly string[]): string[] {
  assertSafeExecutablePath(shimPath)
  assertSafeArguments(args)
  const inner = [`"${shimPath}"`, ...args.map(quoteForCmd)].join(' ')
  return ['/d', '/s', '/v:off', '/c', `"${inner}"`]
}

/** The absolute `cmd.exe`, from `SystemRoot` and never from `ComSpec` or `PATH`. */
export function systemCmdPath(env: Readonly<Record<string, string | undefined>>): string {
  const root = env['SystemRoot'] ?? env['SYSTEMROOT'] ?? env['windir'] ?? 'C:\\Windows'
  const path = join(root, 'System32', 'cmd.exe')
  if (!isAbsolute(path)) {
    throw new ProcessArgumentError('Refusing to start the program: SystemRoot is not absolute.')
  }
  return path
}

export type SpawnFunction = (
  file: string,
  args: readonly string[],
  options: SpawnOptions
) => ChildProcess

export const defaultSpawn: SpawnFunction = (file, args, options) => spawn(file, args, options)

export interface LaunchOptions {
  /** The child's working directory. Required, so a child never inherits MAIN's. */
  cwd: string
  /** From `buildChildEnvironment`; `process.env` cannot be passed. */
  env: ChildEnvironment
  /** Standard handles. Defaults to three pipes. */
  stdio?: SpawnOptions['stdio']
  spawnImpl?: SpawnFunction
}

/**
 * Starts `executable` with `args`: hidden window, no shell, the given environment. Spawn
 * failures (a missing file) arrive as the child's `error` event, as with `spawn` itself.
 */
export function launchProcess(
  executable: ExecutableRef,
  args: readonly string[],
  options: LaunchOptions
): ChildProcess {
  assertAbsoluteCwd(options.cwd)
  assertSafeExecutablePath(executable.path, executable.kind)
  assertSafeArguments(args)
  return spawnProgram(executable, args, options)
}

function assertAbsoluteCwd(cwd: string): void {
  if (!isAbsolute(cwd)) {
    throw new ProcessArgumentError('Refusing to start the program: its working directory is not absolute.')
  }
}

function spawnProgram(
  executable: ExecutableRef,
  args: readonly string[],
  options: LaunchOptions
): ChildProcess {
  const spawnImpl = options.spawnImpl ?? defaultSpawn
  const base: SpawnOptions = {
    cwd: options.cwd,
    env: { ...options.env },
    stdio: options.stdio ?? ['pipe', 'pipe', 'pipe'],
    shell: false,
    windowsHide: true,
    detached: false
  }

  if (executable.kind === 'cmd') {
    return spawnImpl(systemCmdPath(options.env), cmdShimArguments(executable.path, args), {
      ...base,
      windowsVerbatimArguments: true
    })
  }
  return spawnImpl(executable.path, args, base)
}
