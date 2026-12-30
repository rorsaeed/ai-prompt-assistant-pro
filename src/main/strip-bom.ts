/**
 * Drop a leading UTF-8 byte-order mark.
 *
 * What `utf8.decode` does and `readFile(file, 'utf8')` does not. Only the first
 * one, and only at offset 0 — a U+FEFF anywhere else is ZERO WIDTH NO-BREAK
 * SPACE and Dart keeps it too.
 *
 * Every JSON file this app reads was written by *something*: an older Flutter
 * build, a user editing `config.json` in Notepad, a PowerShell 5.1 script whose
 * `Set-Content`/`Out-File` emit a BOM by default. Dart's
 * `File.readAsString` swallows the mark; Node's does not, so `JSON.parse`
 * throws on `<U+FEFF>{…}` and every one of this app's readers has a `catch` that
 * answers "empty" or "defaults". Every file read through here so that
 * failure mode is unreachable.
 */
export function stripBom(text: string): string {
  return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text
}
