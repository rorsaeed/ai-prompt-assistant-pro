/**
 * The errors the process layer raises.
 *
 * Every message is templated: it names the rule that was broken and, where useful, a position
 * or a variable name, never the text of an argument, a protocol line or a child's output. Those
 * can carry a prompt, a path inside the user's profile or a credential (decision 6).
 */

/** An argument, an executable path or a working directory the launcher refuses to pass on. */
export class ProcessArgumentError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ProcessArgumentError'
  }
}

/** A child's protocol stream broke a framing rule (for example a line over the size cap). */
export class ProtocolError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ProtocolError'
  }
}

/** A caller asked the environment builder to pass a variable the deny rule forbids. */
export class ChildEnvironmentError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ChildEnvironmentError'
  }
}
