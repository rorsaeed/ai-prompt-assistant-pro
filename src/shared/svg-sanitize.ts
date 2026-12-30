/**
 * Makes model-generated SVG safe to render, copy, save and hand to the system
 * browser.
 *
 * The Flutter original interpolates `${widget.svgContent}` straight into a
 * WebView2 document body with no sanitisation at all,
 * and flags the resulting
 * XSS/SSRF surface as `NEEDS-HUMAN-DECISION` (H1). this app resolves
 * it: *"Render untrusted SVG safely and preserve the source app's supported
 * feature set."*
 *
 * "Supported feature set" is what bounds the strictness. `SvgGenerationService`'s
 * own system prompt asks the model for a **self-contained** SVG with **no
 * external references**, styled with inline attributes and — in Animated mode —
 * CSS `@keyframes` inside a `<style>` block.
 * Everything in that contract survives here untouched: `<style>`, keyframes,
 * gradients, filters, masks, patterns, clip paths, SMIL. What is removed is
 * strictly what the contract already excludes and what only an attacker wants:
 * script, event handlers, and references that leave the document.
 *
 * This runs in MAIN, at the end of `generateSvg`, so the sanitised string is the
 * only one that ever exists in the app — the preview, the clipboard, the saved
 * `.svg`, every export and the browser preview all agree. The renderer's
 * sandboxed preview frame carries its own CSP on top; this is the primary
 * defence, that one is depth.
 */

/** Elements dropped wholesale, with their subtree. */
const FORBIDDEN_ELEMENTS: ReadonlySet<string> = new Set([
  'script',
  // `flutter_svg` does not render `foreignObject` at all, so
  // dropping it moves the port *towards* the original rather than away from it —
  // and it is the one SVG element that can host arbitrary HTML.
  'foreignobject',
  'iframe',
  'embed',
  'object',
  'audio',
  'video',
  'link',
  'base',
  'meta',
  // SMIL's scripting hook.
  'handler'
])

/** Attributes carrying a URL, checked against {@link isSafeUrl}. */
const URL_ATTRIBUTES: ReadonlySet<string> = new Set([
  'href',
  'xlink:href',
  'src',
  'xlink:role',
  'xlink:arcrole',
  'formaction',
  'action',
  'poster',
  'data',
  'codebase',
  'background',
  'ping'
])

/**
 * A reference that stays inside the document (`#gradientId`) or carries its own
 * bytes (`data:image/...`). Anything else — `http:`, `file:`, protocol-relative,
 * `javascript:` — is a way out of the sandbox and is dropped.
 */
export function isSafeUrl(raw: string): boolean {
  const value = stripIgnorable(decodeEntities(raw)).toLowerCase()
  if (value.length === 0) return true
  if (value.startsWith('#')) return true
  // Only inline images; `data:text/html` and `data:image/svg+xml` both re-open
  // the hole this function exists to close.
  if (/^data:image\/(png|jpeg|jpg|gif|webp|bmp);base64,/.test(value)) return true
  return false
}

/**
 * Drops the characters a URL parser ignores. Whitespace and C0 controls can be
 * spliced into a scheme to hide it — `java<TAB>script:` reaches the handler as
 * `javascript:` — so they are removed before the prefix checks above run.
 */
function stripIgnorable(input: string): string {
  let out = ''
  for (const ch of input) {
    const code = ch.codePointAt(0) ?? 0
    if (code <= 0x20 || code === 0x7f) continue
    out += ch
  }
  return out
}

/**
 * Decodes the numeric and named entities an attacker uses to hide a scheme
 * (`&#106;avascript:`), so the checks above see the string the parser will.
 */
function decodeEntities(input: string): string {
  return input
    .replace(/&#x([0-9a-f]+);?/gi, (_m, hex: string) =>
      String.fromCodePoint(Number.parseInt(hex, 16))
    )
    .replace(/&#(\d+);?/g, (_m, dec: string) => String.fromCodePoint(Number.parseInt(dec, 10)))
    .replace(/&(amp|lt|gt|quot|apos|colon|tab|newline);/gi, (_m, name: string) => {
      switch (name.toLowerCase()) {
        case 'amp':
          return '&'
        case 'lt':
          return '<'
        case 'gt':
          return '>'
        case 'quot':
          return '"'
        case 'apos':
          return "'"
        case 'colon':
          return ':'
        default:
          return ''
      }
    })
}

/**
 * Strips `@import` and every external `url(...)` from CSS text, whether it came
 * from a `<style>` block or a `style="…"` attribute. Model-authored animations
 * never need either; a tracking pixel or a remote font does.
 */
export function sanitizeCss(css: string): string {
  return css
    .replace(/@import[^;]*;?/gi, '')
    .replace(/expression\s*\(/gi, 'void(')
    .replace(/url\(\s*(['"]?)([^)'"]*)\1\s*\)/gi, (match, _quote: string, url: string) =>
      isSafeUrl(url) ? match : 'none'
    )
    // `<style>` content is parsed as CDATA, so a literal `</style>` inside it
    // would end the element early and let the rest be parsed as markup.
    .replace(/<\/(style)/gi, '<\\/$1')
}

interface Tag {
  kind: 'tag'
  /** Lower-cased **qualified** element name, e.g. `s:script`. */
  name: string
  /** Lower-cased **local** name with any namespace prefix removed. */
  localName: string
  /** The element name as written — SVG is case-sensitive. */
  rawName: string
  raw: string
  closing: boolean
  selfClosing: boolean
  end: number
}

/** A `<` that begins no tag at all — ordinary text such as `a < b`. */
interface NotATag {
  kind: 'text'
}

/**
 * A `<` that opens something tag-shaped which never closes, because a quote
 * opened inside it and ran to the end of the input.
 *
 * This case must fail **closed**. Emitting the bare `<` and resuming meant the
 * remainder of the tag — `onload=alert(1)` and all — was copied through as text
 * on the next iteration, which defeated the whole sanitiser for the cost of one
 * unbalanced quote. `end` is the smallest span that certainly contains the
 * malformed construct, so a stray quote costs one element rather than the rest
 * of the document.
 */
interface UnterminatedTag {
  kind: 'unterminated'
  end: number
}

type TagRead = Tag | NotATag | UnterminatedTag

/** Reads one `<…>` starting at `start`. */
function readTag(input: string, start: number): TagRead {
  if (input[start] !== '<') return { kind: 'text' }
  let index = start + 1
  const closing = input[index] === '/'
  if (closing) index += 1
  const nameStart = index
  while (index < input.length && /[^\s/>]/.test(input[index] ?? '')) index += 1
  // SVG element names are **case-sensitive** — `linearGradient`,
  // `feGaussianBlur`, `clipPath`, `animateTransform`. The original spelling is
  // what gets re-emitted; the lower-cased copy is only for the lookups below.
  const rawName = input.slice(nameStart, index)
  const name = rawName.toLowerCase()
  if (name.length === 0) return { kind: 'text' }

  // Walk to the closing `>`, respecting quoted attribute values so a `>` inside
  // one does not end the tag early.
  let quote: string | null = null
  while (index < input.length) {
    const ch = input[index] as string
    if (quote !== null) {
      if (ch === quote) quote = null
    } else if (ch === '"' || ch === "'") {
      quote = ch
    } else if (ch === '>') {
      break
    }
    index += 1
  }
  if (index >= input.length) {
    // The quote-aware scan ran off the end. Fall back to the first raw `>`,
    // which bounds the damage to this one construct; failing that, drop the
    // rest of the input.
    const raw = input.indexOf('>', start)
    return { kind: 'unterminated', end: raw < 0 ? input.length : raw + 1 }
  }
  const raw = input.slice(start, index + 1)
  return {
    kind: 'tag',
    name,
    localName: localPart(name),
    rawName,
    raw,
    closing,
    selfClosing: /\/\s*>$/.test(raw),
    end: index + 1
  }
}

/**
 * The part of a qualified name after its namespace prefix.
 *
 * Every allow/deny lookup goes through this. `<s:script>` bound to the SVG
 * namespace *is* a script element to an XML parser — which is exactly what a
 * browser uses on a saved `.svg` — so matching only the unprefixed spelling let
 * it through.
 */
function localPart(lowerName: string): string {
  const colon = lowerName.lastIndexOf(':')
  return colon < 0 ? lowerName : lowerName.slice(colon + 1)
}

/** Rewrites one start tag, dropping every attribute that is not allowed. */
function sanitizeStartTag(tag: Tag): string {
  const inner = tag.raw.slice(1 + tag.rawName.length, tag.selfClosing ? -2 : -1)
  const attributes: string[] = []

  const pattern = /([^\s=/][^\s=]*)\s*(?:=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g
  let match: RegExpExecArray | null
  while ((match = pattern.exec(inner)) !== null) {
    const name = match[1] ?? ''
    const lower = name.toLowerCase()
    // A prefix is only a label: the document chooses what it binds to, so
    // `xl:href` under `xmlns:xl="…/1999/xlink"` is an `href`. Both spellings
    // are checked against every list below.
    const local = localPart(lower)
    const quoted = match[2] ?? match[3]
    const value = match[2] ?? match[3] ?? match[4] ?? ''

    // Every `on*` handler. CSP blocks inline handlers in the preview frame too,
    // but the saved `.svg` and the browser preview have no CSP behind them.
    if (lower.startsWith('on') || local.startsWith('on')) continue
    if ((URL_ATTRIBUTES.has(lower) || URL_ATTRIBUTES.has(local)) && !isSafeUrl(value)) continue
    if (local === 'style') {
      const cleaned = sanitizeCss(value)
      attributes.push(`${name}="${escapeAttribute(cleaned)}"`)
      continue
    }
    // A scheme hiding anywhere else — `values="javascript:…"` on `<animate>`,
    // `begin="…"`, a stray `xlink:href` variant this list has not enumerated.
    // Normalised exactly as `isSafeUrl` normalises, so `java<TAB>script:` is
    // caught here too rather than only in the enumerated attributes.
    if (/javascript:/i.test(stripIgnorable(decodeEntities(value)))) continue

    if (quoted === undefined && match[4] === undefined) {
      attributes.push(name)
    } else {
      attributes.push(`${name}="${escapeAttribute(value)}"`)
    }
  }

  const body = attributes.length === 0 ? '' : ` ${attributes.join(' ')}`
  return `<${tag.rawName}${body}${tag.selfClosing ? '/>' : '>'}`
}

function escapeAttribute(value: string): string {
  return value.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;')
}

/**
 * Returns the SVG with script, event handlers, external references and the
 * elements listed above removed. Everything else — including `<style>` blocks,
 * `@keyframes`, SMIL and inline `data:` images — is preserved byte-for-byte.
 */
export function sanitizeSvg(source: string): string {
  let out = ''
  let index = 0
  /** Non-null while inside an element whose whole subtree is being dropped. */
  let skipping: { name: string; depth: number } | null = null
  /** Non-null while inside `<style>`, whose text needs its own pass. */
  let styleStart: number | null = null

  while (index < source.length) {
    const next = source.indexOf('<', index)
    if (next < 0) {
      if (skipping === null && styleStart === null) out += source.slice(index)
      break
    }

    if (skipping === null && styleStart === null) out += source.slice(index, next)

    // Comments and CDATA are copied through verbatim; neither can execute, and
    // a naive tag reader would otherwise mis-parse the markup inside them.
    if (source.startsWith('<!--', next)) {
      const close = source.indexOf('-->', next + 4)
      const end = close < 0 ? source.length : close + 3
      if (skipping === null && styleStart === null) out += source.slice(next, end)
      index = end
      continue
    }
    if (source.startsWith('<![CDATA[', next)) {
      const close = source.indexOf(']]>', next + 9)
      const end = close < 0 ? source.length : close + 3
      if (skipping === null && styleStart === null) out += source.slice(next, end)
      index = end
      continue
    }
    if (source.startsWith('<?', next) || source.startsWith('<!', next)) {
      const close = source.indexOf('>', next)
      const end = close < 0 ? source.length : close + 1
      if (skipping === null && styleStart === null) out += source.slice(next, end)
      index = end
      continue
    }

    const tag = readTag(source, next)
    if (tag.kind === 'text') {
      // A `<` that opens nothing. Escaped rather than copied, so it can never
      // combine with later input to form a tag a re-parse would honour.
      if (skipping === null && styleStart === null) out += '&lt;'
      index = next + 1
      continue
    }
    if (tag.kind === 'unterminated') {
      // Dropped entirely — see {@link UnterminatedTag}.
      index = tag.end
      continue
    }

    if (skipping !== null) {
      if (tag.name === skipping.name) {
        if (tag.closing) {
          skipping.depth -= 1
          if (skipping.depth === 0) skipping = null
        } else if (!tag.selfClosing) {
          skipping.depth += 1
        }
      }
      index = tag.end
      continue
    }

    if (styleStart !== null) {
      if (tag.closing && tag.localName === 'style') {
        out += sanitizeCss(source.slice(styleStart, next))
        out += `</${tag.rawName}>`
        styleStart = null
      }
      // Anything else inside `<style>` is CSS text, already covered by the
      // slice above; nothing is emitted here.
      index = tag.end
      continue
    }

    if (FORBIDDEN_ELEMENTS.has(tag.localName)) {
      if (!tag.closing && !tag.selfClosing) skipping = { name: tag.name, depth: 1 }
      index = tag.end
      continue
    }

    if (tag.closing) {
      out += `</${tag.rawName}>`
      index = tag.end
      continue
    }

    out += sanitizeStartTag(tag)
    if (tag.localName === 'style' && !tag.selfClosing) styleStart = tag.end
    index = tag.end
  }

  if (styleStart !== null) out += sanitizeCss(source.slice(styleStart))
  return out
}
