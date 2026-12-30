/**
 * sRGB helpers for the design tokens.
 *
 * Every colour token is a concrete string the browser paints as-is: `#rrggbb`
 * when opaque, `rgba(r, g, b, a)` when translucent. These helpers parse,
 * build, mix and measure such strings without a CSS engine, so the resolver,
 * the unit tests and any JavaScript consumer work with the numbers the page
 * actually paints.
 */

export interface Rgba {
  readonly r: number
  readonly g: number
  readonly b: number
  /** 0 – 1. */
  readonly a: number
}

/** A fully transparent colour, used where a design switches a wash off. */
export const TRANSPARENT = 'rgba(0, 0, 0, 0)'

const HEX_PATTERN = /^#([0-9a-f]{6})$/
const RGBA_PATTERN = /^rgba\((\d{1,3}), (\d{1,3}), (\d{1,3}), (0|1|0\.\d{1,3})\)$/

/** True for the two forms a colour token may take. */
export function isPaintableColor(value: string): boolean {
  if (HEX_PATTERN.test(value)) return true
  const match = RGBA_PATTERN.exec(value)
  if (!match) return false
  return [match[1], match[2], match[3]].every((channel) => Number(channel) <= 255)
}

export function parseColor(value: string): Rgba {
  const hex = HEX_PATTERN.exec(value)
  if (hex?.[1] !== undefined) {
    const n = Number.parseInt(hex[1], 16)
    return { r: (n >> 16) & 0xff, g: (n >> 8) & 0xff, b: n & 0xff, a: 1 }
  }
  const rgba = RGBA_PATTERN.exec(value)
  if (rgba && isPaintableColor(value)) {
    return { r: Number(rgba[1]), g: Number(rgba[2]), b: Number(rgba[3]), a: Number(rgba[4]) }
  }
  throw new Error(`Not a token colour (#rrggbb or rgba(r, g, b, a)): ${value}`)
}

function channel(value: number): number {
  return Math.min(255, Math.max(0, Math.round(value)))
}

function hexByte(value: number): string {
  return channel(value).toString(16).padStart(2, '0')
}

/** `#rrggbb` when opaque, otherwise `rgba(r, g, b, a)` with at most three decimals. */
export function formatColor(color: Rgba): string {
  const alpha = Number(Math.min(1, Math.max(0, color.a)).toFixed(3))
  if (alpha === 1) return `#${hexByte(color.r)}${hexByte(color.g)}${hexByte(color.b)}`
  return `rgba(${channel(color.r)}, ${channel(color.g)}, ${channel(color.b)}, ${alpha})`
}

/** The same colour channels at `alpha` (0 – 1). */
export function setAlpha(color: string, alpha: number): string {
  const { r, g, b } = parseColor(color)
  return formatColor({ r, g, b, a: alpha })
}

/**
 * `weight` of `a` plus `1 - weight` of `b`, mixed per channel in sRGB and
 * rounded to 8 bits. Both inputs must be opaque.
 */
export function mixSrgb(a: string, b: string, weight: number): string {
  const x = parseColor(a)
  const y = parseColor(b)
  if (x.a !== 1 || y.a !== 1) throw new Error(`mixSrgb needs opaque colours: ${a}, ${b}`)
  return formatColor({
    r: x.r * weight + y.r * (1 - weight),
    g: x.g * weight + y.g * (1 - weight),
    b: x.b * weight + y.b * (1 - weight),
    a: 1
  })
}

/** Paints `top` (possibly translucent) over an opaque `backdrop`. */
export function compositeOver(top: string, backdrop: string): string {
  const t = parseColor(top)
  const b = parseColor(backdrop)
  if (b.a !== 1) throw new Error(`compositeOver needs an opaque backdrop: ${backdrop}`)
  return formatColor({
    r: t.r * t.a + b.r * (1 - t.a),
    g: t.g * t.a + b.g * (1 - t.a),
    b: t.b * t.a + b.b * (1 - t.a),
    a: 1
  })
}

function linear(value: number): number {
  const c = value / 255
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
}

/** WCAG 2.x relative luminance of an opaque colour. */
export function relativeLuminance(color: string): number {
  const { r, g, b, a } = parseColor(color)
  if (a !== 1) throw new Error(`relativeLuminance needs an opaque colour: ${color}`)
  return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
}

/**
 * WCAG 2.x contrast ratio of `foreground` on `background`. A translucent
 * foreground is first painted over the background; the background must be
 * opaque (composite it over its own backdrop first).
 */
export function contrastRatio(foreground: string, background: string): number {
  const fg = relativeLuminance(compositeOver(foreground, background))
  const bg = relativeLuminance(background)
  return (Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05)
}
