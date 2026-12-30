import { createContext, useContext, useId, type SVGProps } from 'react'
import type { LucideIcon } from 'lucide-react'
import type { DesignStyle } from '@shared/config'
import { useDesign } from '../../theme/design'

/**
 * The factory behind every exported icon (the measurements).
 *
 * An icon names one glyph, the same in every design: a `lucide-react` icon, a
 * solid variant of one, or the single glyph this app draws itself (the checked box). What
 * still follows the design is density only, as the design's static tokens do: the default
 * box, the stroke rule and the magic gradient, a Workbench colour role. The files that import
 * an icon never need to know which design is on.
 */

/** Props every icon accepts: an SVG's own attributes plus a pixel box and the magic hook. */
export type IconProps = SVGProps<SVGSVGElement> & {
  /** Width and height in pixels. Omitted, the design's default optical size applies. */
  size?: number
  /**
   * Draw the stroke with the magic gradient (Workbench's prompt-rewriting controls). A no-op
   * in Signal, whose rewriting controls are coloured by the caller.
   */
  magic?: boolean
  /**
   * `false` keeps a horizontal glyph unmirrored under right-to-left, for a call site where it
   * is true geometry (the storyboard time axis, a physical scroll direction).
   */
  mirror?: boolean
}

export type IconComponent = (props: IconProps) => React.JSX.Element

/** The one glyph this app draws itself. */
export const APP_GLYPH = 'app:square-check'

type Solid = { readonly glyph: LucideIcon; readonly solid: true }
type AppRef = { readonly app: typeof APP_GLYPH }

/** Where an icon's glyph comes from. */
export type GlyphRef = LucideIcon | Solid | AppRef

export interface DesignIconSpec {
  /** The glyph, identical in every design. */
  readonly glyph: GlyphRef
  /** The glyph's meaning is horizontal, so it mirrors under right-to-left (spec §2). */
  readonly flip?: boolean
  /** A stroke this glyph always takes in a design (caption glyphs, the Send arrow). */
  readonly stroke?: Partial<Record<DesignStyle, number>>
}

/**
 * Per-design icon metrics. JavaScript reads them (the default box and the stroke rule), so
 * they live here as data rather than in a CSS variant (Fixed decision 8).
 */
export const ICON_METRICS: Record<
  DesignStyle,
  { readonly defaultSize: number; readonly strokeFor: (size: number) => number }
> = {
  // Signal: 1.75 by default; at most 12 px -> 2; 20 px -> 1.6; 28 px and up -> 1.4.
  signal: {
    defaultSize: 16,
    strokeFor: (size) => (size <= 12 ? 2 : size >= 28 ? 1.4 : size >= 20 ? 1.6 : 1.75)
  },
  // Workbench: 1.75 by default; its 10-12 px badge and remove glyphs -> 2.5; 28 px and up -> 1.5.
  workbench: {
    defaultSize: 18,
    strokeFor: (size) => (size <= 12 ? 2.5 : size >= 28 ? 1.5 : 1.75)
  }
}

const MagicIconContext = createContext(false)

/**
 * A knockout mask's luminance: the first keeps the glyph, the second cuts it away. They are
 * mask values, never painted on screen, so no colour token applies to them.
 */
const [MASK_KEEP, MASK_CUT] = ['white', 'black'] as const

/**
 * Turns on the magic hook for every icon inside it, for a control that receives its icon as
 * an element it did not create. An icon's own `magic` prop still wins when it is set.
 */
export function MagicIconScope({
  enabled = true,
  children
}: {
  enabled?: boolean
  children: React.ReactNode
}): React.JSX.Element {
  return <MagicIconContext.Provider value={enabled}>{children}</MagicIconContext.Provider>
}

function isSolid(ref: GlyphRef): ref is Solid {
  return typeof ref === 'object' && 'solid' in ref
}

function isAppRef(ref: GlyphRef): ref is AppRef {
  return typeof ref === 'object' && 'app' in ref
}

function lucideName(icon: LucideIcon): string {
  return icon.displayName ?? 'Lucide'
}

/**
 * The label `data-glyph` carries, in the vocabulary of the spec's table: a lucide icon as
 * `lucide:Name`, a solid variant as `<kebab-name>-solid`, the app glyph as `app:<name>`.
 */
export function glyphLabel(ref: GlyphRef): string {
  if (isAppRef(ref)) return ref.app
  if (isSolid(ref)) {
    return `${lucideName(ref.glyph)
      .replace(/([a-z0-9])([A-Z])/g, '$1-$2')
      .toLowerCase()}-solid`
  }
  return `lucide:${lucideName(ref)}`
}

function magicDefs(id: string): React.JSX.Element {
  return (
    <defs>
      <linearGradient id={id} gradientUnits="userSpaceOnUse" x1="2" y1="2" x2="22" y2="22">
        <stop offset="0" style={{ stopColor: 'var(--magic-start)' }} />
        <stop offset="1" style={{ stopColor: 'var(--magic-end)' }} />
      </linearGradient>
    </defs>
  )
}

/**
 * The checked box: lucide's SquareCheck geometry with the box filled in the caller's colour
 * and the tick cut out of it. The tick is a knockout rather than a painted stroke because
 * callers colour the box in any token, and no single tick colour reads on all of them; the
 * cut-out always shows the surface behind. Lucide has no filled checked box, and its outline
 * SquareCheck beside the outline Square would leave the checked state carried by a tick alone.
 */
function checkedBox(knockoutId: string): React.JSX.Element {
  return (
    <>
      <defs>
        <mask id={knockoutId} maskUnits="userSpaceOnUse" x="0" y="0" width="24" height="24">
          <rect width="24" height="24" fill={MASK_KEEP} stroke="none" />
          <path d="m9 12 2 2 4-4" fill="none" stroke={MASK_CUT} />
        </mask>
      </defs>
      <g mask={`url(#${knockoutId})`}>
        <rect width="18" height="18" x="3" y="3" rx="2" fill="currentColor" />
      </g>
    </>
  )
}

/** The design every icon inside an `IconDesignScope` takes its density from, whatever the app's design. */
const IconDesignContext = createContext<DesignStyle | null>(null)

/**
 * Pins every icon inside it to one design's metrics. For a document rather
 * than the app's chrome: the exported storyboard sheet draws an icon where a frame is
 * missing, and the same project has to export the same page whichever design the app is in.
 */
export function IconDesignScope({
  design,
  children
}: {
  design: DesignStyle
  children: React.ReactNode
}): React.JSX.Element {
  return <IconDesignContext.Provider value={design}>{children}</IconDesignContext.Provider>
}

export function designIcon(spec: DesignIconSpec): IconComponent {
  const label = glyphLabel(spec.glyph)
  const ref = spec.glyph

  return function Icon({ size, magic, mirror = true, className, strokeWidth, ...rest }: IconProps) {
    const activeDesign = useDesign()
    const design = useContext(IconDesignContext) ?? activeDesign
    const scopedMagic = useContext(MagicIconContext)
    const rawId = useId()
    const metrics = ICON_METRICS[design]
    const box = size ?? metrics.defaultSize
    const stroke = strokeWidth ?? spec.stroke?.[design] ?? metrics.strokeFor(box)
    const magicOn = design === 'workbench' && (magic ?? scopedMagic)
    const safeId = rawId.replace(/[^A-Za-z0-9_-]/g, '')
    const gradientId = `apa-magic-${safeId}`

    const common = {
      'aria-hidden': true as const,
      focusable: 'false' as const,
      'data-glyph': label,
      'data-icon-flip': spec.flip && mirror ? '' : undefined,
      className
    }
    const strokePaint = magicOn ? `url(#${gradientId})` : (rest.stroke ?? 'currentColor')
    const defs = magicOn ? magicDefs(gradientId) : null

    if (isAppRef(ref)) {
      return (
        <svg
          width={box}
          height={box}
          viewBox="0 0 24 24"
          fill="none"
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeLinejoin="round"
          {...common}
          {...rest}
          stroke={strokePaint}
        >
          {defs}
          {checkedBox(`apa-knockout-${safeId}`)}
        </svg>
      )
    }

    const solid = isSolid(ref)
    const Lucide: LucideIcon = solid ? ref.glyph : ref
    return (
      <Lucide
        size={box}
        strokeWidth={stroke}
        {...common}
        {...rest}
        stroke={strokePaint}
        {...(solid ? { fill: 'currentColor' } : {})}
      >
        {defs}
      </Lucide>
    )
  }
}
